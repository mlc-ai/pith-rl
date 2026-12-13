"""
Rollout routing replay for the PithTrain backend.

The trainer routes each token through the experts SGLang selected for it during generation. An MoE
router takes a top-k over scores that are often nearly tied, so small numerical differences between
the engine and the trainer can select different experts, and the policy's two log-probabilities
would then come from different functions. See https://arxiv.org/abs/2510.11370.

slime provides the routes, and PithTrain's gates expose a router_replay hook that applies them.
This module connects the two.

Routes are stored by (micro-batch, layer) rather than consumed in call order, because DualPipeV
does not call the gates in a fixed order. A lookup by key is correct under any schedule.
"""

import argparse

import torch
import torch.nn as nn
from pithtrain.contexts import training

from slime.backends.pithtrain_utils.data import padded_num_tokens
from slime.utils.types import RolloutBatch


class RoutingReplay:
    """
    Stores the routes for one optimizer step and serves them to the gates.

    install binds one callable per MoE gate on this rank, once, at actor setup. load fills the store
    for each step's micro-batches, and the gates read from it during model.step.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.num_experts: int = args.num_experts
        self.moe_layer_freq: list[int] = args.moe_layer_freq
        self.layer_ids: list[int] = []
        self._routes: dict[tuple[int, int], torch.Tensor] = {}
        self._consumed: set[tuple[int, int]] = set()

    def install(self, model: nn.Module) -> None:
        """
        Bind a replay callable into every MoE gate of every model chunk on this rank.

        Gates are found through their decoder layer, whose idx attribute holds the global layer id.
        Every gated layer must also be an MoE layer in moe_layer_freq, so a mismatch fails here
        rather than as a missing route during a step. A gate past the decoder layers belongs to a
        multi-token-prediction layer (GLM-4.7-Flash: idx 47 of 47 layers), which SGLang records no
        routes for, so it keeps its own routing.
        """
        for module in model.modules():
            gate = getattr(getattr(module, "mlp", None), "gate", None)
            if gate is None or not hasattr(module, "idx"):
                continue
            layer_id = int(module.idx)
            if layer_id >= len(self.moe_layer_freq):
                continue
            assert hasattr(gate, "router_replay"), (
                f"the MoE gate of layer {layer_id} has no router_replay hook; routing replay "
                f"requires a PithTrain model that provides it."
            )
            assert self.moe_layer_freq[layer_id], (
                f"layer {layer_id} has an MoE gate, but moe_layer_freq marks it as dense, so "
                f"SGLang's routes would be indexed against different layers."
            )
            gate.router_replay = _GateReplay(self, layer_id)
            self.layer_ids.append(layer_id)
        self.layer_ids.sort()

    def load(self, rollout_data: RolloutBatch, micro_batch_indices: list[list[int]], device: torch.device) -> None:
        """
        Fill the store for one optimizer step, packing routes in the order data.py packs tokens.

        SGLang records a route for every token except the last one of each sample, so one padding
        row is appended per sample, and more for the padding document of an FP8 micro-batch. No
        loss term reads those positions, but the gate still routes them, so the padding holds valid
        expert indices.
        """
        self.clear()
        assert "rollout_routed_experts" in rollout_data, (
            "--use-rollout-routing-replay is set but the rollout has no rollout_routed_experts; "
            "SGLang returns them only for an MoE model, and only when requested."
        )
        routed_experts = rollout_data["rollout_routed_experts"]
        for micro_batch_id, indices in enumerate(micro_batch_indices):
            packed = torch.cat([self._pad(routed_experts[i], 1) for i in indices], dim=0)
            packed = self._pad(packed, padded_num_tokens(self.args, packed.size(0)) - packed.size(0))
            packed = packed.to(device=device, dtype=torch.long, non_blocking=True)
            for layer_id in self.layer_ids:
                self._routes[(micro_batch_id, layer_id)] = packed[:, layer_id].contiguous()

    def take(self, layer_id: int, num_tokens: int, top_k: int) -> torch.Tensor:
        """
        Return the routes for the current micro-batch at this layer.
        """
        micro_batch_id = training.current_microbatch
        assert (
            micro_batch_id is not None
        ), f"the gate of layer {layer_id} ran outside model.step, where no micro-batch is current."
        key = (micro_batch_id, layer_id)
        routes = self._routes.get(key)
        assert routes is not None, f"no recorded routes for micro-batch {micro_batch_id}, layer {layer_id}"
        assert routes.shape == (num_tokens, top_k), (
            f"recorded routes {tuple(routes.shape)} do not match the gate's "
            f"{(num_tokens, top_k)} at micro-batch {micro_batch_id}, layer {layer_id}"
        )
        # Each gate runs once per micro-batch; a second run, e.g. a recompute, must not reuse routes.
        assert key not in self._consumed, (
            f"the gate of layer {layer_id} ran twice for micro-batch {micro_batch_id}; the store "
            f"holds one entry per (micro-batch, layer)."
        )
        self._consumed.add(key)
        return routes

    def assert_all_consumed(self) -> None:
        """
        Assert that every stored route was replayed, so no gate skipped the hook.
        """
        missing = sorted(set(self._routes) - self._consumed)
        assert not missing, f"{len(missing)} recorded routes were never replayed, first: {missing[:8]}"

    def clear(self) -> None:
        """
        Empty the store.
        """
        self._routes.clear()
        self._consumed.clear()

    def _pad(self, experts: torch.Tensor, num_rows: int) -> torch.Tensor:
        """
        Append num_rows rows of valid expert indices.
        """
        experts = torch.as_tensor(experts)
        _, num_layers, topk = experts.shape
        pad = torch.arange(num_layers * topk, device=experts.device, dtype=experts.dtype)
        pad = pad.reshape((1, num_layers, topk)) % self.num_experts
        return torch.cat([experts, pad.expand(num_rows, -1, -1)], dim=0)


class _GateReplay:
    """
    The callable held by one MoE gate, bound to its layer id.

    PithTrain calls it eagerly, before the compiled gate, and passes the result in as a tensor
    argument. Keeping the lookup outside the compiled region avoids recompiling per micro-batch or
    capturing the first micro-batch's routes as a constant.
    """

    def __init__(self, replay: RoutingReplay, layer_id: int) -> None:
        self.replay = replay
        self.layer_id = layer_id

    def __call__(self, num_tokens: int, top_k: int) -> torch.Tensor:
        return self.replay.take(self.layer_id, num_tokens, top_k)
