"""
CPU tests for a model with a multi-token-prediction layer (GLM-4.7-Flash) on the PithTrain backend.

Pinned here:

  1. validate_args ties --enable-mtp-training to num_nextn_predict_layers of the model config, which
     _derive_model_shape reads into mtp_num_layers.
  2. The micro-batch of such a model carries the next tokens as the epilog input, the labels one
     token further and the loss masks shifted to them.
  3. Routing replay leaves the MTP layer's gate alone, and the sync plan accepts the two shared
     copies of the layer, or the whole layer when the trainer has none.
  4. Both objectives add mtp_loss_scaling_factor times the MTP cross-entropy over the shifted masks
     and report it unscaled as mtp_loss.

Parts 2 to 4 import PithTrain and are skipped without it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

from slime.backends.pithtrain_utils.arguments import _derive_model_shape, validate_args


def _load_async_test_helpers():
    """
    The argument builder of test_pithtrain_async.py, loaded by path: tests is not a package.
    """
    path = Path(__file__).with_name("test_pithtrain_async.py")
    spec = importlib.util.spec_from_file_location("test_pithtrain_async_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_rl_args = _load_async_test_helpers()._rl_args


def _glm_config(**overrides) -> SimpleNamespace:
    """
    The fields of GLM-4.7-Flash's config.json that _derive_model_shape reads.
    """
    fields = dict(
        num_hidden_layers=47,
        hidden_size=2048,
        intermediate_size=10240,
        num_attention_heads=20,
        vocab_size=154880,
        n_routed_experts=64,
        moe_intermediate_size=1536,
        num_experts_per_tok=4,
        n_shared_experts=1,
        q_lora_rank=768,
        kv_lora_rank=512,
        qk_nope_head_dim=192,
        qk_rope_head_dim=64,
        v_head_dim=256,
        first_k_dense_replace=1,
        num_nextn_predict_layers=1,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_model_shape_reads_the_mtp_layer_count():
    args = argparse.Namespace()
    _derive_model_shape(args, _glm_config())
    assert args.mtp_num_layers == 1
    assert args.num_layers == 47 and args.moe_layer_freq == [0] + [1] * 46
    assert args.multi_latent_attention and args.kv_channels == 256
    assert args.moe_shared_expert_intermediate_size == 1536

    config = _glm_config()
    del config.num_nextn_predict_layers
    _derive_model_shape(args, config)
    assert args.mtp_num_layers is None


def test_enable_mtp_training_follows_the_config(tmp_path):
    validate_args(_rl_args(tmp_path))
    with pytest.raises(ValueError, match="needs --enable-mtp-training"):
        validate_args(_rl_args(tmp_path, mtp_num_layers=1))
    validate_args(_rl_args(tmp_path, mtp_num_layers=1, enable_mtp_training=True))
    with pytest.raises(ValueError, match="no num_nextn_predict_layers"):
        validate_args(_rl_args(tmp_path, enable_mtp_training=True))


def _rollout_data() -> dict:
    """
    Two samples: tokens 5..9 with a 2-token prompt, and tokens 1..4 with a 2-token prompt.
    """
    return dict(
        tokens=[torch.tensor([5, 6, 7, 8, 9]), torch.tensor([1, 2, 3, 4])],
        total_lengths=[5, 4],
        response_lengths=[3, 2],
        loss_masks=[torch.tensor([1, 1, 0]), torch.tensor([1, 1])],
    )


def test_microbatch_carries_the_mtp_inputs():
    pytest.importorskip("pithtrain")
    from slime.backends.pithtrain_utils.data import get_microbatches

    args = argparse.Namespace(pithtrain=SimpleNamespace(training=SimpleNamespace(fp8=False, sequence_length=64)))
    device = torch.device("cpu")

    (microbatch,) = get_microbatches(args, _rollout_data(), [[0, 1]], device, mtp=True)
    inputs = microbatch.objective_inputs
    assert torch.equal(inputs.targets, torch.tensor([6, 7, 8, 9, 0, 2, 3, 4, 0]))
    assert torch.equal(inputs.mtp_targets, torch.tensor([7, 8, 9, 0, 0, 3, 4, 0, 0]))
    assert inputs.response_spans == [(1, 3), (6, 2)]
    assert [mask.tolist() for mask in inputs.mtp_loss_masks] == [[1, 0, 0], [1, 0]]
    assert len(microbatch.epilog_inputs) == 1
    assert torch.equal(microbatch.epilog_inputs[0], inputs.targets.unsqueeze(0))

    (microbatch,) = get_microbatches(args, _rollout_data(), [[0, 1]], device)
    assert microbatch.epilog_inputs == ()
    assert microbatch.objective_inputs.mtp_targets is None and microbatch.objective_inputs.mtp_loss_masks is None


class _Gate:
    router_replay = None


class _Layer(nn.Module):
    def __init__(self, idx: int, gate: bool = True) -> None:
        super().__init__()
        self.idx = idx
        self.mlp = nn.Module()
        if gate:
            self.mlp.gate = _Gate()


def test_routing_replay_skips_the_mtp_gate():
    pytest.importorskip("pithtrain")
    from slime.backends.pithtrain_utils.routing_replay import RoutingReplay, _GateReplay

    model = nn.ModuleList([_Layer(0, gate=False), _Layer(1), _Layer(46), _Layer(47)])
    replay = RoutingReplay(argparse.Namespace(num_experts=64, moe_layer_freq=[0] + [1] * 46))
    replay.install(model)
    assert replay.layer_ids == [1, 46]
    assert isinstance(model[1].mlp.gate.router_replay, _GateReplay)
    assert model[3].mlp.gate.router_replay is None


def test_sync_plan_leaves_the_shared_copies_out(tmp_path):
    pytest.importorskip("pithtrain")
    from slime.backends.pithtrain_utils.update_weight_tensor import _unsynced_mtp_names

    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 2, "num_nextn_predict_layers": 1}))
    copies = {"model.layers.2.embed_tokens.weight", "model.layers.2.shared_head.head.weight"}
    layer = copies | {"model.layers.2.eh_proj.weight", "model.layers.2.mlp.gate.weight"}
    trunk = {
        "model.embed_tokens.weight",
        "model.layers.0.mlp.gate.weight",
        "model.layers.1.mlp.gate.weight",
        "lm_head.weight",
    }

    assert _unsynced_mtp_names(str(tmp_path), trunk | layer, trunk | (layer - copies)) == copies
    assert _unsynced_mtp_names(str(tmp_path), trunk | layer, trunk) == layer

    (tmp_path / "config.json").write_text(json.dumps({"num_hidden_layers": 2}))
    assert _unsynced_mtp_names(str(tmp_path), trunk, trunk) == set()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="module")
def single_rank_group():
    if not dist.is_initialized():
        dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{_free_port()}", world_size=1, rank=0)
    yield dist.new_group(ranks=[0], backend="gloo")


def _span_log_probs(logits: torch.Tensor, targets: torch.Tensor, spans: list[tuple[int, int]]) -> list[torch.Tensor]:
    return [
        torch.log_softmax(logits[0, s : s + n], -1).gather(-1, targets[s : s + n, None]).squeeze(-1) for s, n in spans
    ]


def _sum_of_sample_mean(chunks: list[torch.Tensor], masks: list[torch.Tensor]) -> torch.Tensor:
    return sum((chunk * mask).sum() / mask.sum().clamp_min(1) for chunk, mask in zip(chunks, masks, strict=True))


def test_objectives_add_the_mtp_loss(single_rank_group):
    """
    Two packed samples score positions [2, 6) and [8, 11). The MTP cross-entropy runs over the same
    spans with the masks shifted one token earlier, and enters the loss times 0.2, so with an
    on-policy ratio the policy loss is -A plus that term, and the SFT loss the negative log-likelihood
    plus that term.
    """
    pytest.importorskip("pithtrain")
    from slime.backends.pithtrain_utils.data import ObjectiveInputs
    from slime.backends.pithtrain_utils.loss import make_policy_objective, make_sft_objective

    torch.manual_seed(0)
    vocab, total = 11, 12
    logits = torch.randn(1, total, vocab, requires_grad=True)
    mtp_logits = torch.randn(1, total, vocab, requires_grad=True)
    targets, mtp_targets = torch.randint(0, vocab, (total,)), torch.randint(0, vocab, (total,))
    spans = [(2, 4), (8, 3)]
    masks = [torch.tensor([1.0, 1.0, 0.0, 1.0]), torch.tensor([1.0, 1.0, 1.0])]
    mtp_masks = [torch.tensor([1.0, 0.0, 1.0, 0.0]), torch.tensor([1.0, 1.0, 0.0])]
    advantages = torch.tensor([1.0, 1.0, 1.0, 1.0, -0.5, -0.5, -0.5])

    inputs = ObjectiveInputs(
        targets=targets,
        response_spans=spans,
        loss_masks=masks,
        sample_denominators=None,
        advantages=advantages,
        mtp_targets=mtp_targets,
        mtp_loss_masks=mtp_masks,
    )
    args = argparse.Namespace(
        use_rollout_logprobs=False,
        entropy_coef=0.0,
        eps_clip=0.2,
        eps_clip_high=0.2,
        eps_clip_c=None,
        log_probs_chunk_size=-1,
        calculate_per_token_loss=False,
        rollout_temperature=1.0,
        use_tis=False,
        mtp_loss_scaling_factor=0.2,
    )
    mtp_loss = -_sum_of_sample_mean(_span_log_probs(mtp_logits, mtp_targets, spans), mtp_masks).detach()

    loss, metrics = make_policy_objective(args, single_rank_group, cp_size=1)((logits, mtp_logits), inputs)
    expected = -_sum_of_sample_mean(list(advantages.split([4, 3])), masks) + 0.2 * mtp_loss
    torch.testing.assert_close(loss.detach(), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(metrics["mtp_loss"], mtp_loss, rtol=1e-5, atol=1e-6)
    loss.backward()
    assert logits.grad.abs().sum() > 0 and mtp_logits.grad.abs().sum() > 0

    loss, metrics = make_sft_objective(args, single_rank_group, cp_size=1)((logits, mtp_logits), inputs)
    expected = -_sum_of_sample_mean(_span_log_probs(logits, targets, spans), masks).detach() + 0.2 * mtp_loss
    torch.testing.assert_close(loss.detach(), expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(metrics["mtp_loss"], mtp_loss, rtol=1e-5, atol=1e-6)

    # Without an MTP layer nothing changes, and a micro-batch with no response token still returns a
    # loss connected to every output.
    loss, metrics = make_sft_objective(args, single_rank_group, cp_size=1)((logits,), inputs)
    assert "mtp_loss" not in metrics
    torch.testing.assert_close(loss.detach(), expected - 0.2 * mtp_loss, rtol=1e-5, atol=1e-6)
    empty = ObjectiveInputs(
        targets=targets,
        response_spans=[(2, 0)],
        loss_masks=[torch.zeros(0)],
        sample_denominators=None,
        advantages=torch.zeros(0),
        mtp_targets=mtp_targets,
        mtp_loss_masks=[torch.zeros(0)],
    )
    logits.grad, mtp_logits.grad = None, None
    loss, _ = make_policy_objective(args, single_rank_group, cp_size=1)((logits, mtp_logits), empty)
    loss.backward()
    assert loss.item() == 0 and logits.grad is not None and mtp_logits.grad is not None
