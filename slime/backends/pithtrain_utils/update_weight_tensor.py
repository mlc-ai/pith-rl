"""
Weight sync into colocated SGLang engines over CUDA IPC.

Each training rank shares its GPU with one engine worker. After each step, the rank sends its worker
CUDA IPC handles to the updated weights, and the worker copies the weights from the rank's memory.
The IPC handles require the trainer and the engine to use the same torch build.

Weights are sent in buckets. Each worker receives every tensor in full, because an SGLang
tensor-parallel worker slices its own shard from full tensors.

A rank holds only its pipeline stage and, with expert parallelism, its own experts. Each bucket is
therefore replicated to every rank before it is sent: first a broadcast within the pipeline group,
which spans nodes and runs for all stage positions in parallel, then a broadcast within the stage
group over NVLink. Parameter owners are found by gathering parameter names, because experts are
duplicated across the expert data-parallel dimension.

This module serves colocated engines. Engines on their own GPUs are served by
update_weight_distributed.py, which reuses the plan and the replication and replaces the CUDA IPC
hand-off with a NCCL broadcast from rank 0.
"""

import argparse
import json
import logging
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import ray
import torch
import torch.distributed as dist
from pithtrain.contexts import distributed
from pithtrain.modules.checkpoint import iter_canonical_parameters
from ray.actor import ActorHandle

from slime.backends.megatron_utils.megatron_to_hf.processors.quantizer_fp8 import _quantize_param
from slime.backends.megatron_utils.sglang import (
    FlattenedTensorBucket,
    MultiprocessingSerializer,
    monkey_patch_torch_reductions,
)
from slime.utils.distributed_utils import get_gloo_group

logger = logging.getLogger(__name__)


def to_hf_name(canonical_name: str) -> str:
    """
    Return the HuggingFace name of a canonical parameter name.

    Canonical names are HuggingFace names without the `model.` prefix. The output head, `lm_head.*`,
    has no prefix in either form.
    """
    return canonical_name if canonical_name.startswith("lm_head.") else f"model.{canonical_name}"


def iter_hf_parameters(hf_checkpoint: str, force_ue8m0_scale: bool = False) -> Iterator[tuple[str, torch.Tensor]]:
    """
    Yield this rank's parameters under HuggingFace names, in the checkpoint's dtypes.

    This is a collective: unsharding a parameter all-gathers over its device mesh, so every rank
    must consume every entry, with no filtering, early exit or rank-specific branch inside the loop.
    A rank may discard a tensor it does not need after receiving it.

    The FSDP2 master parameters are fp32, while the engines load the bf16 checkpoint. Casting on
    the device, before any copy, halves the bytes broadcast and sent over IPC. The cast briefly
    holds the bf16 copy alongside the fp32 tensor.
    """
    dtypes = _checkpoint_dtypes(hf_checkpoint)
    with open(Path(hf_checkpoint) / "config.json", encoding="utf-8") as f:
        block_size = (json.load(f).get("quantization_config") or {}).get("weight_block_size")
    for canonical_name, tensor in iter_canonical_parameters():
        name = to_hf_name(canonical_name)
        if dtypes.get(name) == torch.float8_e4m3fn:
            yield from _quantize_param(
                name, tensor.to(torch.bfloat16), block_size, force_ue8m0_scale=force_ue8m0_scale
            )
        else:
            # to() is a no-op if the dtype matches; names absent from the checkpoint stay uncast.
            yield name, tensor.to(dtypes[name]) if name in dtypes else tensor


# Safetensors dtype codes and the torch dtypes they map to. Tensors with other codes are not cast.
_SAFETENSORS_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "F8_E4M3": torch.float8_e4m3fn,
}


@lru_cache(maxsize=1)
def _checkpoint_dtypes(hf_checkpoint: str) -> dict[str, torch.dtype]:
    """
    Return the dtype of each tensor in the HuggingFace checkpoint the engines loaded.

    Dtypes are read per tensor from the safetensors headers, not from the config's torch_dtype.
    The result is cached, since the checkpoint does not change during a run. Returns an empty dict
    when the directory has no safetensors files.
    """
    path = Path(hf_checkpoint)
    index = path / "model.safetensors.index.json"
    if index.is_file():
        with open(index, encoding="utf-8") as f:
            shards = sorted(set(json.load(f)["weight_map"].values()))
    elif (path / "model.safetensors").is_file():
        shards = ["model.safetensors"]
    else:
        return {}

    dtypes: dict[str, torch.dtype] = {}
    for shard in shards:
        with open(path / shard, "rb") as f:
            header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
        for name, entry in header.items():
            dtype = _SAFETENSORS_DTYPES.get(entry.get("dtype")) if isinstance(entry, dict) else None
            if dtype is not None:
                dtypes[name] = dtype
    return dtypes


def hf_index_names(hf_checkpoint: Path) -> set[str] | None:
    """
    Return the tensor names in a sharded checkpoint's index, or None if there is no index.
    """
    index = hf_checkpoint / "model.safetensors.index.json"
    if not index.is_file():
        return None
    with open(index, encoding="utf-8") as f:
        return set(json.load(f)["weight_map"])


def _unsynced_mtp_names(hf_checkpoint: str, expected: set[str], holders: Iterable[str]) -> set[str]:
    """
    Return the names of the checkpoint's multi-token-prediction layers that no rank sends.

    A checkpoint stores an MTP layer as model.layers.<num_hidden_layers + i>.*, with copies of the
    embedding and of the output head under it. PithTrain holds those two once, and the engines' draft
    model reads them from the target (SGLang's glm4_moe_lite loader skips them), so they are never
    sent. A trainer without the layer (num_nextn_predict_layers 0 in the config training.model points
    to) sends none of its names, and the engines keep the checkpoint's draft.
    """
    with open(Path(hf_checkpoint) / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    config = config.get("text_config", config)
    num_layers, num_mtp_layers = config["num_hidden_layers"], config.get("num_nextn_predict_layers") or 0
    prefixes = tuple(f"model.layers.{num_layers + i}." for i in range(num_mtp_layers))
    mtp_names = {name for name in expected if name.startswith(prefixes)}
    if not mtp_names & set(holders):
        return mtp_names
    return {name for name in mtp_names if name.endswith(("embed_tokens.weight", "shared_head.head.weight"))}


@dataclass(frozen=True)
class _Parameter:
    """
    One HuggingFace tensor in the sync plan, with what every rank needs to send or receive it.

    round_index is the tensor's position in its owner's parameter iterator. Buckets close on round
    boundaries, so every tensor in a bucket has been produced before the bucket is sent.
    """

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    owner: int
    round_index: int
    # Source of the pipeline-group broadcast; None on ranks outside the owner's pipeline group.
    pipeline_src: int | None
    # Source of the stage-group broadcast: the stage rank that receives the pipeline broadcast.
    stage_src: int

    @property
    def nbytes(self) -> int:
        numel = 1
        for dim in self.shape:
            numel *= dim
        return numel * self.dtype.itemsize


@dataclass
class _Plan:
    """
    The sync plan, identical on every rank.

    buckets holds the parameters in send order. rounds is the number of iterator steps in the send
    loop, the maximum over ranks; local_rounds is the number this rank's iterator provides. owned is
    the set of names this rank sends, and stage_group is the group of this rank's pipeline stage.
    """

    buckets: list[list[_Parameter]]
    rounds: int
    local_rounds: int
    owned: set[str]
    stage_group: dist.ProcessGroup


def _stage_group() -> dist.ProcessGroup:
    """
    Return the process group of this rank's pipeline stage: the ranks holding the same layers.

    This is the flattened (dp, cp) attention mesh. apply_fsdp already created it, so no new
    communicator is built.
    """
    return distributed.attn_mesh["dp", "cp"]._flatten().get_group()


def _build_plan(hf_checkpoint: str, bucket_bytes: int, force_ue8m0_scale: bool) -> _Plan:
    """
    Build the sync plan: which rank sends each tensor, in which round, and in which bucket.

    Every rank walks its parameter iterator once and all ranks gather the names, shapes and dtypes.
    The union is checked against the checkpoint index, so a naming mismatch fails here rather than
    in the engine.

    Each tensor's owner is the holder with the fewest bytes assigned so far. Dense parameters are
    held by every rank of a stage, so this spreads them across the pipeline group's positions
    instead of placing them all on the lowest rank.
    """
    world_size, rank = dist.get_world_size(), dist.get_rank()
    parameters = iter_hf_parameters(hf_checkpoint, force_ue8m0_scale)
    local = [(name, tuple(tensor.shape), tensor.dtype) for name, tensor in parameters]

    gathered: list[list[tuple[str, tuple[int, ...], torch.dtype]] | None] = [None] * world_size
    dist.all_gather_object(gathered, local, group=get_gloo_group())
    pipelines: list[list[int] | None] = [None] * world_size
    dist.all_gather_object(pipelines, dist.get_process_group_ranks(distributed.pp_group), group=get_gloo_group())

    rounds = max(len(entries) for entries in gathered)
    holders: dict[str, list[int]] = {}
    layout: dict[str, tuple[tuple[int, ...], torch.dtype, int]] = {}
    for round_index in range(rounds):
        for holder, entries in enumerate(gathered):
            if round_index >= len(entries):
                continue
            name, shape, dtype = entries[round_index]
            holders.setdefault(name, []).append(holder)
            # Keep the last round a name appears in, so a shared tensor is sent after every holder
            # has produced it.
            layout[name] = (shape, dtype, round_index)

    expected = hf_index_names(Path(hf_checkpoint))
    if expected is not None:
        missing = sorted(expected - set(holders) - _unsynced_mtp_names(hf_checkpoint, expected, holders))
        unexpected = sorted(set(holders) - expected)
        assert not missing and not unexpected, (
            f"the parameters PithTrain yields do not match {hf_checkpoint}: "
            f"{len(missing)} missing (first {missing[:4]}), {len(unexpected)} unexpected "
            f"(first {unexpected[:4]})."
        )

    stage_group = _stage_group()
    stage = set(dist.get_process_group_ranks(stage_group))
    assigned = [0] * world_size
    planned: list[_Parameter] = []
    for name, (shape, dtype, round_index) in layout.items():
        owner = min(holders[name], key=lambda candidate: (assigned[candidate], candidate))
        sources = set(pipelines[owner]) & stage
        assert len(sources) == 1, (
            f"the pipeline group of rank {owner} intersects this rank's stage group in "
            f"{sorted(sources)}, not in exactly one rank, so the broadcasts would not reach every rank."
        )
        parameter = _Parameter(
            name=name,
            shape=shape,
            dtype=dtype,
            owner=owner,
            round_index=round_index,
            pipeline_src=owner if rank in pipelines[owner] else None,
            stage_src=sources.pop(),
        )
        assigned[owner] += parameter.nbytes
        planned.append(parameter)

    # A stable sort keeps the parameters of each round in the order every rank built them.
    planned.sort(key=lambda parameter: parameter.round_index)
    return _Plan(
        buckets=_pack(planned, bucket_bytes),
        rounds=rounds,
        local_rounds=len(local),
        owned={parameter.name for parameter in planned if parameter.owner == rank},
        stage_group=stage_group,
    )


def _pack(planned: Sequence[_Parameter], bucket_bytes: int) -> list[list[_Parameter]]:
    """
    Split the planned parameters into buckets of at least bucket_bytes, each ending on a round.

    A bucket is sent after its last round is pulled from the iterator, so a bucket ending mid-round
    would need a tensor that has not been produced yet. Every rank holds a whole bucket in device
    memory; smaller buckets add per-bucket cost (one gather, one Ray call and one barrier each).
    """
    buckets: list[list[_Parameter]] = []
    bucket: list[_Parameter] = []
    pending_bytes = 0
    for index, parameter in enumerate(planned):
        bucket.append(parameter)
        pending_bytes += parameter.nbytes
        closes_round = index + 1 == len(planned) or planned[index + 1].round_index != parameter.round_index
        if closes_round and pending_bytes >= bucket_bytes:
            buckets.append(bucket)
            bucket, pending_bytes = [], 0
    if bucket:
        buckets.append(bucket)
    return buckets


class UpdateWeightToTensor:
    """
    Send the current weights to the colocated engines as CUDA IPC handles, one bucket at a time.

    Each rank serves the engine whose workers share its GPU. The ranks covering one engine form a
    gather group, so the engine's i-th tensor-parallel worker receives its payload from the training
    rank on the same GPU.
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.weight_version: int = getattr(args, "update_weight_start_version", 0)
        self._engines: list[ActorHandle] = []
        self._engine: ActorHandle | None = None
        self._ipc_group: dist.ProcessGroup | None = None
        self._ipc_src: int = -1
        self._plan: _Plan | None = None

    def connect_rollout_engines(
        self,
        rollout_engines: Sequence[ActorHandle],
        engine_gpu_counts: Sequence[int],
        engine_gpu_offsets: Sequence[int],
    ) -> None:
        """
        Bind this rank to the engine on its GPU and create one gather group per engine.

        Every engine must lie within the actor's GPUs, since a CUDA IPC handle is valid only on the
        node that exports it. The groups are created on the first call and reused. new_group is a
        collective, so every rank creates all of them in the same order.
        """
        self._engines = list(rollout_engines)
        actor_gpus = self.args.actor_num_nodes * self.args.actor_num_gpus_per_node
        rank = dist.get_rank()

        build_groups = self._ipc_group is None
        for engine, offset, count in zip(rollout_engines, engine_gpu_offsets, engine_gpu_counts, strict=True):
            assert offset + count <= actor_gpus, (
                f"PithRL's tensor transport supports colocated engines only; the engine at GPUs "
                f"[{offset}, {offset + count}) lies outside the actor's {actor_gpus} GPUs."
            )
            group = dist.new_group(ranks=list(range(offset, offset + count)), backend="gloo") if build_groups else None
            if offset <= rank < offset + count:
                self._engine, self._ipc_src = engine, offset
                self._ipc_group = group if group is not None else self._ipc_group

        assert self._engine is not None, (
            f"rank {rank} shares its GPU with no rollout engine; --colocate places an engine on every " f"actor GPU."
        )
        # Makes device tensors serializable as CUDA IPC handles.
        monkey_patch_torch_reductions()

    @torch.no_grad()
    def update_weights(self) -> None:
        """
        Send the full model to the engines, one bucket at a time.

        Generation is paused and the engine cache flushed first. The loop steps through iterator
        rounds, which all ranks share: in each round a rank takes its next parameter, keeps it if it
        owns it, and sends a bucket when the plan closes one in that round. Ranks with fewer
        parameters, the stages without the embedding or the output head, stop taking parameters and
        keep sending.
        """
        assert self._engines, "connect_rollout_engines has not run"
        self.weight_version += 1

        if self._plan is None:
            self._plan = _build_plan(
                self.args.hf_checkpoint, self.args.update_weight_buffer_size, self.args.force_fp8_ue8m0_scale
            )
            logger.info(
                f"tensor transport: {self._plan.rounds} rounds, "
                f"{sum(len(bucket) for bucket in self._plan.buckets)} parameters in "
                f"{len(self._plan.buckets)} buckets, {len(self._plan.owned)} of them owned here"
            )
        plan = self._plan

        if dist.get_rank() == 0:
            self._pause_engines()
        dist.barrier(group=get_gloo_group())

        held: dict[str, torch.Tensor] = {}
        parameters = iter_hf_parameters(self.args.hf_checkpoint, self.args.force_fp8_ue8m0_scale)
        remaining = iter(plan.buckets)
        bucket = next(remaining, None)
        with self._exportable_allocations():
            for round_index in range(plan.rounds):
                if round_index < plan.local_rounds:
                    name, tensor = next(parameters)
                    if name in plan.owned:
                        # Broadcasts need contiguous tensors; expert slices normally already are.
                        held[name] = tensor.contiguous()
                if bucket is not None and bucket[-1].round_index == round_index:
                    self._send(bucket, held, plan.stage_group)
                    bucket = next(remaining, None)
        assert bucket is None and not held, f"{len(held)} parameters were produced and never sent"

        # Colocated engines take the freed memory back. Engines on GPUs of their own do not, and the
        # trainer keeps its cache for the next step, as TrainRayActor.clear_memory does.
        if self.args.colocate:
            torch.cuda.empty_cache()
        if dist.get_rank() == 0:
            ray.get([engine.continue_generation.remote() for engine in self._engines])
        dist.barrier(group=get_gloo_group())
        logger.info(f"handed weights v{self.weight_version} to the rollout engines")

    def _pause_engines(self) -> None:
        """
        Stop generation before the weights change. Called on rank 0 only.

        Colocated engines release their memory between rollouts, so nothing is in flight here: abort
        and flush, as every sync has done since the transport was added.
        """
        ray.get([engine.pause_generation.remote() for engine in self._engines])
        ray.get([engine.flush_cache.remote() for engine in self._engines])

    @contextmanager
    def _exportable_allocations(self) -> Iterator[None]:
        """
        A scope whose device allocations another process can import over CUDA IPC.

        With --offload-train, slime preloads torch_memory_saver's allocator hook, and its
        allocations use cuMemCreate, which cudaIpcGetMemHandle rejects with a generic "invalid
        argument" error. Inside this scope the hook is disabled, so allocations come from ordinary
        cudaMalloc memory in a separate pool. Megatron's colocated transport does the same.
        torch_memory_saver is imported here because only --offload-train needs it.
        """
        if not self.args.offload_train:
            yield
            return

        from torch_memory_saver import torch_memory_saver

        with torch_memory_saver.disable():
            yield

    def _replicate_bucket(
        self,
        bucket: Sequence[_Parameter],
        held: dict[str, torch.Tensor],
        stage_group: dist.ProcessGroup,
    ) -> list[tuple[str, torch.Tensor]]:
        """
        Replicate one bucket to every rank and return it as (name, tensor) pairs in bucket order.

        Each tensor is broadcast within its owner's pipeline group, then within the stage group.
        """
        rank = dist.get_rank()
        named_tensors: list[tuple[str, torch.Tensor]] = [
            (
                parameter.name,
                (
                    held.pop(parameter.name)
                    if parameter.owner == rank
                    else torch.empty(parameter.shape, dtype=parameter.dtype, device=distributed.device)
                ),
            )
            for parameter in bucket
        ]

        # Pipeline-group broadcast: spans nodes, one concurrent broadcast per stage position.
        if distributed.pp_size > 1:
            handles = [
                dist.broadcast(tensor, src=parameter.pipeline_src, group=distributed.pp_group, async_op=True)
                for parameter, (_, tensor) in zip(bucket, named_tensors, strict=True)
                if parameter.pipeline_src is not None
            ]
            for handle in handles:
                handle.wait()

        # Stage-group broadcast over NVLink: every stage rank joins each one, in bucket order.
        handles = [
            dist.broadcast(tensor, src=parameter.stage_src, group=stage_group, async_op=True)
            for parameter, (_, tensor) in zip(bucket, named_tensors, strict=True)
        ]
        for handle in handles:
            handle.wait()
        return named_tensors

    def _send(
        self,
        bucket: Sequence[_Parameter],
        held: dict[str, torch.Tensor],
        stage_group: dist.ProcessGroup,
    ) -> None:
        """
        Replicate one bucket to every rank, then hand it to the engine of this rank.

        Each gather group collects its serialized buckets on its first rank, which passes them to
        the engine.
        """
        rank = dist.get_rank()
        named_tensors = self._replicate_bucket(bucket, held, stage_group)
        flattened = FlattenedTensorBucket(named_tensors=named_tensors)
        payload = {"flattened_tensor": flattened.get_flattened_tensor(), "metadata": flattened.get_metadata()}
        serialized = MultiprocessingSerializer.serialize(payload, output_str=True)
        collected = [None] * dist.get_world_size(self._ipc_group) if rank == self._ipc_src else None
        dist.gather_object(serialized, object_gather_list=collected, dst=self._ipc_src, group=self._ipc_group)
        if rank == self._ipc_src:
            ray.get(
                self._engine.update_weights_from_tensor.remote(
                    serialized_named_tensors=collected,
                    load_format="flattened_bucket",
                    weight_version=str(self.weight_version),
                )
            )

        # SGLang returns before its copies finish, and only the gather source sees the reply, so
        # each bucket uses a new buffer that is freed only after the barrier.
        dist.barrier(group=get_gloo_group())
        del named_tensors, flattened, payload, serialized, collected
        torch.cuda.ipc_collect()
