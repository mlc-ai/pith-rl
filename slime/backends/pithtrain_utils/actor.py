"""
The PithTrain training actor.

PithTrainRayActor is the PithTrain counterpart of MegatronTrainRayActor. It implements the abstract
methods of TrainRayActor and sets train_parallel_config, which set_rollout_manager reads.

It supports RL and SFT without a reference policy or a critic. It syncs weights into colocated
SGLang engines over CUDA IPC, or, when the engines have GPUs of their own as in asynchronous RL,
broadcasts them over NCCL from rank 0. validate_args refuses every other configuration.

The actor drives PithTrain only through training.model.step(microbatches, objective).
"""

import argparse
import logging
import os
from pathlib import Path

import ray
import torch
import torch.distributed as dist
from pithtrain.contexts import distributed, training
from pithtrain.kernels import tune_kernels
from pithtrain.modules.checkpoint import find_checkpoint, load_checkpoint, save_checkpoint
from pithtrain.modules.distributed import setup_device_mesh, setup_torch_runtime
from pithtrain.modules.fp8_param_gather import precompute_fp8_param_scales
from pithtrain.modules.logging import setup_logging
from pithtrain.modules.optimizer import clip_grad_norm
from pithtrain.modules.training import offload_training_state, reload_training_state, setup_training
from pithtrain.pipeline import min_chunks

from slime.observability import logging_utils
from slime.observability.logging_utils import init_tracking
from slime.observability.metric_utils import compute_rollout_step
from slime.observability.profile_utils import TrainProfiler
from slime.observability.timer import Timer, inverse_timer, timer, with_defer
from slime.ray.train_actor import TrainRayActor
from slime.utils.data import process_rollout_data
from slime.utils.distributed_utils import get_gloo_group
from slime.utils.flops_utils import calculate_fwd_flops
from slime.utils.memory_utils import clear_memory, print_memory
from slime.utils.misc import Box
from slime.utils.types import RolloutBatch

from .data import get_microbatches
from .loss import compute_advantages_and_returns, get_sum_of_sample_mean, make_policy_objective, make_sft_objective
from .checkpoint_validation import validate_load, validate_start_id
from .routing_replay import RoutingReplay
from .update_weight_distributed import UpdateWeightFromDistributed
from .update_weight_tensor import UpdateWeightToTensor

logger = logging.getLogger(__name__)


# The rollout_data keys train_metric_utils.log_rollout_data skips, and the keys it averages per
# rollout rather than per token. They match it, so both backends report the same rollout/* metrics.
_IGNORED_ROLLOUT_KEYS = frozenset(
    {
        "tokens",
        "multimodal_train_inputs",
        "loss_masks",
        "sample_indices",
        "rollout_ids",
        "rollout_mask_sums",
        "rollout_top_p_token_ids",
        "rollout_top_p_token_offsets",
        "rollout_routed_experts",
        "global_batch_sizes",
        "num_microbatches",
        "micro_batch_indices",
        "source_names",
        "local_raw_reward",
    }
)
_PER_ROLLOUT_MEAN_KEYS = frozenset(
    {
        "log_probs",
        "ref_log_probs",
        "rollout_log_probs",
        "returns",
        "advantages",
        "values",
        "teacher_log_probs",
        "opd_reverse_kl",
    }
)


class PithTrainRayActor(TrainRayActor):
    """
    A Ray actor that owns one PithTrain training rank, one per GPU of the training group.

    init builds the model and returns the rollout to resume from, train runs the optimizer steps of
    one rollout, save_model writes a DCP checkpoint, and update_weights syncs the policy into the
    rollout engines.
    """

    @with_defer(lambda: Timer().start("train_wait"))
    def init(self, args: argparse.Namespace, role: str, with_ref: bool = False, with_opd_teacher: bool = False) -> int:
        """
        Build the PithTrain model on this rank and return the rollout to start from.

        Published weight versions count from the start rollout, as on the Megatron actor, so the
        versions SGLang stamps on samples stay comparable across resumes. Colocated engines read the
        weights over CUDA IPC; engines on GPUs of their own receive a NCCL broadcast from rank 0.
        """
        if args.debug_rollout_only:
            self.args = args
            return 0

        # micro_batch_size, global_batch_size and max_steps are set in validate_args.
        self.cfg = args.pithtrain

        # slime initializes the process group and PithTrain the rest of the runtime. wandb runs on rank 0.
        super().init(args, role, with_ref, with_opd_teacher)
        if dist.get_rank() == 0:
            init_tracking(args, primary=False, role=role)
        self.prof = TrainProfiler(args)
        self._kernels_tuned = False
        setup_logging(self.cfg)
        setup_torch_runtime()
        setup_device_mesh(self.cfg.distributed, int(os.environ["LOCAL_RANK"]))
        setup_training(self.cfg)

        # DualPipeV places two model chunks on every rank, like interleaved VPP, so the VPP fields
        # carry its micro-batch granularity. build_dp_schedule rounds each rank's micro-batch count
        # up to a multiple of min_chunks(pp_size).
        self.train_parallel_config = dict()
        self.train_parallel_config["dp_size"] = distributed.dp_size
        self.train_parallel_config["cp_size"] = distributed.cp_size
        self.train_parallel_config["vpp_size"] = 2
        self.train_parallel_config["microbatch_group_size_per_vp_stage"] = min_chunks(distributed.pp_size)

        # PithTrain does not shard the vocabulary, so the log-prob kernel reduces over this rank
        # alone. Passing None would reduce over WORLD.
        self.vocab_parallel_group = dist.new_group(ranks=[dist.get_rank()], use_local_synchronization=True)

        # The dp x cp group the attention parameters reduce over, and the loss normalizer sums over.
        self.data_parallel_group = distributed.attn_mesh["dp", "cp"]._flatten().get_group()

        # save_model stores rollout_id + 1, so the latest step is the next rollout to run. slime starts
        # the rollout loop there unless --start-rollout-id is passed.
        rollout_id = find_checkpoint(Path(args.load)) if args.load is not None else None
        validate_load(args, rollout_id)
        if rollout_id is not None:
            load_checkpoint(Path(args.load), rollout_id)
            if training.fp8:
                precompute_fp8_param_scales()
        start_rollout_id = rollout_id or 0
        validate_start_id(args, start_rollout_id)

        # The replay hooks are installed once. Each step refills the routes they read.
        self.routing_replay = None
        if args.use_rollout_routing_replay:
            self.routing_replay = RoutingReplay(args)
            self.routing_replay.install(training.model)

        # Fresh serving registration supplies zero before any publication. Seed
        # it from the learner checkpoint; retain an already published version.
        if not getattr(args, "update_weight_start_version", 0):
            args.update_weight_start_version = (
                args.start_rollout_id if args.start_rollout_id is not None else start_rollout_id
            )
        self.weight_updater = UpdateWeightToTensor(args) if args.colocate else UpdateWeightFromDistributed(args)

        clear_memory()
        if args.offload_train:
            self.sleep()

        self.prof.on_init_end()
        return start_rollout_id

    @timer
    def sleep(self) -> None:
        """
        Offload the parameters and the optimizer state to the host so SGLang can use the GPU.

        It runs after every phase that uses them, so the cached training activations are freed before
        the engine resumes its memory.
        """
        assert self.args.offload_train
        clear_memory(clear_host_memory=True)
        print_memory("before offload model")
        offload_training_state()
        print_memory("after offload model")

    @timer
    def wake_up(self) -> None:
        """
        Reload the parameters and the optimizer state onto the GPU.
        """
        assert self.args.offload_train
        print_memory("before wake_up model")
        reload_training_state()
        clear_memory()
        print_memory("after wake_up model")

    @timer
    def save_model(self, rollout_id: int, force_sync: bool = False) -> None:
        """
        Save a DCP checkpoint at step rollout_id + 1, the number of completed rollouts.

        force_sync has no effect, since saving is always synchronous.
        """
        if self.args.debug_rollout_only:
            return
        if self.args.offload_train:
            self.wake_up()
        save_checkpoint(Path(self.args.save), rollout_id + 1)
        if self.args.offload_train:
            self.sleep()

    @timer
    def update_weights(self) -> None:
        """
        Sync the current weights into the rollout engines, over CUDA IPC or NCCL.

        Both transports read the weights from GPU memory, so an offloaded actor reloads first.
        """
        if self.args.debug_train_only or self.args.debug_rollout_only:
            return
        # The manager retires a failed engine after each rollout and relaunches it only here. Rank 0
        # recovers before the weights reload, so the new engine starts on free GPU memory.
        if not self.args.rollout_external or self.args.use_fault_tolerance:
            if dist.get_rank() == 0:
                ray.get(self.rollout_manager.recover_updatable_engines.remote())
            dist.barrier(group=get_gloo_group())
        if self.args.offload_train:
            self.wake_up()
        self._connect_rollout_engines()
        print_memory("before update_weights")
        self.weight_updater.update_weights()
        print_memory("after update_weights")
        if self.args.offload_train:
            self.sleep()

    def _connect_rollout_engines(self) -> None:
        """
        Connect the weight updater to any engines the rollout manager reports as new.

        Every rank connects, then rank 0 resets the manager's count after a barrier.
        """
        engines, _, num_new_engines, gpu_counts, gpu_offsets, _ = ray.get(
            self.rollout_manager.get_updatable_engines_and_lock.remote()
        )
        assert engines, "the tensor transport has no engine to hand weights to"
        if num_new_engines == 0:
            return
        self.weight_updater.connect_rollout_engines(engines, gpu_counts, gpu_offsets)
        dist.barrier(group=get_gloo_group())
        if dist.get_rank() == 0:
            ray.get(self.rollout_manager.clear_updatable_num_new_engines.remote())

    def _get_rollout_data(self, rollout_data_ref: Box) -> RolloutBatch:
        """
        Load this DP rank's share of the rollout batch and move its tensors to the GPU.
        """
        rollout_data = process_rollout_data(rollout_data_ref, distributed.dp_rank, distributed.dp_size)
        device = distributed.device
        rollout_data["tokens"] = [
            t.to(device=device, dtype=torch.long, non_blocking=True) for t in rollout_data["tokens"]
        ]
        rollout_data["loss_masks"] = [
            t.to(device=device, dtype=torch.int, non_blocking=True) for t in rollout_data["loss_masks"]
        ]
        if "rollout_mask_sums" in rollout_data:
            rollout_data["rollout_mask_sums"] = rollout_data["rollout_mask_sums"].to(
                device=device, dtype=torch.float32, non_blocking=True
            )
        if "rollout_log_probs" in rollout_data:
            rollout_data["rollout_log_probs"] = [
                t.to(device=device, dtype=torch.float32, non_blocking=True) for t in rollout_data["rollout_log_probs"]
            ]
        return rollout_data

    def _log_train_step(
        self,
        train_step: int,
        objective_outputs: list[dict[str, torch.Tensor]],
        normalizer: torch.Tensor,
        gradient_norm: torch.Tensor,
        step_global_batch_size: int,
    ) -> None:
        """
        Log the train/* metrics of one optimizer step, as the Megatron backend does.

        The metrics are summed over micro-batches and the dp x cp group, then divided by the loss
        normalizer. Only pipeline rank 0 holds them.
        """
        if distributed.pp_rank != 0:
            return

        # build_dp_schedule gives every rank at least min_chunks micro-batches.
        assert objective_outputs, "the rank holding the model outputs produced no objective output"
        keys = sorted(objective_outputs[0])
        stacked = torch.stack([torch.stack([out[key] for key in keys]) for out in objective_outputs]).sum(dim=0)
        stacked = stacked.to(device=distributed.device, dtype=torch.float32)
        dist.all_reduce(stacked, op=dist.ReduceOp.SUM, group=self.data_parallel_group)
        stacked = stacked / normalizer

        if dist.get_rank(group=self.data_parallel_group) != 0:
            return

        payload = {f"train/{key}": value.item() for key, value in zip(keys, stacked, strict=True)}
        payload["train/grad_norm"] = gradient_norm.item()
        payload["train/global_batch_size"] = step_global_batch_size
        payload["train/step"] = train_step
        for group_id, scheduler in enumerate(training.schedulers):
            payload[f"train/lr-pg_{group_id}"] = scheduler.get_last_lr()[0]

        logger.info(f"step {payload['train/step']}: {payload}")
        logging_utils.log(self.args, payload, step_key="train/step")

    def _train_one_step(
        self,
        train_step: int,
        rollout_data: RolloutBatch,
        micro_batch_indices: list[list[int]],
        step_global_batch_size: int,
    ) -> None:
        """
        Run one optimizer step over the micro-batches slime assigned to this rank.
        """
        args, model = self.args, training.model

        model.train()
        # --enable-mtp-training follows the config (arguments.py), so every rank builds the same
        # micro-batches; only the rank with the last stage reads the MTP inputs.
        microbatches = get_microbatches(
            args, rollout_data, micro_batch_indices, distributed.device, mtp=args.enable_mtp_training
        )
        if self.routing_replay is not None:
            self.routing_replay.load(rollout_data, micro_batch_indices, distributed.device)
        make_objective = make_policy_objective if args.loss_type == "policy_loss" else make_sft_objective
        objective = make_objective(args, self.vocab_parallel_group, distributed.cp_size)
        objective_outputs = model.step(microbatches, objective)
        if self.routing_replay is not None:
            self.routing_replay.assert_all_consumed()
            self.routing_replay.clear()

        # The objective returns an unnormalized sum, so the gradients are divided before clipping.
        # The token count sums over dp x cp, since every pipeline rank holds the same micro-batches.
        if args.calculate_per_token_loss:
            normalizer = sum(mb.objective_inputs.num_loss_tokens() for mb in microbatches)
            normalizer = normalizer.to(device=distributed.device, dtype=torch.float32)
            dist.all_reduce(normalizer, op=dist.ReduceOp.SUM, group=self.data_parallel_group)
            normalizer = normalizer.clamp_min(1)
        else:
            normalizer = torch.tensor(float(step_global_batch_size), device=distributed.device)
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(1.0 / normalizer)

        # Clip the gradients, then step each optimizer and its scheduler. PithTrain can hold several
        # optimizers, such as Muon and AdamW for different parameter groups.
        gradient_norm = clip_grad_norm(model, args.clip_grad, hsdp_replica=self.cfg.distributed.hsdp_replica)
        for optimizer, scheduler in zip(training.optimizers, training.schedulers, strict=True):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        if training.fp8:
            precompute_fp8_param_scales()

        self._log_train_step(train_step, objective_outputs, normalizer, gradient_norm, step_global_batch_size)

    def _log_rollout_data(self, rollout_id: int, rollout_data: RolloutBatch) -> None:
        """
        Log the rollout/* metrics of one rollout, as train_metric_utils.log_rollout_data does for Megatron.

        Only pipeline rank 0 logs, since only it computes advantages and returns.
        """
        if distributed.pp_rank != 0:
            return

        sum_of_sample_mean = get_sum_of_sample_mean(
            rollout_data["response_lengths"],
            rollout_data["loss_masks"],
            rollout_data.get("rollout_mask_sums"),
            calculate_per_token_loss=False,
            cp_size=distributed.cp_size,
        )
        num_rollouts = sum(rollout_data["global_batch_sizes"])
        stats: dict[str, tuple[float, float]] = dict()
        for key, value in rollout_data.items():
            if key in _IGNORED_ROLLOUT_KEYS:
                continue
            if isinstance(value, (list, tuple)):
                if isinstance(value[0], torch.Tensor):
                    tensor = torch.cat(value).float()
                    if key in _PER_ROLLOUT_MEAN_KEYS:
                        per_rollout_sum = distributed.cp_size * sum_of_sample_mean(tensor).item()
                        stat = (per_rollout_sum, num_rollouts / distributed.dp_size)
                    else:
                        stat = (tensor.mean().item() * distributed.cp_size * len(value), len(value))
                else:
                    stat = (float(sum(value)), len(value))
            elif isinstance(value, torch.Tensor):
                stat = (value.float().mean().item(), 1)
            else:
                raise ValueError(f"Unsupported type: {type(value)} for key: {key}")
            stats[key] = stat

        keys = sorted(stats)
        totals = torch.tensor([stats[key] for key in keys], dtype=torch.float64, device=distributed.device)
        dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=self.data_parallel_group)
        if dist.get_rank(group=self.data_parallel_group) != 0:
            return

        payload = {f"rollout/{key}": (total / count).item() for key, (total, count) in zip(keys, totals, strict=True)}
        logger.info(f"rollout {rollout_id}: {payload}")
        payload["rollout/step"] = compute_rollout_step(self.args, rollout_id)
        logging_utils.log(self.args, payload, step_key="rollout/step")

    def _log_perf_data(self, rollout_id: int) -> None:
        """
        Log the perf/* metrics of one rollout, as train_metric_utils.log_perf_data does for Megatron.
        """
        timer_instance = Timer()
        timings = dict(timer_instance.log_dict())
        timer_instance.reset()

        if dist.get_rank() != 0:
            return

        payload = dict()
        for key, value in timings.items():
            payload[f"perf/{key}_time"] = value
        train_time = payload.get("perf/actor_train_time", 0.0)
        if train_time > 0:
            total_flops = calculate_fwd_flops(seqlens=timer_instance.seq_lens, args=self.args)
            total_fwd_flops = total_flops / dist.get_world_size() / 1e12
            payload["perf/actor_train_tflops"] = 3 * total_fwd_flops / train_time
            payload["perf/actor_train_tok_per_s"] = sum(timer_instance.seq_lens) / train_time

        # step_time and wait_time_ratio, which log_perf_data also derives.
        wait, train = payload.get("perf/train_wait_time"), payload.get("perf/train_time")
        if wait is not None and train is not None and wait + train > 0:
            payload["perf/step_time"] = wait + train
            payload["perf/wait_time_ratio"] = wait / (wait + train)

        logger.info(f"perf {rollout_id}: {payload}")
        payload["rollout/step"] = compute_rollout_step(self.args, rollout_id)
        logging_utils.log(self.args, payload, step_key="rollout/step")

    def train(self, rollout_id: int, rollout_data_ref: Box, external_data: None = None) -> None:
        """
        Train on one rollout, running the optimizer steps build_dp_schedule split it into.

        The first step of the process is wrapped in pithtrain.kernels.tune_kernels, as pithtrain
        pretraining does: before it to install the cached launch configs, after it to tune the
        shapes it used. Untuned kernels run their default configs.
        """
        if self.args.debug_rollout_only:
            return None

        if self.args.offload_train:
            self.wake_up()

        with timer("data_preprocess"):
            rollout_data = self._get_rollout_data(rollout_data_ref)
            if self.args.compute_advantages_and_returns:
                compute_advantages_and_returns(self.args, rollout_data)

        self._log_rollout_data(rollout_id, rollout_data)

        num_microbatches = rollout_data["num_microbatches"]
        global_batch_sizes = rollout_data["global_batch_sizes"]
        micro_batch_indices = rollout_data["micro_batch_indices"]
        steps_per_rollout = len(global_batch_sizes)

        offset = 0
        with inverse_timer("train_wait"), timer("actor_train"), timer("train"):
            for step_id, (step_num_mbs, step_global_batch_size) in enumerate(
                zip(num_microbatches, global_batch_sizes, strict=True)
            ):
                step_indices = micro_batch_indices[offset : offset + step_num_mbs]
                offset += step_num_mbs
                train_step = rollout_id * steps_per_rollout + step_id
                first_step = not self._kernels_tuned
                if first_step:
                    tune_kernels()
                self._train_one_step(train_step, rollout_data, step_indices, step_global_batch_size)
                if first_step:
                    tune_kernels()
                    self._kernels_tuned = True
        assert offset == len(micro_batch_indices), f"{offset=} != {len(micro_batch_indices)=}"

        self.prof.step(rollout_id=rollout_id)
        self._log_perf_data(rollout_id)

        if self.args.offload_train:
            del rollout_data
            self.sleep()
        return None
