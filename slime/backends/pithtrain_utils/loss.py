"""
The SFT and policy objectives, in the objective(model_outputs, objective_inputs) shape PithTrain
expects.

Semantics match sft_loss_function and policy_loss_function in megatron_utils/loss.py, and both
reduce through the same get_sum_of_sample_mean under the same --calculate-per-token-loss
semantics. The loss masks arrive from data.py and are applied as per-token weights, so the -100
label convention of PithTrain is never used.

Both return the unnormalized sum over one micro-batch. DualPipeV.step only accumulates
micro-batch gradients and apply_fsdp sets the gradient divide factor to 1.0, so nothing needs
cancelling, and actor.py applies the single global divisor once after model.step returns. The
reported metrics are unnormalized on the same terms, so the actor divides them by the same number.
"""

import argparse
from collections.abc import Callable
from dataclasses import replace

import torch
from pithtrain.contexts import distributed
from torch.distributed import ProcessGroup

from slime.utils.distributed_utils import distributed_masked_whiten
from slime.utils.misc import load_function
from slime.utils.ppo_utils import (
    calculate_log_probs_and_entropy,
    compute_approx_kl,
    compute_policy_loss,
    get_advantages_and_returns_batch,
    get_grpo_returns,
    get_reinforce_plus_plus_baseline_advantages,
    get_reinforce_plus_plus_returns,
    importance_weights,
)
from slime.utils.types import RolloutBatch

from .data import ObjectiveInputs

Objective = Callable[[tuple[torch.Tensor, ...], ObjectiveInputs], tuple[torch.Tensor, dict[str, torch.Tensor]]]


def get_sum_of_sample_mean(
    response_lengths: list[int],
    loss_masks: list[torch.Tensor],
    sample_denominators: torch.Tensor | None,
    calculate_per_token_loss: bool,
    cp_size: int,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """
    Build the per-micro-batch reducer over a concatenated vector of length sum(response_lengths).

    When calculate_per_token_loss is false, each sample's masked values are divided by its own
    denominator first: sample_denominators holds the mask weight of the whole rollout a sample
    belongs to, so a rollout split across micro-batches still gets one denominator, and None falls
    back to the sample's own mask sum. When it is true the reduction is a plain masked sum.

    Both reducers seed the sum with a zero tensor rather than Python's 0, so a micro-batch with
    nothing to reduce still returns something the caller can detach and log.
    """
    if cp_size > 1:
        raise NotImplementedError(
            f"get_sum_of_sample_mean does not support context_parallel_size={cp_size}: the loss "
            f"masks would have to be sliced into the same zigzag chunks as the tokens."
        )

    if sample_denominators is None:
        sample_denominators = [mask.sum() for mask in loss_masks]

    def sum_of_sample_mean(values: torch.Tensor) -> torch.Tensor:
        return sum(
            (
                (chunk * mask).sum() / torch.clamp_min(denominator, 1)
                for chunk, mask, denominator in zip(
                    values.split(response_lengths, dim=0), loss_masks, sample_denominators, strict=True
                )
            ),
            values.new_zeros(()),
        )

    def sum_of_token(values: torch.Tensor) -> torch.Tensor:
        return sum(
            (
                (chunk * mask).sum()
                for chunk, mask in zip(values.split(response_lengths, dim=0), loss_masks, strict=True)
            ),
            values.new_zeros(()),
        )

    return sum_of_token if calculate_per_token_loss else sum_of_sample_mean


def _response_log_probs(
    args: argparse.Namespace,
    logits: torch.Tensor,
    vocab_parallel_group: ProcessGroup,
    objective_inputs: ObjectiveInputs,
    with_entropy: bool,
    with_entropy_grad: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Per-token log-probs and entropy over the response spans of one packed micro-batch.

    vocab_parallel_group is what calculate_log_probs_and_entropy reduces the softmax denominator
    over. PithTrain never shards the vocabulary, so it holds this rank alone, never None, which
    that helper resolves to WORLD. Without with_entropy_grad the entropy is a metric only and
    keeps nothing alive for backward.
    """
    assert logits.dim() == 3 and logits.size(0) == 1, f"expected packed [1, T, V] logits, got {logits.shape}"

    log_probs, entropy = calculate_log_probs_and_entropy(
        logits.squeeze(0).contiguous(),
        objective_inputs.targets,
        vocab_parallel_group,
        with_entropy=with_entropy,
        chunk_size=args.log_probs_chunk_size,
        with_entropy_grad=with_entropy_grad,
    )
    spans = objective_inputs.response_spans
    log_probs = torch.cat([log_probs.squeeze(-1)[start : start + length] for start, length in spans], dim=0)
    if entropy is not None:
        entropy = torch.cat([entropy[start : start + length] for start, length in spans], dim=0)
    return log_probs, entropy


def _get_reducer(
    args: argparse.Namespace, objective_inputs: ObjectiveInputs, dtype: torch.dtype, cp_size: int
) -> Callable[[torch.Tensor], torch.Tensor]:
    return get_sum_of_sample_mean(
        [length for _, length in objective_inputs.response_spans],
        [mask.to(dtype=dtype) for mask in objective_inputs.loss_masks],
        objective_inputs.sample_denominators,
        args.calculate_per_token_loss,
        cp_size,
    )


def _unpack_outputs(model_outputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor | None]:
    """
    Split the model outputs into the logits and the multi-token-prediction logits, None without an
    MTP layer. PithTrain returns the pair from a model that has one.
    """
    logits, *mtp_logits = model_outputs
    assert len(mtp_logits) <= 1, f"expected (logits,) or (logits, mtp_logits), got {len(model_outputs)} outputs"
    return logits, (mtp_logits[0] if mtp_logits else None)


def _mtp_loss(
    args: argparse.Namespace,
    mtp_logits: torch.Tensor,
    vocab_parallel_group: ProcessGroup,
    objective_inputs: ObjectiveInputs,
    cp_size: int,
) -> torch.Tensor:
    """
    The cross-entropy of the MTP logits over the response tokens they predict, reduced as the main
    loss is: the same reducer and denominators, with each sample's mask shifted to the tokens the MTP
    layer predicts (the first response token is none of them). The gradient reaches the MTP layer
    alone, as on the Megatron backend under mtp_detach_heads: PithTrain feeds the layer the detached
    trunk state and embedding, and detaches the shared head's weight on its path.
    """
    assert (
        objective_inputs.mtp_targets is not None and objective_inputs.mtp_loss_masks is not None
    ), "the model has an MTP layer, but the micro-batch carries no MTP targets"
    inputs = replace(
        objective_inputs, targets=objective_inputs.mtp_targets, loss_masks=objective_inputs.mtp_loss_masks
    )
    log_probs, _ = _response_log_probs(args, mtp_logits, vocab_parallel_group, inputs, with_entropy=False)
    return -_get_reducer(args, inputs, log_probs.dtype, cp_size)(log_probs)


def make_sft_objective(args: argparse.Namespace, vocab_parallel_group: ProcessGroup, cp_size: int) -> Objective:
    """
    Build the closure DualPipeV.step invokes once per micro-batch for supervised fine-tuning.

    The engine calls it as objective(model_outputs, objective_inputs) on the rank holding the final
    model outputs, pipeline rank 0 under the V shape, and expects a (loss, objective_output) pair.
    The loss is backpropagated and detached in place, so the second element holds detached copies
    the actor can still read after the step.
    """

    def objective(
        model_outputs: tuple[torch.Tensor, ...], objective_inputs: ObjectiveInputs
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits, mtp_logits = _unpack_outputs(model_outputs)
        log_probs, _ = _response_log_probs(args, logits, vocab_parallel_group, objective_inputs, with_entropy=False)
        loss = -_get_reducer(args, objective_inputs, log_probs.dtype, cp_size)(log_probs)
        metrics = dict()
        if mtp_logits is not None:
            mtp_loss = _mtp_loss(args, mtp_logits, vocab_parallel_group, objective_inputs, cp_size)
            loss = loss + args.mtp_loss_scaling_factor * mtp_loss
            metrics["mtp_loss"] = mtp_loss.detach()

        # An all-zero-length micro-batch reduces to the Python int 0, which DualPipeV cannot
        # backpropagate. The zero multiple makes it a tensor and keeps the autograd graph connected
        # to every model output.
        if log_probs.numel() == 0:
            loss = loss + 0 * sum(output.sum() for output in model_outputs)
        metrics["loss"] = loss.detach()

        return loss, metrics

    return objective


def make_policy_objective(args: argparse.Namespace, vocab_parallel_group: ProcessGroup, cp_size: int) -> Objective:
    """
    Build the closure DualPipeV.step invokes once per micro-batch for a policy gradient.

    The importance ratio needs log-probs from the policy that generated the rollout. This backend
    runs one optimizer step per rollout, so at the moment the objective
    sees a micro-batch the training policy *is* that policy and the detached current log-probs are
    the old ones exactly, which is why there is no separate forward-only log-probability pass here.
    That equality is a property of the schedule, not of the objective: an asynchronous rollout
    trains on samples from older policies, and then the old log-probs have to arrive on
    objective_inputs instead. --use-rollout-logprobs swaps in the per-token log-probs SGLang recorded,
    those of the behavior policy, as policy_loss_function does on the Megatron backend, and validate_args
    requires it whenever the rollout is asynchronous.
    """

    def objective(
        model_outputs: tuple[torch.Tensor, ...], objective_inputs: ObjectiveInputs
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        logits, mtp_logits = _unpack_outputs(model_outputs)
        if args.rollout_temperature != 1.0:
            logits = logits / args.rollout_temperature

        # Entropy is always reported, as the Megatron backend does, but it enters the graph only
        # when it is part of the loss.
        with_entropy_grad = args.entropy_coef != 0
        log_probs, entropy = _response_log_probs(
            args,
            logits,
            vocab_parallel_group,
            objective_inputs,
            with_entropy=True,
            with_entropy_grad=with_entropy_grad,
        )
        assert objective_inputs.advantages is not None, "the policy objective needs advantages on the micro-batch"
        advantages = objective_inputs.advantages.to(dtype=log_probs.dtype)
        rollout_log_probs = objective_inputs.rollout_log_probs

        if args.use_rollout_logprobs:
            assert rollout_log_probs is not None, "--use-rollout-logprobs needs SGLang's log-probs on the rollout"
            if rollout_log_probs.shape != log_probs.shape:
                raise ValueError("Stored behavior log-probs must match response log-prob shape")
            if not torch.isfinite(rollout_log_probs).all():
                raise ValueError("Stored behavior log-probs must be finite")
            old_log_probs = rollout_log_probs.detach().to(dtype=log_probs.dtype)
        else:
            old_log_probs = log_probs.detach()
        ppo_kl = old_log_probs - log_probs
        pg_loss, pg_clipfrac = compute_policy_loss(
            ppo_kl, advantages, args.eps_clip, args.eps_clip_high, eps_clip_c=args.eps_clip_c
        )

        if args.use_tis:
            assert rollout_log_probs is not None, "--use-tis needs SGLang's log-probs on the rollout"
            tis = torch.exp(log_probs.detach() - rollout_log_probs.to(dtype=log_probs.dtype))
            tis_weights = importance_weights(tis, mode="tis", low=args.tis_clip_low, high=args.tis_clip)
            pg_loss = pg_loss * tis_weights

        reducer = _get_reducer(args, objective_inputs, log_probs.dtype, cp_size)
        pg_loss = reducer(pg_loss)
        loss = pg_loss
        metrics = dict()
        if args.use_tis:
            metrics["ois"] = reducer((-ppo_kl).exp()).detach()
            metrics["tis"] = reducer(tis).detach()
            metrics["tis_clipfrac"] = reducer((tis_weights != tis).to(tis.dtype)).detach()
            metrics["tis_abs"] = reducer((tis - 1).abs()).detach()
        metrics["pg_loss"] = pg_loss.detach()
        metrics["pg_clipfrac"] = reducer(pg_clipfrac).detach()
        metrics["ppo_kl"] = reducer(ppo_kl).detach()
        entropy_loss = reducer(entropy)
        if with_entropy_grad:
            loss = loss - args.entropy_coef * entropy_loss
        metrics["entropy_loss"] = entropy_loss.detach()

        # The train-inference gap, per token. With rollout routing replay on and a fresh weight
        # sync this is the single number that says whether the trainer and SGLang agree about the
        # model, which no comparison of two training backends against each other can establish.
        if rollout_log_probs is not None:
            compared = log_probs if args.use_rollout_logprobs else old_log_probs
            metrics["train_rollout_logprob_abs_diff"] = reducer(
                (compared - rollout_log_probs.to(dtype=log_probs.dtype)).abs()
            ).detach()

        # The draft the engines decode with: its cross-entropy, scaled into the loss as on Megatron.
        if mtp_logits is not None:
            mtp_loss = _mtp_loss(args, mtp_logits, vocab_parallel_group, objective_inputs, cp_size)
            loss = loss + args.mtp_loss_scaling_factor * mtp_loss
            metrics["mtp_loss"] = mtp_loss.detach()

        if log_probs.numel() == 0:
            loss = loss + 0 * sum(output.sum() for output in model_outputs)
        metrics["loss"] = loss.detach()

        return loss, metrics

    return objective


def apply_opd_kl_to_advantages(
    args: argparse.Namespace,
    rollout_data: RolloutBatch,
    advantages: list[torch.Tensor],
    student_log_probs: list[torch.Tensor] | None,
) -> None:
    """Apply on-policy distillation KL penalty to advantages.

    Computes reverse KL (student_logp - teacher_logp) and adds weighted penalty
    to advantages in-place. This is orthogonal to the base advantage estimator.

    Args:
        args: Configuration containing `use_opd` and `opd_kl_coef`.
        rollout_data: Dict containing "teacher_log_probs".
        advantages: List of advantage tensors to modify in-place.
        student_log_probs: List of student log-probability tensors.

    References:
        https://github.com/thinking-machines-lab/tinker-cookbook/blob/main/tinker_cookbook/distillation/train_on_policy.py
    """

    if student_log_probs is None:
        return

    teacher_log_probs = rollout_data.get("teacher_log_probs")
    if teacher_log_probs is None:
        raise ValueError(f"OPD with opd_type='{args.opd_type}' requires teacher_log_probs, but it is missing.")

    device = student_log_probs[0].device
    teacher_log_probs = [t.to(device=device) for t in teacher_log_probs]

    reverse_kls = []
    for i, adv in enumerate(advantages):
        reverse_kl = student_log_probs[i] - teacher_log_probs[i]
        advantages[i] = adv - args.opd_kl_coef * reverse_kl
        reverse_kls.append(reverse_kl)

    # Store reverse KL for logging
    rollout_data["opd_reverse_kl"] = reverse_kls


def compute_advantages_and_returns(args: argparse.Namespace, rollout_data: RolloutBatch) -> None:
    """Compute advantages and returns in-place based on `args.advantage_estimator`.

    PithTrain's copy of megatron_utils/loss.py::compute_advantages_and_returns: the same body,
    reading the parallel layout from pithtrain.contexts.distributed instead of mpu. Mirror
    upstream changes to that function here.

    This function extracts rewards, log-probs, values, and masks from
    `rollout_data`, computes KL divergences, then applies the chosen advantage
    estimator. Supported methods: "grpo", "gspo", "cispo", "ppo",
    "reinforce_plus_plus", and "reinforce_plus_plus_baseline". When
    `args.normalize_advantages` is True, advantages are whitened across the
    data-parallel-with-context-parallel group using masked statistics.

    Early returns if both `log_probs` and `values` are None (intermediate
    pipeline stages).

    If ``args.custom_advantage_function_path`` is set, it is called after KL computation
    and must populate ``rollout_data["advantages"]`` and
    ``rollout_data["returns"]``.

    Args:
        args: Configuration specifying estimator type, KL coefficient,
            normalization settings, and other hyperparameters.
        rollout_data: Dict containing input lists ("log_probs", "ref_log_probs",
            "rewards", "values", "response_lengths", "loss_masks",
            "total_lengths"). Modified in-place to add "advantages" and
            "returns" keys, each mapping to lists of tensors per sample.
    """
    rollout_log_probs: list[torch.Tensor] | None = rollout_data.get("rollout_log_probs")
    log_probs: list[torch.Tensor] | None = (
        rollout_log_probs if args.use_rollout_logprobs else rollout_data.get("log_probs")
    )
    ref_log_probs: list[torch.Tensor] = rollout_data.get("ref_log_probs")
    rewards: list[float] = rollout_data.get("rewards")
    values: None | list[torch.Tensor] = rollout_data.get("values")
    response_lengths: list[int] = rollout_data.get("response_lengths")
    loss_masks: list[torch.Tensor] = rollout_data.get("loss_masks")
    total_lengths: list[int] = rollout_data.get("total_lengths")
    # return when not the output stage, pipeline rank 0 under DualPipeV's V shape.
    if distributed.pp_rank != 0:
        return

    if args.kl_coef == 0 or not log_probs:
        # when kl_coef is 0, we won't compute ref_log_prob
        xs = log_probs or rollout_log_probs or values
        kl = [torch.zeros_like(x, dtype=torch.float32, device=x.device) for x in xs]
    else:
        kl = [
            compute_approx_kl(
                log_probs[i],
                ref_log_probs[i],
                kl_loss_type=args.kl_loss_type,
            )
            for i in range(len(log_probs))
        ]
    rollout_data["kl"] = kl

    if args.custom_advantage_function_path is not None:
        custom_adv_fn = load_function(args.custom_advantage_function_path)
        custom_adv_fn(args, rollout_data)
        advantages, returns = rollout_data["advantages"], rollout_data["returns"]

    elif args.advantage_estimator in ["grpo", "gspo", "cispo"]:
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        returns = get_grpo_returns(rewards, kl)
        # TODO: is the copy necessary?
        advantages = [r for r in returns]

    elif args.advantage_estimator == "ppo":
        old_rewards = rewards
        rewards = []
        kl_coef = -args.kl_coef
        cp_rank = distributed.cp_rank
        for reward, per_token_kl in zip(old_rewards, kl, strict=False):
            token_level_rewards = per_token_kl * kl_coef
            if cp_rank == 0:
                token_level_rewards[-1] += reward
            rewards.append(token_level_rewards)
        advantages, returns = get_advantages_and_returns_batch(
            total_lengths, response_lengths, values, rewards, args.gamma, args.lambd
        )

    elif args.advantage_estimator == "reinforce_plus_plus":
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        returns = get_reinforce_plus_plus_returns(
            rewards=rewards,
            kl=kl,
            loss_masks=loss_masks,
            response_lengths=response_lengths,
            total_lengths=total_lengths,
            kl_coef=args.kl_coef,
            gamma=args.gamma,
        )
        advantages = [r for r in returns]

    elif args.advantage_estimator == "reinforce_plus_plus_baseline":
        rewards = torch.tensor(rewards, dtype=torch.float32, device=kl[0].device)
        advantages = get_reinforce_plus_plus_baseline_advantages(
            rewards=rewards,
            kl=kl,
            kl_coef=args.kl_coef,
        )
        returns = advantages

    else:
        raise NotImplementedError(f"advantage_estimator {args.advantage_estimator} is not supported. ")

    # Apply on-policy distillation KL penalty to advantages (orthogonal to advantage estimator)
    if args.use_opd:
        apply_opd_kl_to_advantages(
            args=args,
            rollout_data=rollout_data,
            advantages=advantages,
            student_log_probs=log_probs,
        )

    # TODO: OpenRLHF always does advantages normalization but veRL doesn't seem to do it.
    if args.normalize_advantages:
        all_advs = torch.cat(advantages)
        cp_size = distributed.cp_size
        # PithTrain has no context parallelism (validate_args refuses it), so the per-rank CP
        # mask slicing of the Megatron version has nothing to slice.
        assert cp_size == 1, "PithTrain has no context parallelism"
        all_masks = torch.cat(loss_masks)

        assert (
            all_advs.size() == all_masks.size()
        ), f"Shape mismatch before whitening: advantages {all_advs.size()}, masks {all_masks.size()}"
        # `all_advs` / `all_masks` only cover the tokens this CP rank owns, so the
        # statistics must be reduced over the DP group *with* context parallel.
        # The CP-excluding group makes every CP rank whiten its own zigzag slice
        # with its own mean/var, i.e. the two halves of one sequence get
        # different affine transforms.
        #
        # This has to stay unconditional: a CP rank can legitimately own zero
        # response tokens (prompt-heavy sequences put both of its chunks inside
        # the prompt), and skipping the collective on just that rank would
        # desync the all_reduce. `distributed_masked_whiten` handles an empty
        # local tensor — it contributes 0 to the reduced sums.
        dp_cp_group = distributed.attn_mesh["dp", "cp"]._flatten().get_group()

        whitened_advs_flat = distributed_masked_whiten(
            all_advs,
            all_masks,
            process_group=dp_cp_group,
            shift_mean=True,
        )
        chunk_lengths = [chunk.size(0) for chunk in advantages]
        advantages = list(torch.split(whitened_advs_flat, chunk_lengths))

    rollout_data["advantages"] = advantages
    rollout_data["returns"] = returns
