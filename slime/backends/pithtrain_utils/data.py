"""
Build PithTrain micro-batches from the rollout data of one DP rank.

Each micro-batch is one packed (1, T) row: the samples build_dp_schedule assigned to it,
concatenated along T, with cu_seqlens holding the int32 offsets [0, ..., T]. Under FP8 training a
padding document follows them up to a multiple of 128 tokens (see padded_num_tokens). The loss
masks pass through unchanged and loss.py applies them, so no label is set to -100.

With a multi-token-prediction layer the micro-batch also carries its inputs: epilog_inputs holds
the next tokens the layer embeds, and ObjectiveInputs the labels one token further with the loss
masks shifted to them.
"""

import argparse
from dataclasses import dataclass

import torch
from pithtrain.pipeline import Microbatch

from slime.utils.types import RolloutBatch


@dataclass(frozen=True)
class ObjectiveInputs:
    """
    The inputs the objective needs for one packed micro-batch.

    The pipeline passes them to the objective on the rank that holds the final model outputs.
    advantages and rollout_log_probs are set under RL and are None under SFT.

    Attributes:
        targets: int64, the next token at every packed position, so logits[t] is scored against
            targets[t]. The last position of each sample holds 0 and is never scored.
        response_spans: one (start, length) per sample, the packed positions whose logits score
            that sample's response.
        loss_masks: one mask per sample, with one element per response token.
        sample_denominators: the per-sample loss denominators from rollout_mask_sums, or None to
            use each sample's own mask sum.
        advantages: the per-token advantages of every response, concatenated in response_spans
            order.
        rollout_log_probs: SGLang's per-token log-probs, concatenated in response_spans order.
            They are the old log-probs under --use-rollout-logprobs, and otherwise feed only the
            train_rollout_logprob_abs_diff metric.
        mtp_targets: int64, the token after targets at every packed position, the label of the
            multi-token-prediction layer, or None without one. The last two positions of each
            sample hold 0 and are never scored.
        mtp_loss_masks: one mask per sample for the MTP logits over response_spans, or None. The
            MTP logits at a span position predict the token the next position's logits score, so
            each mask is the loss mask shifted one token earlier, with 0 at the span's last position.
    """

    targets: torch.Tensor
    response_spans: list[tuple[int, int]]
    loss_masks: list[torch.Tensor]
    sample_denominators: torch.Tensor | None
    advantages: torch.Tensor | None = None
    rollout_log_probs: torch.Tensor | None = None
    mtp_targets: torch.Tensor | None = None
    mtp_loss_masks: list[torch.Tensor] | None = None

    def num_loss_tokens(self) -> torch.Tensor:
        """
        The number of loss tokens in this micro-batch, counting at least one per sample.
        """
        return sum(torch.clamp_min(mask.sum(), 1) for mask in self.loss_masks)


def padded_num_tokens(args: argparse.Namespace, num_tokens: int) -> int:
    """
    The tokens of a micro-batch of num_tokens once padded. FP8 training rounds up to a multiple of
    128: the weight gradient of an FP8 linear contracts over the tokens, in a DeepGEMM GEMM that
    requires it.
    """
    if not args.pithtrain.training.fp8:
        return num_tokens
    return -(-num_tokens // 128) * 128


def _build_microbatch(
    args: argparse.Namespace, rollout_data: RolloutBatch, indices: list[int], device: torch.device, mtp: bool
) -> Microbatch:
    tokens = [rollout_data["tokens"][i] for i in indices]
    total_lengths = [int(rollout_data["total_lengths"][i]) for i in indices]
    response_lengths = [int(rollout_data["response_lengths"][i]) for i in indices]
    loss_masks = [rollout_data["loss_masks"][i] for i in indices]

    offsets = [0]
    for token_ids in tokens:
        offsets.append(offsets[-1] + token_ids.size(0))
    num_tokens = offsets[-1]
    num_padded = padded_num_tokens(args, num_tokens)

    # PithTrain's rotary cache holds sequence_length positions and is indexed without a bounds check.
    max_tokens = args.pithtrain.training.sequence_length
    assert num_padded <= max_tokens, (
        f"packed micro-batch holds {num_padded} tokens, above training.sequence_length "
        f"({max_tokens}). Raise it in the --pithtrain-config file, or lower --max-tokens-per-gpu "
        f"so slime packs smaller micro-batches. Sample lengths here: {total_lengths}."
    )

    targets = torch.zeros(num_padded, dtype=torch.long, device=device)
    mtp_targets = torch.zeros_like(targets) if mtp else None
    mtp_loss_masks: list[torch.Tensor] | None = [] if mtp else None
    response_spans: list[tuple[int, int]] = []
    for offset, token_ids, total_length, response_length, loss_mask in zip(
        offsets[:-1], tokens, total_lengths, response_lengths, loss_masks, strict=True
    ):
        assert token_ids.size(0) == total_length, f"{token_ids.size(0)=} != {total_length=}"
        prompt_length = total_length - response_length
        assert prompt_length >= 1, (
            f"sample has {prompt_length} prompt tokens ({total_length=}, {response_length=}); the "
            f"first response token is scored by the logits of the token before it, which would "
            f"fall into the previous document of this packed micro-batch."
        )
        targets[offset : offset + total_length - 1] = token_ids[1:total_length]
        response_spans.append((offset + prompt_length - 1, response_length))
        if mtp:
            mtp_targets[offset : offset + total_length - 2] = token_ids[2:total_length]
            mtp_loss_masks.append(torch.cat([loss_mask[1:], loss_mask.new_zeros(1)]))

    sample_denominators = None
    if "rollout_mask_sums" in rollout_data:
        sample_denominators = rollout_data["rollout_mask_sums"][indices]

    input_ids = torch.cat(tokens)
    if num_padded > num_tokens:
        # A document of its own, so it attends to no sample; no response span scores it.
        input_ids = torch.cat([input_ids, input_ids.new_zeros(num_padded - num_tokens)])
        offsets.append(num_padded)

    # The MTP layer embeds the token after each input token: targets holds those ids, with 0 at the
    # positions nothing scores.
    return Microbatch(
        model_inputs=(input_ids.unsqueeze(0),),
        cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=device),
        objective_inputs=ObjectiveInputs(
            targets=targets,
            response_spans=response_spans,
            loss_masks=loss_masks,
            sample_denominators=sample_denominators,
            advantages=_concat_response_field(rollout_data, "advantages", indices),
            rollout_log_probs=_concat_response_field(rollout_data, "rollout_log_probs", indices),
            mtp_targets=mtp_targets,
            mtp_loss_masks=mtp_loss_masks,
        ),
        epilog_inputs=(targets.unsqueeze(0),) if mtp else (),
    )


def _concat_response_field(rollout_data: RolloutBatch, key: str, indices: list[int]) -> torch.Tensor | None:
    """
    Concatenate a per-response-token field over the samples of one micro-batch, in response_spans
    order. Return None if the rollout data has no such field.
    """
    if key not in rollout_data:
        return None
    return torch.cat([rollout_data[key][i] for i in indices], dim=0)


def get_microbatches(
    args: argparse.Namespace,
    rollout_data: RolloutBatch,
    micro_batch_indices: list[list[int]],
    device: torch.device,
    mtp: bool = False,
) -> list[Microbatch]:
    """
    Build the micro-batches of one training step, in the order slime scheduled them.

    micro_batch_indices holds one list of local sample indices per micro-batch. build_dp_schedule
    makes their count a multiple of pithtrain.pipeline.min_chunks. mtp adds the inputs of a
    multi-token-prediction layer.
    """
    return [_build_microbatch(args, rollout_data, indices, device, mtp) for indices in micro_batch_indices]
