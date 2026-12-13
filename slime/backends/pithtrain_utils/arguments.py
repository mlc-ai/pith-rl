"""
The arguments of the PithTrain backend.

slime.utils.arguments.parse_args calls pithtrain_parse_args under --train-backend pithtrain. It
builds the parser and derives the model shape from the HuggingFace config. validate_args runs after
slime_validate_args and refuses what this backend does not implement. The module does not import
pithtrain, so it imports without it.

--pithtrain-config names a PithTrainActorCfg by dotted path, as --rollout-function-path names a
function. The config is stored as args.pithtrain and is the source of truth: the slime arguments
for the same values are copied from it. The Megatron-named arguments exist for shared slime code
that reads them from args, mainly the model shape in flops_utils.py.
"""

import argparse
import os
from collections.abc import Callable

from transformers import AutoConfig, PretrainedConfig

from slime.utils.misc import load_function
from slime.utils.ppo_utils import get_pg_loss_type

__all__ = ["is_async_rollout", "pithtrain_parse_args", "validate_args"]


def _add_pithtrain_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """
    Add the arguments of the PithTrain backend.
    """
    group = parser.add_argument_group(title="pithtrain")
    group.add_argument("--pithtrain-config", type=str, required=True, help="Path to the PithTrainActorCfg.")
    return parser


def _add_megatron_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """
    Add the arguments that shared slime code reads under the Megatron names.
    """
    group = parser.add_argument_group(title="megatron")
    # Read by slime/utils/flops_utils.py
    group.add_argument("--num-layers", type=int, default=None)
    group.add_argument("--hidden-size", type=int, default=None)
    group.add_argument("--ffn-hidden-size", type=int, default=None)
    group.add_argument("--num-attention-heads", type=int, default=None)
    group.add_argument("--num-query-groups", type=int, default=None)
    group.add_argument("--kv-channels", type=int, default=None)
    group.add_argument("--vocab-size", type=int, default=None)
    group.add_argument("--num-experts", type=int, default=None)
    group.add_argument("--moe-ffn-hidden-size", type=int, default=None)
    group.add_argument("--moe-router-topk", type=int, default=None)
    group.add_argument("--moe-shared-expert-intermediate-size", type=int, default=None)
    group.add_argument("--multi-latent-attention", action=argparse.BooleanOptionalAction, default=None)
    group.add_argument("--q-lora-rank", type=int, default=None)
    group.add_argument("--kv-lora-rank", type=int, default=None)
    group.add_argument("--qk-head-dim", type=int, default=None)
    group.add_argument("--qk-pos-emb-head-dim", type=int, default=None)
    group.add_argument("--v-head-dim", type=int, default=None)
    # Read by slime/observability/profile_utils.py
    group.add_argument("--use-pytorch-profiler", action="store_true", default=False)
    group.add_argument("--profile-step-start", type=int, default=10)
    group.add_argument("--profile-step-end", type=int, default=12)
    group.add_argument("--tensorboard-dir", type=str, default=None)
    group.add_argument("--memory-snapshot-path", type=str, default="snapshot.pickle")
    return parser


def _derive_model_shape(args: argparse.Namespace, hf_config: PretrainedConfig) -> None:
    """
    Fill the Megatron-named model-shape arguments from the HuggingFace config.
    """
    # Multimodal configs keep the language model under text_config.
    config = getattr(hf_config, "text_config", hf_config)
    # The HuggingFace spellings of each argument, tried in order.
    spellings = dict()
    spellings["num_layers"] = ("num_hidden_layers",)
    spellings["hidden_size"] = ("hidden_size",)
    spellings["ffn_hidden_size"] = ("intermediate_size",)
    spellings["num_attention_heads"] = ("num_attention_heads",)
    spellings["num_query_groups"] = ("num_key_value_heads",)
    spellings["vocab_size"] = ("vocab_size",)
    spellings["num_experts"] = ("n_routed_experts", "num_experts", "num_local_experts")
    spellings["moe_ffn_hidden_size"] = ("moe_intermediate_size",)
    spellings["moe_router_topk"] = ("num_experts_per_tok", "experts_per_token", "moe_topk")
    spellings["moe_shared_expert_intermediate_size"] = ("shared_expert_intermediate_size",)
    spellings["q_lora_rank"] = ("q_lora_rank",)
    spellings["kv_lora_rank"] = ("kv_lora_rank",)
    spellings["qk_head_dim"] = ("qk_nope_head_dim",)
    spellings["qk_pos_emb_head_dim"] = ("qk_rope_head_dim",)
    spellings["v_head_dim"] = ("v_head_dim",)
    # The multi-token-prediction layers PithTrain builds from the config; --mtp-num-layers names the
    # same count to Megatron.
    spellings["mtp_num_layers"] = ("num_nextn_predict_layers",)
    for name, candidates in spellings.items():
        value = None
        for candidate in candidates:
            value = getattr(config, candidate, None)
            if value is not None:
                break
        setattr(args, name, value)

    # No num_key_value_heads means one group per head. Under DeepSeek's multi-latent attention,
    # kv_channels is the sum of the no-position and rotary head dims.
    if args.num_query_groups is None:
        args.num_query_groups = args.num_attention_heads
    args.multi_latent_attention = args.kv_lora_rank is not None
    if args.multi_latent_attention:
        args.kv_channels = (args.qk_head_dim or 0) + (args.qk_pos_emb_head_dim or 0)
    elif getattr(config, "head_dim", None) is not None:
        args.kv_channels = config.head_dim
    else:
        args.kv_channels = args.hidden_size // args.num_attention_heads
    # A dense model has no expert fields and no MoE layer, so nothing below it applies.
    if args.num_experts is None:
        args.moe_layer_freq = [0] * args.num_layers
        return
    # gpt-oss keeps the expert FFN width in intermediate_size and has no moe_intermediate_size.
    # DeepSeek gives its shared expert as a count of experts rather than a width.
    if args.moe_ffn_hidden_size is None:
        args.moe_ffn_hidden_size = args.ffn_hidden_size
    shared_experts = getattr(config, "n_shared_experts", None)
    if args.moe_shared_expert_intermediate_size is None and shared_experts:
        args.moe_shared_expert_intermediate_size = shared_experts * config.moe_intermediate_size
    # One entry per layer, 1 for MoE and 0 for dense. first_k_dense_replace is the DeepSeek dense
    # prefix, mlp_only_layers with decoder_sparse_step the Qwen3-MoE dense stride.
    first_k_dense = getattr(config, "first_k_dense_replace", None) or 0
    mlp_only = set(getattr(config, "mlp_only_layers", None) or ())
    sparse_step = getattr(config, "decoder_sparse_step", None) or 1
    args.moe_layer_freq = []
    for layer in range(args.num_layers):
        dense = layer < first_k_dense or layer in mlp_only or (layer + 1) % sparse_step != 0
        args.moe_layer_freq.append(0 if dense else 1)


def pithtrain_parse_args(
    extra_args_provider: Callable[[argparse.ArgumentParser], argparse.ArgumentParser],
    skip_hf_validate: bool = False,
) -> argparse.Namespace:
    """
    Parse the arguments, apply the config file, and derive the model shape from HuggingFace.
    """
    parser = argparse.ArgumentParser(description="slime with the PithTrain training backend", allow_abbrev=False)
    parser = _add_pithtrain_arguments(parser)
    parser = _add_megatron_arguments(parser)
    parser = extra_args_provider(parser)
    args, _ = parser.parse_known_args()
    cfg = load_function(args.pithtrain_config)

    args.pithtrain = cfg
    if args.hf_checkpoint is None:
        args.hf_checkpoint = str(cfg.training.model)
    args.lr = cfg.training.lr
    args.seed = cfg.training.seed
    # sglang_engine.py serves in fp16 when this is set. PithTrain never trains in fp16.
    args.fp16 = False
    args.distributed_timeout_minutes = round(cfg.distributed.timeout.total_seconds() / 60)
    args.rank, args.world_size = 0, args.actor_num_nodes * args.actor_num_gpus_per_node

    hf_config = AutoConfig.from_pretrained(str(cfg.training.model), trust_remote_code=True)
    _derive_model_shape(args, hf_config)
    return args


def is_async_rollout(args: argparse.Namespace) -> bool:
    """
    Whether a training batch can hold samples generated by a policy older than the one it trains.

    slime overlaps generation and training through the fully-async rollout function, which
    --flush-cache-interval other than 1 selects by default. Both need engines on GPUs of their own.
    """
    return "fully_async" in (args.rollout_function_path or "") or args.flush_cache_interval != 1


def validate_args(args: argparse.Namespace) -> None:
    """
    Refuse everything this backend does not implement, then fill in the derived values.
    """
    cfg = args.pithtrain

    if args.loss_type not in ("sft_loss", "policy_loss"):
        raise ValueError(
            f"PithRL doesn't support --loss-type {args.loss_type}: sft_loss and policy_loss are implemented."
        )
    if args.loss_type == "policy_loss" and not args.compute_advantages_and_returns:
        raise ValueError(
            "--loss-type policy_loss needs advantages, so it cannot be combined with "
            "--disable-compute-advantages-and-returns."
        )
    if args.advantage_estimator in ("gspo", "cispo"):
        raise ValueError(
            f"PithRL doesn't support --advantage-estimator {args.advantage_estimator}: both replace the "
            f"per-token ratio with one built from whole sequences, which needs the context-parallel "
            f"all-gather this backend has no context parallelism for."
        )
    if args.rollout_top_p != 1.0:
        raise ValueError(
            f"PithRL doesn't support --rollout-top-p {args.rollout_top_p}: the log-probs would have to be "
            f"renormalized over the nucleus, through the keep-mask path of calculate_log_probs_and_entropy."
        )
    for name in ("use_opsm", "custom_tis_function_path", "custom_pg_loss_reducer_function_path"):
        if getattr(args, name):
            raise ValueError(
                f"PithRL doesn't support --{name.replace('_', '-')}: the policy objective applies the "
                f"reducer once and has no second, mask-modified reducer to rebuild."
            )
    if args.get_mismatch_metrics:
        raise ValueError(
            "PithRL doesn't support --get-mismatch-metrics: on the Megatron backend the flag also turns on "
            "the TIS machinery. The metric it exists for, train/train_rollout_logprob_abs_diff, is reported "
            "unconditionally by the PithTrain policy objective whenever SGLang returned log-probs."
        )

    if cfg.distributed.context_parallel_size > 1:
        raise ValueError(
            f"PithRL doesn't support distributed.context_parallel_size "
            f"{cfg.distributed.context_parallel_size}: packed ring attention does not exist yet, "
            f"and the PithTrain model asserts cu_seqlens is None whenever cp_size > 1."
        )

    if args.use_critic:
        raise ValueError(
            "PithRL doesn't support --advantage-estimator ppo (--use-critic): the critic needs "
            "a second model and a value head."
        )
    if args.kl_coef != 0 or args.use_kl_loss:
        raise ValueError(
            "PithRL doesn't support --kl-coef / --use-kl-loss: a reference policy needs a second set of weights."
        )
    if args.use_opd:
        raise ValueError("PithRL doesn't support --use-opd: on-policy distillation needs a teacher policy.")

    if args.update_weight_mode != "full":
        raise ValueError(
            f"PithRL doesn't support --update-weight-mode {args.update_weight_mode}: delta sync diffs each "
            f"sync against a host-local base checkpoint this backend never writes."
        )
    if args.update_weight_transport == "disk":
        raise ValueError(
            "PithRL doesn't support --update-weight-transport disk: weights reach the engines over CUDA IPC "
            "when colocated and over a NCCL broadcast otherwise, and this backend writes no HuggingFace "
            "checkpoint for the engines to read."
        )
    if is_async_rollout(args) and args.colocate:
        raise ValueError(
            "PithRL doesn't support an asynchronous rollout with --colocate: the engines would generate "
            "while the trainer holds their GPUs. Give the engines GPUs of their own with "
            "--rollout-num-gpus."
        )
    if is_async_rollout(args) and args.loss_type == "policy_loss" and not args.use_rollout_logprobs:
        raise ValueError(
            "PithRL needs --use-rollout-logprobs with an asynchronous rollout (fully-async rollout "
            "function or --flush-cache-interval other than 1): its samples come from policies older "
            "than the one being trained, and without the flag the old log-probs come from the "
            "training forward itself, so the PPO ratio is identically 1 and nothing corrects for the staleness. "
            "With it the ratio is taken against the behavior log-probs SGLang recorded per token."
        )
    if args.rollout_data_transport == "straw":
        raise ValueError(
            "PithRL doesn't support --rollout-data-transport straw: its checkpoint commit expects "
            "Megatron iter_* directories under --save, and the DCP checkpoint has none."
        )
    if get_pg_loss_type(args) == "reinforce":
        raise ValueError(
            "PithRL doesn't support --pg-loss-type reinforce / --use-score-centering: the policy "
            "objective implements the clipped PPO ratio only."
        )
    if args.release_train:
        raise ValueError(
            "PithRL doesn't support --release-train: it depends on the Megatron checkpoint "
            "layout for the reload path."
        )

    # --use-rollout-routing-replay implies --use-routing-replay, so the bare flag asks for replay
    # within training alone: record the routes of one forward and replay them into the next. This
    # backend runs one forward per micro-batch per step, so there is nothing to replay into.
    if args.use_routing_replay and not args.use_rollout_routing_replay:
        raise ValueError(
            "PithRL doesn't support --use-routing-replay on its own: with one forward per micro-batch "
            "there is no second pass for the recorded routes to make consistent. Use "
            "--use-rollout-routing-replay, which replays SGLang's routes into the training forward."
        )
    if args.use_rollout_routing_replay and args.num_experts is None:
        raise ValueError(
            f"--use-rollout-routing-replay needs an MoE model, and no expert count was found in the "
            f"HuggingFace config at {args.pithtrain.training.model}."
        )

    # PithTrain builds the multi-token-prediction layer the config declares, runs it in every step
    # and trains it from its loss, so the flag follows the config.
    if args.mtp_num_layers and not args.enable_mtp_training:
        raise ValueError(
            f"PithRL needs --enable-mtp-training with this model: the config.json of training.model has "
            f"num_nextn_predict_layers {args.mtp_num_layers}, and PithTrain trains the multi-token-prediction "
            f"layer it builds from it. To leave the layer out, set num_nextn_predict_layers to 0 there."
        )
    if args.enable_mtp_training and not args.mtp_num_layers:
        raise ValueError(
            "PithRL doesn't support --enable-mtp-training with this model: the config.json of training.model "
            "has no num_nextn_predict_layers, so PithTrain builds no multi-token-prediction layer."
        )
    if args.recompute_loss_function:
        raise ValueError(
            "PithRL doesn't support --recompute-loss-function: the objective runs inside the DualPipeV schedule."
        )
    if args.save_hf is not None:
        raise ValueError(
            "PithRL doesn't support --save-hf: this backend has no HuggingFace writer. Convert the DCP "
            "checkpoint with PithTrain's dcp2hf converter instead."
        )
    if args.save_debug_train_data is not None:
        raise ValueError(
            "PithRL doesn't support --save-debug-train-data / --dump-details: "
            "train_data_utils.save_debug_train_data imports megatron to gather the dump."
        )
    if cfg.training.moe_load_balance_coef != 0:
        raise ValueError(
            f"PithRL doesn't support training.moe_load_balance_coef "
            f"{cfg.training.moe_load_balance_coef}: the load-balance loss divides by a fixed "
            f"sequence_length // cp_size, which no variable-length packed micro-batch matches."
        )

    if args.load is None:
        raise ValueError(
            "PithRL doesn't support a run without --load: PithTrain builds the model from the "
            "HuggingFace config alone, so the weights come only from the checkpoint. Training "
            "from random initialization is the pretrain_lm task of PithTrain."
        )
    if not os.path.isdir(os.path.join(args.load, "torch-dcp")):
        raise ValueError(
            f"--load {args.load} does not contain a torch-dcp/ directory. It names the "
            f"checkpoint root and the newest step under it is loaded, so the same flag resumes a "
            f"preempted run. Checkpoints come from the PithTrain converter."
        )

    for name in ("global_batch_size", "max_steps", "micro_batch_size", "save_location", "save_interval"):
        if getattr(cfg.training, name, None) is not None:
            raise ValueError(
                f"PithRL doesn't support training.{name} in a --pithtrain-config file: slime "
                f"decides it, from the rollout batch arithmetic or from --save and "
                f"--save-interval."
            )

    if not hasattr(cfg.training, "sequence_length"):
        if not args.use_dynamic_batch_size:
            raise ValueError(
                "PithRL doesn't support static micro-batching without training.sequence_length: "
                "packing --micro-batch-size samples of unbounded length gives no upper bound on "
                "the token count. Either set it, or pass --use-dynamic-batch-size to bound it by "
                "--max-tokens-per-gpu."
            )
        cfg.training.sequence_length = args.max_tokens_per_gpu * cfg.distributed.context_parallel_size

    # Fill the refused fields from the rollout arithmetic here rather than in the actor: wandb.init
    # reprs the config and raises on a half-built dataclass.
    cfg.training.micro_batch_size = 1
    cfg.training.global_batch_size = args.global_batch_size
    steps_per_rollout = max(1, args.rollout_batch_size * args.n_samples_per_prompt // args.global_batch_size)
    if args.loss_type == "policy_loss" and steps_per_rollout > 1 and not args.use_rollout_logprobs:
        raise ValueError(
            f"PithRL doesn't support {steps_per_rollout} optimizer steps per rollout under --loss-type "
            f"policy_loss: the old log-probs come from the training forward itself, which matches the "
            f"old policy only on the first step after a weight sync. Set --global-batch-size to "
            f"--rollout-batch-size x --n-samples-per-prompt, or pass --use-rollout-logprobs."
        )
    cfg.training.max_steps = steps_per_rollout * args.num_rollout
