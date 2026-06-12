#!/bin/bash
# SUPO threshold-summarization A/B on a multi-turn tool-calling task. ONE script, two variants:
#   treatment: working window L (response-based), summarize-and-reset ON  (max_summarizations>0)
#   baseline : identical window, summarization OFF -> hard-truncates when the window fills
# Same model, data, window, and hyperparameters; the ONLY controlled variable is summarization.
#
# REQUIRES the TransferQueue trainer (main_ppo_sync): it stores each summarize-reset segment as a
# separate sample ({uid}_{session_id}_{index}) and computes the SHARED session-level GRPO advantage
# (compute_advantage_for_multi_trajectories) -- SUPO's credit assignment (one trajectory-level
# advantage broadcast to all segments, incl. the summary turns). The deprecated main_ppo trains
# only the final segment, which mis-credits summaries and degrades the policy.
#
# Usage:  bash run_supo_experiment.sh <treatment|baseline> [extra hydra overrides...]
set -xeuo pipefail
VARIANT=${1:?usage: run_supo_experiment.sh <treatment|baseline>}

MODEL_PATH=${MODEL_PATH:?set MODEL_PATH to a model that can tool-call and summarize on instruction}
TRAIN_FILES=${TRAIN_FILES:?set TRAIN_FILES (parquet with multi-turn tool prompts)}
VAL_FILES=${VAL_FILES:?set VAL_FILES}
TOOL_CONFIG=${TOOL_CONFIG:?set TOOL_CONFIG (tool config yaml, e.g. a code-interpreter sandbox)}
AGENT_LOOP_CONFIG=${AGENT_LOOP_CONFIG:-recipe/context_management/example/agent_supo_$VARIANT.yaml}

# Working window L lives in the agent yaml (summarize_threshold_tokens). The treatment's effective
# response budget spans multiple windows; the baseline is capped at one. Keep max_model_len (the
# physical window) IDENTICAL for both variants so the comparison is fair.
if [ "$VARIANT" = "treatment" ]; then
  RES_LENGTH=${TREATMENT_RES_LENGTH:-16384}    # effective budget across summarize-reset segments
elif [ "$VARIANT" = "baseline" ]; then
  RES_LENGTH=${BASELINE_RES_LENGTH:-2048}      # tensor headroom only; the window in the yaml binds
else
  echo "VARIANT must be 'treatment' or 'baseline'"; exit 1
fi
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
MAX_TOKEN_LEN=$(( (16384 + MAX_PROMPT_LENGTH + 255) / 256 * 256 ))

python3 -m verl.trainer.main_ppo_sync \
    +ray_kwargs.ray_init.runtime_env.env_vars.TRANSFER_QUEUE_ENABLE=1 \
    algorithm.adv_estimator=grpo \
    data.train_files="$TRAIN_FILES" \
    data.val_files="$VAL_FILES" \
    data.train_batch_size=64 \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$RES_LENGTH \
    data.filter_overlong_prompts=True \
    data.return_raw_chat=True \
    data.tool_config_path="$TOOL_CONFIG" \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_TOKEN_LEN \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.max_model_len=$MAX_TOKEN_LEN \
    actor_rollout_ref.rollout.max_num_batched_tokens=$MAX_TOKEN_LEN \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="$AGENT_LOOP_CONFIG" \
    actor_rollout_ref.rollout.agent.default_agent_loop=tool_threshold_summarizer_agent \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    actor_rollout_ref.rollout.multi_turn.max_user_turns=32 \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=32 \
    actor_rollout_ref.rollout.multi_turn.tool_config_path="$TOOL_CONFIG" \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    trainer.logger='["console"]' \
    trainer.project_name=supo_experiment \
    trainer.experiment_name=supo_$VARIANT \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.test_freq=10 \
    trainer.total_epochs=1 \
    trainer.device=cuda "${@:2}"
