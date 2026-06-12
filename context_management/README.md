# Context-management agent loops

Plug-in **context management** for verl agent loops: keep multi-turn / long-horizon rollouts within
the model's context window by compressing the trajectory on the fly, instead of truncating or
failing once the window is exceeded.

This recipe provides two ready-to-use agent loops and the `ContextManager` abstraction they share:

| Agent loop (`name`) | Class | Strategy |
|---|---|---|
| `naive_summarizer_agent` | `SummarizerAgentLoop` | When the model emits a `<summary>...</summary>` block, replace the history with `(initial prompt + summary)` and continue. |
| `tool_sliding_window_agent` | `ToolSlidingWindowAgentLoop` | Keep a sliding window over tool-calling turns, dropping the oldest turns when the window is exceeded. |
| `threshold_summarizer_agent` | `ThresholdSummarizerAgentLoop` | SUPO ([arXiv:2510.06727](https://arxiv.org/abs/2510.06727)): when the trajectory reaches the working context L, inject a summarize instruction, reset to `(prompt + summary)`, continue. No tools. |
| `tool_threshold_summarizer_agent` | `ToolThresholdSummarizerAgentLoop` | SUPO summarize-and-reset for tool-calling agents, with a response-based working window and per-generation caps (supports a confound-free truncation baseline via `max_summarizations: 0`). |

All subclass `AgentLoopWithContextManagement`, which drives a generic
`generate → check_and_compress → continue` loop around any `ContextManager`
(`SummarizerContextManager`, `SlidingWindowContextManager`, `ThresholdSummarizerContextManager`,
or your own).

## Background

This code was originally proposed for verl core in
[volcengine/verl#5636](https://github.com/verl-project/verl/pull/5636)
("[algo] feat: supporting agentic rl with context management", see issue
[#5375](https://github.com/verl-project/verl/issues/5375)). At the maintainers' request it now lives
here as a self-contained recipe rather than in `verl/experimental/agent_loop/`, so it can evolve
independently of the core library. The multi-trajectory / session-level GRPO training support that
complements it lands separately in core (see verl#5401, #5969).

## Layout

```
context_management/
  context_manager.py                      # ContextManager + Sliding-window / Summarizer implementations
  agent_loop_with_context_management.py   # AgentLoopWithContextManagement + the two agent loops
  context_manager_plugin.md               # design notes / how to write a custom ContextManager
  test_context_manager.py                 # CPU unit tests
  test_agent_loop_with_context_management.py
  example/                                # runnable GRPO example wiring the summarizer loop
```

## Usage

The loops register themselves under the `name`s above. Point verl at this recipe's agent-loop config
and select a loop:

```bash
actor_rollout_ref.rollout.agent.agent_loop_config_path=recipe/context_management/example/agent.yaml
actor_rollout_ref.rollout.agent.default_agent_loop=naive_summarizer_agent
```

See [`example/`](example/) for a full run script, and
[`context_manager_plugin.md`](context_manager_plugin.md) for writing your own `ContextManager`.

## Threshold summarization (SUPO) — training requirements and results

The threshold loops implement SUPO's summarize-and-reset (working context L, instruction v_sum,
overlong trajectory masking). Two things are essential to train them correctly:

1. **Use the TransferQueue trainer (`verl.trainer.main_ppo_sync`)**, not the deprecated `main_ppo`.
   Each summarize-reset segment is a separate training sample (`{uid}_{session_id}_{index}`), and
   `compute_advantage_for_multi_trajectories` applies SUPO's credit assignment: one trajectory-level
   GRPO advantage computed from the final outcome, broadcast to every segment **including the
   summary-generating turns** (SUPO Eq. 8 / Theorem 3.2). With `main_ppo`, only the final segment
   trains and the summary turns are mis-credited — in our ablation this collapsed validation pass@1
   to 0.05 vs 0.30 under the correct trainer, same config.
2. **The model must already know how to tool-call and to summarize on instruction** (e.g. via a
   small SFT phase). When teaching summarization via SFT, inject the summary back as a *user-role*
   context turn (`SUMMARY_CONTEXT_TEMPLATE`) so it stays zero-loss — an assistant-role summary in
   SFT continue-episodes trains the model to emit summaries unprompted.

**Reference experiment** (Qwen3-1.7B + code-interpreter tool on competitive-coding tasks, working
window L=1024, treatment `max_summarizations=8` vs baseline `0`, otherwise identical;
`example/run_supo_experiment.sh`): while the window binds, summarization wins — **+6.4 pass@1
points at step 40 (paired t=2.64, p<0.01, n=238)** with compression engaged on 55–66% of rollouts
and rising. With longer training the baseline learns to fit its solutions inside the window
(rollouts exceeding L fell from 75% to 29%) and the arms converge (±2 points, n.s., by step 120).
Takeaway: the threshold summarizer delivers its asymptotic advantage on tasks whose required
context *structurally* exceeds L (long-horizon environments, as in the SUPO paper); on compressible
tasks it accelerates the truncation-bound phase of training.

## Required verl version

See [`REQUIRED_VERL.txt`](REQUIRED_VERL.txt) for the upstream repo and the pinned core-library commit.

## Tests

```bash
pytest recipe/context_management/test_context_manager.py
pytest recipe/context_management/test_agent_loop_with_context_management.py
```
