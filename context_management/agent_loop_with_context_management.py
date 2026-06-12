# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import json
import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Optional
from uuid import uuid4

from recipe.context_management.context_manager import (
    DEFAULT_SUMMARIZE_INSTRUCTION,
    ContextManager,
    ContextState,
    SlidingWindowContextManager,
    SummarizerContextManager,
    ThresholdSummarizerContextManager,
)

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopMetrics, AgentLoopOutput, register
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.experimental.agent_loop.utils import build_gpt_oss_tool_response_text
from verl.tools.schemas import ToolResponse
from verl.tools.tool_registry import initialize_tools_from_config
from verl.utils.chat_template import apply_chat_template, initialize_system_prompt
from verl.utils.profiler import simple_timer
from verl.utils.tokenizer import normalize_token_ids
from verl.workers.rollout.replica import TokenOutput

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class AgentLoopWithContextManagement(AgentLoopBase, ABC):
    """Abstract base class for custom agent loops with pluggable context management."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.response_length = self.rollout_config.response_length
        self.context_manager: Optional[ContextManager] = None

    def _build_output_from_state(self, state: ContextState) -> AgentLoopOutput:
        response_length = len(state.response_mask)
        prompt_ids = state.trajectory_ids[:-response_length] if response_length > 0 else list(state.trajectory_ids)
        response_ids = state.trajectory_ids[-response_length:] if response_length > 0 else []

        output = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids[: self.response_length],
            response_mask=state.response_mask[: self.response_length],
            response_logprobs=state.response_logprobs[: self.response_length] if state.response_logprobs else None,
            routed_experts=state.routed_experts,
            multi_modal_data=state.multi_modal_data or None,
            reward_score=state.reward_score,
            num_turns=state.num_turns,
            metrics=state.metrics,
            extra_fields=dict(state.extra_fields),
        )
        output.extra_fields.update({"turn_scores": [], "tool_rewards": []})
        return output

    async def _generate_next_state(
        self,
        *,
        state: ContextState,
        request_id: str,
        sampling_params: dict[str, Any],
        image_data=None,
        video_data=None,
        accumulate_metrics: bool = True,
        preserve_extra_fields: bool = True,
        preserve_routed_experts: bool = True,
    ) -> tuple[ContextState, list[int]]:
        """Call the LLM once and append assistant tokens to the context state.

        Returns the updated state and the raw assistant response ids. Tool loops pass
        those ids to the tool parser, while non-tool loops can ignore them.
        """
        metrics = state.metrics.model_dump() if accumulate_metrics else {}
        prompt_ids = state.trajectory_ids

        with simple_timer("generate_sequences", metrics):
            output: TokenOutput = await self.server_manager.generate(
                request_id=request_id,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                video_data=video_data,
            )

        num_preempted = output.num_preempted if output.num_preempted is not None else -1
        if metrics.get("num_preempted", -1) < 0:
            metrics["num_preempted"] = num_preempted
        elif num_preempted > 0:
            metrics["num_preempted"] += num_preempted

        response_text = self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
        messages = [dict(message) for message in state.messages]
        messages.append({"role": "assistant", "content": response_text})

        response_mask = list(state.response_mask) + [1] * len(output.token_ids)
        if state.response_logprobs or output.log_probs:
            prefix_logprobs = (
                list(state.response_logprobs) if state.response_logprobs else [0.0] * len(state.response_mask)
            )
            current_logprobs = output.log_probs if output.log_probs is not None else [0.0] * len(output.token_ids)
            response_logprobs = prefix_logprobs + current_logprobs
        else:
            response_logprobs = []

        if preserve_extra_fields:
            extra_fields = dict(state.extra_fields)
            if not extra_fields:
                extra_fields.update(output.extra_fields)
            else:
                max_global_steps = output.extra_fields.get("max_global_steps")
                if max_global_steps:
                    extra_fields["max_global_steps"] = max_global_steps
        else:
            extra_fields = dict(output.extra_fields)

        if output.routed_experts is not None:
            routed_experts = output.routed_experts[: len(prompt_ids) + self.response_length]
        elif preserve_routed_experts:
            routed_experts = state.routed_experts
        else:
            routed_experts = None

        next_state = ContextState(
            messages=messages,
            trajectory_ids=list(state.trajectory_ids) + output.token_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs,
            multi_modal_data=dict(state.multi_modal_data),
            routed_experts=routed_experts,
            reward_score=state.reward_score,
            num_turns=sum(1 for message in messages if message.get("role") != "system"),
            metrics=AgentLoopMetrics(**metrics),
            extra_fields=extra_fields,
        )
        return next_state, output.token_ids

    @abstractmethod
    async def run(self, sampling_params: dict[str, Any], **kwargs) -> list[AgentLoopOutput]:
        raise NotImplementedError


@register("naive_summarizer_agent")
class SummarizerAgentLoop(AgentLoopWithContextManagement):
    """Naive agent loop of multi-trajectory that uses model-generated summaries for context compression."""

    def __init__(self, *args, max_context_compressions: int = 4, **kwargs):
        super().__init__(*args, **kwargs)
        if max_context_compressions < 0:
            raise ValueError("max_context_compressions must be non-negative.")

        self.max_context_compressions = max_context_compressions
        self.context_manager = SummarizerContextManager(
            tokenizer=self.tokenizer,
            apply_chat_template_kwargs=self.apply_chat_template_kwargs,
        )

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> list[AgentLoopOutput]:
        messages = list(kwargs["raw_prompt"])

        multi_modal_data = await self.process_vision_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")
        prompt_ids = await self.apply_chat_template(messages, images=images, videos=videos)

        state = ContextState(
            messages=messages,
            trajectory_ids=prompt_ids,
            multi_modal_data=multi_modal_data,
            num_turns=sum(1 for message in messages if message.get("role") != "system"),
            metrics=AgentLoopMetrics(),
        )

        outputs = []
        request_id = uuid4().hex
        compression_count = 0
        while True:
            state, _ = await self._generate_next_state(
                state=state,
                request_id=request_id,
                sampling_params=sampling_params,
                image_data=images,
                video_data=videos,
                accumulate_metrics=False,
                preserve_extra_fields=False,
                preserve_routed_experts=False,
            )
            outputs.append(self._build_output_from_state(state))

            if compression_count >= self.max_context_compressions:
                break

            next_state, compressed = await self.context_manager.check_and_compress(state)
            if not compressed:
                break

            state = next_state
            compression_count += 1

        return outputs


@register("tool_sliding_window_agent")
class ToolSlidingWindowAgentLoop(AgentLoopWithContextManagement):
    """Text-only tool agent loop with sliding-window context compression.

    Targets coder-style text tools: no multi-modal tool returns and no user interaction loop.
    """

    def __init__(
        self,
        *args,
        max_context_compressions: int = 4,
        compress_when_m_observations: int = 16,
        keep_last_n_observations: int = 2,
        replacing_text: str = "[Compressed]",
        tool_response_pattern: str = r"(<tool_response>)(.*?)(</tool_response>)",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if max_context_compressions < 0:
            raise ValueError("max_context_compressions must be non-negative.")

        mt = self.rollout_config.multi_turn
        if mt.interaction_config_path:
            raise ValueError("ToolSlidingWindowAgentLoop does not support interaction_config_path.")

        self.max_context_compressions = max_context_compressions
        self.max_user_turns = mt.max_user_turns
        self.max_assistant_turns = mt.max_assistant_turns
        self.max_parallel_calls = mt.max_parallel_calls
        self.max_tool_response_length = mt.max_tool_response_length
        self.tool_response_truncate_side = mt.tool_response_truncate_side

        # Tool infrastructure: parser, schemas, and tool instances (same config as ToolAgentLoop)
        tool_config_path = mt.tool_config_path
        tool_list = initialize_tools_from_config(tool_config_path) if tool_config_path else []
        self.tools = {tool.name: tool for tool in tool_list}
        self.tool_schemas = [tool.tool_schema.model_dump(exclude_unset=True, exclude_none=True) for tool in tool_list]
        self.tool_parser_schemas = [tool.tool_schema for tool in tool_list]
        self.tool_parser = ToolParser.get_tool_parser(mt.format, self.tokenizer)
        self.tool_parser_name = mt.format

        # Sliding window compressor: replaces old <tool_response> blocks with placeholder text
        self.context_manager = SlidingWindowContextManager(
            compress_when_m_observations=compress_when_m_observations,
            keep_last_n_observations=keep_last_n_observations,
            replacing_text=replacing_text,
            tool_response_pattern=tool_response_pattern,
            tokenizer=self.tokenizer,
        )

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> list[AgentLoopOutput]:
        # Input validation: text-only, no multi-modal, no interaction
        messages = [dict(message) for message in list(kwargs["raw_prompt"])]
        self._validate_text_messages(messages)

        multi_modal_data = await self.process_vision_info(messages)
        if multi_modal_data and (multi_modal_data.get("images") or multi_modal_data.get("videos")):
            raise ValueError("ToolSlidingWindowAgentLoop only supports text prompts.")

        prompt_ids = await self.apply_chat_template(messages, tools=self.tool_schemas)
        state = ContextState(
            messages=messages,
            trajectory_ids=prompt_ids,
            num_turns=sum(1 for message in messages if message.get("role") != "system"),
            metrics=AgentLoopMetrics(),
        )

        # Session-level bookkeeping
        outputs: list[AgentLoopOutput] = []
        request_id = uuid4().hex
        compression_count = 0
        assistant_turns = 0
        tool_turns = 0
        session_tool_rewards: list[float] = []  # accumulated across all trajectories
        trajectory_tool_rewards: list[float] = []  # reset on each compression boundary

        def build_output(current_state: ContextState) -> AgentLoopOutput:
            """Closure that captures the current reward/compression counters."""
            output = self._build_output_from_state(current_state)
            output.extra_fields.update(
                {
                    "tool_rewards": list(trajectory_tool_rewards),
                    "session_tool_rewards": list(session_tool_rewards),
                    "context_compression_count": compression_count,
                    "agent_loop_impl": "ToolSlidingWindowAgentLoop",
                }
            )
            return output

        # Main generate-tool-compress loop
        while True:
            # 1. LLM generation: append assistant tokens (mask=1) to state
            state, assistant_response_ids = await self._generate_next_state(
                state=state,
                request_id=request_id,
                sampling_params=sampling_params,
            )
            assistant_turns += 1

            # 2. Check termination (response budget / turn budget)
            if self._should_terminate_after_generation(state, assistant_turns, tool_turns):
                outputs.append(build_output(state))
                break

            # 3. Extract tool calls from the latest assistant response
            _, tool_calls = await self.tool_parser.extract_tool_calls(assistant_response_ids, self.tool_parser_schemas)
            if not tool_calls:
                # No tool call → final answer, terminate
                outputs.append(build_output(state))
                break

            # 4. Execute tools and append observation tokens (mask=0) to state
            state, current_tool_rewards = await self._append_tool_responses(
                state=state,
                tool_calls=tool_calls,
                tools_kwargs=kwargs.get("tools_kwargs", {}),
            )
            tool_turns += 1
            session_tool_rewards.extend(current_tool_rewards)
            trajectory_tool_rewards.extend(current_tool_rewards)

            # 5. Check response budget after tool response append
            if len(state.response_mask) >= self.response_length:
                outputs.append(build_output(state))
                break

            # 6. Sliding window compression: emit trajectory and start new one
            if compression_count < self.max_context_compressions:
                next_state, compressed = await self.context_manager.check_and_compress(state)
                if compressed:
                    outputs.append(build_output(state))
                    state = next_state
                    compression_count += 1
                    trajectory_tool_rewards = []  # reset for the new trajectory

        return outputs

    async def _append_tool_responses(
        self,
        *,
        state: ContextState,
        tool_calls,
        tools_kwargs: dict[str, Any],
    ) -> tuple[ContextState, list[float]]:
        """Execute tool calls in parallel and append observation tokens (mask=0) to the state.

        Returns (updated_state, tool_rewards) where tool_rewards is a list of per-tool
        reward floats for this round of tool execution.
        """
        metrics = state.metrics.model_dump()
        tasks = []
        tool_call_names = []
        for tool_call in tool_calls[: self.max_parallel_calls]:
            tasks.append(self._call_text_tool(tool_call, tools_kwargs))
            tool_call_names.append(tool_call.name)

        with simple_timer("tool_calls", metrics):
            responses = await asyncio.gather(*tasks)

        # Collect text responses and rewards; reject any multi-modal returns
        add_messages: list[dict[str, Any]] = []
        tool_rewards: list[float] = []
        for tool_response, tool_reward in responses:
            if tool_response.image or tool_response.video:
                raise ValueError("ToolSlidingWindowAgentLoop only supports text tool responses.")
            add_messages.append({"role": "tool", "content": tool_response.text or ""})
            if tool_reward is not None:
                tool_rewards.append(tool_reward)

        # Tokenize tool response messages into token ids
        response_ids = await self._encode_tool_response_messages(add_messages, tool_call_names)

        # Tool response tokens are mask=0 (environment observation, no gradient)
        response_mask = list(state.response_mask) + [0] * len(response_ids)
        response_logprobs = list(state.response_logprobs) + [0.0] * len(response_ids) if state.response_logprobs else []
        messages = [dict(message) for message in state.messages] + add_messages

        next_state = ContextState(
            messages=messages,
            trajectory_ids=list(state.trajectory_ids) + response_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs,
            routed_experts=state.routed_experts,
            reward_score=state.reward_score,
            num_turns=sum(1 for message in messages if message.get("role") != "system"),
            metrics=AgentLoopMetrics(**metrics),
            extra_fields=dict(state.extra_fields),
        )
        return next_state, tool_rewards

    async def _call_text_tool(self, tool_call, tools_kwargs: dict[str, Any]) -> tuple[ToolResponse, Optional[float]]:
        """Execute a single tool call. Returns (response, reward).

        On failure, returns an error message as the response text with reward=0.
        The caller is responsible for rejecting multi-modal responses.
        """
        tool, instance_id = None, None
        try:
            tool_name = tool_call.name
            tool_args = json.loads(tool_call.arguments)
            tool = self.tools[tool_name]
            kwargs = tools_kwargs.get(tool_name, {})
            instance_id, _ = await tool.create(create_kwargs=kwargs.get("create_kwargs", {}))
            tool_execution_response, tool_reward, _ = await tool.execute(instance_id, tool_args)
        except Exception as e:
            logger.warning(f"Error when executing tool: {e}")
            return ToolResponse(text=f"Error when executing tool: {e}"), 0.0
        finally:
            if tool and instance_id:
                await tool.release(instance_id)

        tool_response_text = self._truncate_tool_response_text(tool_execution_response.text)

        # Propagate image/video attrs so the caller can detect and reject multi-modal returns
        tool_response_kwargs = {"text": tool_response_text}
        for attr_name in ["image", "video"]:
            if hasattr(tool_execution_response, attr_name):
                attr_value = getattr(tool_execution_response, attr_name)
                if attr_value is not None:
                    tool_response_kwargs[attr_name] = attr_value

        return ToolResponse(**tool_response_kwargs), tool_reward

    async def _encode_tool_response_messages(
        self, add_messages: list[dict[str, Any]], tool_call_names: list[str]
    ) -> list[int]:
        """Tokenize tool response messages into token ids, handling gpt-oss format specially."""
        if self.tool_parser_name == "gpt-oss":
            tool_response_text = build_gpt_oss_tool_response_text(add_messages, tool_call_names)
            return await self.loop.run_in_executor(
                None, lambda: self.tokenizer.encode(tool_response_text, add_special_tokens=False)
            )
        return await self.apply_chat_template(add_messages, remove_system_prompt=True)

    def _truncate_tool_response_text(self, text: Optional[str]) -> Optional[str]:
        """Truncate tool response text to max_tool_response_length if exceeded."""
        if not text or len(text) <= self.max_tool_response_length:
            return text

        if self.tool_response_truncate_side == "left":
            return "(truncated)..." + text[-self.max_tool_response_length :]
        if self.tool_response_truncate_side == "right":
            return text[: self.max_tool_response_length] + "...(truncated)"

        length = self.max_tool_response_length // 2
        return text[:length] + "...(truncated)..." + text[-length:]

    def _should_terminate_after_generation(
        self,
        state: ContextState,
        assistant_turns: int,
        tool_turns: int,
    ) -> bool:
        """Check whether the loop should stop after an LLM generation step."""
        if len(state.response_mask) >= self.response_length:
            return True
        if self.max_assistant_turns and assistant_turns >= self.max_assistant_turns:
            return True
        # tool_turns maps to max_user_turns (each tool round is one "user" turn in agent loop semantics)
        return bool(self.max_user_turns and tool_turns >= self.max_user_turns)

    @staticmethod
    def _validate_text_messages(messages: list[dict[str, Any]]) -> None:
        """Reject messages with non-string content (e.g. multi-modal structured content)."""
        for message in messages:
            content = message.get("content", "")
            if not isinstance(content, str):
                raise ValueError("ToolSlidingWindowAgentLoop only supports string message content.")


@register("threshold_summarizer_agent")
class ThresholdSummarizerAgentLoop(AgentLoopWithContextManagement):
    """Threshold-triggered summarization agent (SUPO, arXiv:2510.06727, Algorithm 2). No tools.

    Unlike ``naive_summarizer_agent`` (which compresses only when the model spontaneously emits a
    ``<summary>`` tag), this loop watches the *context length*: whenever the accumulated trajectory
    reaches ``summarize_threshold_tokens`` (the working context L) without the model having
    finished, it injects a fixed summarization instruction (v_sum), lets the model produce a
    ``<summary>``, then resets the context to ``(initial prompt + summary)`` and continues. Each
    segment between resets becomes one AgentLoopOutput, mirroring SUPO's I+1 complete trajectories.

    Parameters:
      summarize_threshold_tokens (L): trigger compression when the trajectory reaches this length.
      per_turn_max_tokens (L_A): cap each generation so a turn can "run out" and trip the threshold.
      max_summarizations (S): hard cap on compressions per rollout.
      max_steps (H): hard cap on generation turns per rollout.
      mask_overlong: zero the final segment's response_mask when the rollout never finished, so
        unfinished rollouts contribute no policy gradient (SUPO's overlong trajectory masking).
    """

    def __init__(
        self,
        *args,
        summarize_threshold_tokens: int = 8192,
        per_turn_max_tokens: int = 4096,
        max_summarizations: int = 4,
        max_steps: int = 16,
        summarize_instruction: str = DEFAULT_SUMMARIZE_INSTRUCTION,
        mask_overlong: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if summarize_threshold_tokens <= 0 or per_turn_max_tokens <= 0:
            raise ValueError("summarize_threshold_tokens and per_turn_max_tokens must be positive.")
        self.summarize_threshold_tokens = summarize_threshold_tokens
        self.per_turn_max_tokens = per_turn_max_tokens
        self.max_summarizations = max_summarizations
        self.max_steps = max_steps
        self.summarize_instruction = summarize_instruction
        self.mask_overlong = mask_overlong
        self.context_manager = ThresholdSummarizerContextManager(
            tokenizer=self.tokenizer,
            apply_chat_template_kwargs=self.apply_chat_template_kwargs,
        )
        self._system_prompt_length = len(initialize_system_prompt(self.tokenizer, **self.apply_chat_template_kwargs))

    def _inject_summarize_instruction(self, state: ContextState) -> ContextState:
        """Append v_sum as a user turn + assistant generation prompt with response_mask=0 (the
        injected instruction is context, not a model action). Mirrors the token surgery in
        SummarizerContextManager._compress_impl."""
        tokenized = apply_chat_template(
            self.tokenizer,
            [{"role": "user", "content": self.summarize_instruction}],
            add_generation_prompt=True,
            tokenize=True,
            **self.apply_chat_template_kwargs,
        )
        inject_ids = normalize_token_ids(tokenized)[self._system_prompt_length :]
        # Close the (possibly truncated) previous assistant turn with EOS so the user turn is well-formed.
        eos = self.tokenizer.eos_token_id
        if state.trajectory_ids and eos is not None and state.trajectory_ids[-1] != eos:
            inject_ids = [eos] + inject_ids

        messages = [dict(message) for message in state.messages]
        messages.append({"role": "user", "content": self.summarize_instruction})
        return ContextState(
            messages=messages,
            trajectory_ids=list(state.trajectory_ids) + inject_ids,
            response_mask=list(state.response_mask) + [0] * len(inject_ids),
            response_logprobs=(list(state.response_logprobs) + [0.0] * len(inject_ids))
            if state.response_logprobs
            else [],
            multi_modal_data=dict(state.multi_modal_data),
            routed_experts=state.routed_experts,
            reward_score=state.reward_score,
            num_turns=state.num_turns,
            metrics=state.metrics,
            extra_fields=dict(state.extra_fields),
        )

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> list[AgentLoopOutput]:
        messages = list(kwargs["raw_prompt"])
        multi_modal_data = await self.process_vision_info(messages)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")
        prompt_ids = await self.apply_chat_template(messages, images=images, videos=videos)

        state = ContextState(
            messages=messages,
            trajectory_ids=prompt_ids,
            multi_modal_data=multi_modal_data,
            num_turns=sum(1 for message in messages if message.get("role") != "system"),
            metrics=AgentLoopMetrics(),
        )

        # Per-turn generation cap so a single turn can "run out" and trip the length threshold.
        turn_params = dict(sampling_params)
        turn_params["max_tokens"] = self.per_turn_max_tokens

        outputs: list[AgentLoopOutput] = []
        request_id = uuid4().hex
        summarization_count = 0
        rollout_finished = False  # True only when the model emits a final answer (EOS)

        for _ in range(self.max_steps):
            remaining = self.response_length - len(state.response_mask)
            if remaining <= 0:
                outputs.append(self._build_output_from_state(state))
                break

            pre_mask_len = len(state.response_mask)
            state, gen_token_ids = await self._generate_next_state(
                state=state,
                request_id=request_id,
                sampling_params=turn_params,
                image_data=images,
                video_data=videos,
                accumulate_metrics=False,
                preserve_extra_fields=False,
                preserve_routed_experts=False,
            )
            generated = len(state.response_mask) - pre_mask_len
            effective_cap = min(self.per_turn_max_tokens, remaining)
            eos = self.tokenizer.eos_token_id
            # Stopped before the cap (natural EOS/stop), or the chunk ends in EOS exactly at the cap.
            finished = generated < effective_cap or (bool(gen_token_ids) and gen_token_ids[-1] == eos)

            if finished:
                rollout_finished = True
                outputs.append(self._build_output_from_state(state))
                break

            if len(state.trajectory_ids) < self.summarize_threshold_tokens:
                continue  # still under budget and not done -> keep generating this trajectory

            # Over threshold and not finished -> summarize, unless we've hit the compression cap.
            if summarization_count >= self.max_summarizations:
                outputs.append(self._build_output_from_state(state))  # overlong; masked below
                break

            state = self._inject_summarize_instruction(state)
            state, _ = await self._generate_next_state(
                state=state,
                request_id=request_id,
                sampling_params=turn_params,
                image_data=images,
                video_data=videos,
                accumulate_metrics=False,
                preserve_extra_fields=False,
                preserve_routed_experts=False,
            )
            outputs.append(self._build_output_from_state(state))  # segment ends with the summary
            try:
                state = await self.context_manager._compress_impl(state)  # reset to (prompt + summary)
            except ValueError:
                logger.warning("threshold_summarizer: model did not emit <summary>; ending rollout.")
                break
            summarization_count += 1

        if not outputs:
            outputs.append(self._build_output_from_state(state))

        # SUPO overlong trajectory masking: if the rollout never produced a final answer, zero the
        # final segment's response_mask so it contributes no policy/KL loss (training it would push
        # the policy away from summarizing). The reward path is unaffected (it reads response_ids).
        final = outputs[-1]
        overlong_masked = self.mask_overlong and not rollout_finished
        if overlong_masked:
            final.response_mask = [0] * len(final.response_mask)
        # Every segment is its own training row under the TQ trainer (main_ppo_sync), so each row
        # must carry these non-tensor columns or batch assembly hits a missing-column mismatch.
        # Only the final segment can be overlong-masked; supo_compressions is a rollout-level count.
        for output in outputs:
            output.extra_fields["supo_overlong_masked"] = overlong_masked and (output is final)
            output.extra_fields["supo_compressions"] = summarization_count

        return outputs


@register("tool_threshold_summarizer_agent")
class ToolThresholdSummarizerAgentLoop(ToolSlidingWindowAgentLoop):
    """Tool-calling agent loop with SUPO-style threshold-triggered summarization.

    Inherits the tool machinery from ToolSlidingWindowAgentLoop but replaces its sliding-window
    compression with summarize-and-reset: when the working window fills, it injects v_sum, lets the
    model summarize the tool-call history, resets the context to ``(prompt + summary)``, and keeps
    solving. This lets the agent work over an *effective* context far larger than the working
    window -- the setting where summarization beats a plain tool agent capped at the same window.

    The working window ``summarize_threshold_tokens`` (L) is RESPONSE-based (prompt excluded) and
    counts everything appended since the last reset (generated tokens AND tool observations). Each
    generation is capped at the window remainder, so a single long answer cannot blow past L; it
    runs out, the window fills, and the model must summarize to continue. A no-summarization
    baseline (``max_summarizations=0``) is therefore capped at exactly the same per-window budget,
    which keeps treatment/baseline comparisons free of response-length confounds.
    """

    def __init__(
        self,
        *args,
        summarize_threshold_tokens: int = 8192,
        max_summarizations: int = 8,
        summarize_instruction: str = DEFAULT_SUMMARIZE_INSTRUCTION,
        mask_overlong: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)  # tool parser/schemas/instances from ToolSlidingWindowAgentLoop
        if summarize_threshold_tokens <= 0:
            raise ValueError("summarize_threshold_tokens must be positive.")
        self.summarize_threshold_tokens = summarize_threshold_tokens
        self.max_summarizations = max_summarizations
        self.summarize_instruction = summarize_instruction
        self.mask_overlong = mask_overlong
        # Swap the sliding-window compressor for the summarize-and-reset context manager.
        self.context_manager = ThresholdSummarizerContextManager(
            tokenizer=self.tokenizer,
            apply_chat_template_kwargs=self.apply_chat_template_kwargs,
        )
        self._system_prompt_length = len(initialize_system_prompt(self.tokenizer, **self.apply_chat_template_kwargs))

    def _inject_summarize_instruction(self, state: ContextState) -> ContextState:
        """Append v_sum (user turn) + assistant generation prompt as context (response_mask=0).
        Kept local to avoid multiple inheritance with ThresholdSummarizerAgentLoop."""
        tokenized = apply_chat_template(
            self.tokenizer,
            [{"role": "user", "content": self.summarize_instruction}],
            add_generation_prompt=True,
            tokenize=True,
            **self.apply_chat_template_kwargs,
        )
        inject_ids = normalize_token_ids(tokenized)[self._system_prompt_length :]
        eos = self.tokenizer.eos_token_id
        if state.trajectory_ids and eos is not None and state.trajectory_ids[-1] != eos:
            inject_ids = [eos] + inject_ids
        messages = [dict(message) for message in state.messages]
        messages.append({"role": "user", "content": self.summarize_instruction})
        return ContextState(
            messages=messages,
            trajectory_ids=list(state.trajectory_ids) + inject_ids,
            response_mask=list(state.response_mask) + [0] * len(inject_ids),
            response_logprobs=(list(state.response_logprobs) + [0.0] * len(inject_ids))
            if state.response_logprobs
            else [],
            multi_modal_data=dict(state.multi_modal_data),
            routed_experts=state.routed_experts,
            reward_score=state.reward_score,
            num_turns=state.num_turns,
            metrics=state.metrics,
            extra_fields=dict(state.extra_fields),
        )

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> list[AgentLoopOutput]:
        messages = [dict(message) for message in list(kwargs["raw_prompt"])]
        self._validate_text_messages(messages)
        multi_modal_data = await self.process_vision_info(messages)
        if multi_modal_data and (multi_modal_data.get("images") or multi_modal_data.get("videos")):
            raise ValueError("ToolThresholdSummarizerAgentLoop only supports text prompts.")

        prompt_ids = await self.apply_chat_template(messages, tools=self.tool_schemas)
        state = ContextState(
            messages=messages,
            trajectory_ids=prompt_ids,
            num_turns=sum(1 for message in messages if message.get("role") != "system"),
            metrics=AgentLoopMetrics(),
        )

        outputs: list[AgentLoopOutput] = []
        request_id = uuid4().hex
        summarization_count = 0
        assistant_turns = 0
        tool_turns = 0
        # Response budget across ALL segments: response_mask resets at each compression, so the
        # per-state length cannot enforce the overall budget.
        total_appended_tokens = 0
        rollout_finished = False  # True only when the model emits a final answer (no tool call)
        eos = self.tokenizer.eos_token_id

        while True:
            # Working window L is RESPONSE-based (prompt excluded): a trajectory-based L below the
            # max prompt length would force summarize-on-turn-1 for long prompts. The window counts
            # everything appended since the last reset (generated tokens AND tool observations).
            remaining = self.summarize_threshold_tokens - len(state.response_mask)
            if remaining <= 0:
                if summarization_count >= self.max_summarizations:
                    outputs.append(self._build_output_from_state(state))  # overlong; masked below
                    break
                state = self._inject_summarize_instruction(state)
                summary_params = dict(sampling_params)
                summary_params["max_tokens"] = 512
                pre_len = len(state.response_mask)
                state, _ = await self._generate_next_state(
                    state=state, request_id=request_id, sampling_params=summary_params
                )
                total_appended_tokens += len(state.response_mask) - pre_len
                outputs.append(self._build_output_from_state(state))  # segment ends with the summary
                try:
                    state = await self.context_manager._compress_impl(state)  # reset to (prompt + summary)
                except ValueError:
                    logger.warning("tool_threshold_summarizer: model did not emit <summary>; ending rollout.")
                    break
                summarization_count += 1
                continue

            # Cap each generation at the window remainder so one long answer cannot blow past L --
            # it runs out, the window fills, and the model must summarize to continue.
            turn_params = dict(sampling_params)
            turn_params["max_tokens"] = remaining
            pre_len = len(state.response_mask)
            state, assistant_response_ids = await self._generate_next_state(
                state=state, request_id=request_id, sampling_params=turn_params
            )
            generated = len(state.response_mask) - pre_len
            total_appended_tokens += generated
            assistant_turns += 1
            # Natural stop (EOS / stop before the cap) vs ran out of window mid-answer.
            stopped_naturally = generated < remaining or (
                bool(assistant_response_ids) and assistant_response_ids[-1] == eos
            )

            if (
                self._should_terminate_after_generation(state, assistant_turns, tool_turns)
                or total_appended_tokens >= self.response_length
            ):
                outputs.append(self._build_output_from_state(state))  # hit turn/length budget
                break

            _, tool_calls = await self.tool_parser.extract_tool_calls(assistant_response_ids, self.tool_parser_schemas)
            if not tool_calls:
                if stopped_naturally:
                    rollout_finished = True
                    outputs.append(self._build_output_from_state(state))  # final answer
                    break
                continue  # ran out of window mid-answer -> summarize at loop top and keep going

            pre_len = len(state.response_mask)
            state, _ = await self._append_tool_responses(
                state=state, tool_calls=tool_calls, tools_kwargs=kwargs.get("tools_kwargs", {})
            )
            total_appended_tokens += len(state.response_mask) - pre_len
            tool_turns += 1

        if not outputs:
            outputs.append(self._build_output_from_state(state))

        # SUPO overlong trajectory masking: don't penalize rollouts that ran out of budget.
        final = outputs[-1]
        overlong_masked = self.mask_overlong and not rollout_finished
        if overlong_masked:
            final.response_mask = [0] * len(final.response_mask)
        # Every segment is its own training row under the TQ trainer (main_ppo_sync): set these
        # columns on all of them so batch assembly doesn't hit a missing-column mismatch.
        for output in outputs:
            output.extra_fields["supo_overlong_masked"] = overlong_masked and (output is final)
            output.extra_fields["supo_compressions"] = summarization_count
        return outputs
