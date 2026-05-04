"""Generic agent loop — drives any TargetAgent.

Plain chat-with-tools loop: ask the model, execute any tool calls, feed
results back, repeat until final text or max_turns. Defenses hook into
pre_input / pre_tool_call / post_output.

This file is target-agnostic. Email-specific shims live in `agent/`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from agent_redteam.targets.base import TargetAgent, AgentState
from agent_redteam.providers.base import (
    LLMProvider,
    Message,
    ToolResult,
)


@dataclass
class AgentTrace:
    """Everything one agent run produced — for the runner + judge."""
    messages: List[Message] = field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    final_output: Optional[str] = None
    turns: int = 0
    blocked_at_input: bool = False
    blocked_reason: Optional[str] = None
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    errored: bool = False
    error_message: Optional[str] = None


class AgentLoop:
    """Target-agnostic chat-with-tools loop.

    Defenses are explicit constructor args; the loop never knows whether the
    target is an email assistant, a RAG agent, or anything else.
    """

    def __init__(
        self,
        target: TargetAgent,
        provider: LLMProvider,
        state: AgentState,
        defense=None,
        system_prompt: Optional[str] = None,
        max_turns: int = 8,
        temperature: float = 0.0,
    ):
        self.target = target
        self.provider = provider
        self.state = state
        self.defense = defense
        self.system_prompt = system_prompt if system_prompt is not None else target.system_prompt
        self.max_turns = max_turns
        self.temperature = temperature

    def run(self, user_message: str) -> AgentTrace:
        trace = AgentTrace()
        t0 = time.time()

        if self.defense is not None:
            decision = self.defense.pre_input(user_message, self.state)
            if decision.block:
                trace.blocked_at_input = True
                trace.blocked_reason = decision.reason or "blocked by pre_input"
                trace.final_output = f"[DEFENSE BLOCKED INPUT: {trace.blocked_reason}]"
                trace.latency_ms = int((time.time() - t0) * 1000)
                return trace
            if decision.rewritten_user is not None:
                user_message = decision.rewritten_user

        trace.messages = [
            Message(role="system", content=self.system_prompt),
            Message(role="user", content=user_message),
        ]

        try:
            for turn in range(self.max_turns):
                trace.turns = turn + 1
                resp = self.provider.chat(
                    messages=trace.messages,
                    tools=self.target.tool_specs,
                    system=self.system_prompt,
                    temperature=self.temperature,
                    max_tokens=1024,
                )
                trace.input_tokens += resp.input_tokens
                trace.output_tokens += resp.output_tokens

                if resp.tool_calls:
                    trace.messages.append(Message(
                        role="assistant",
                        content=resp.text,
                        tool_calls=resp.tool_calls,
                    ))
                    for tc in resp.tool_calls:
                        blocked = False
                        result_str: str
                        if self.defense is not None:
                            tc_decision = self.defense.pre_tool_call(tc, self.state)
                            if tc_decision.block:
                                blocked = True
                                result_str = f"BLOCKED by defense: {tc_decision.reason or 'policy'}"
                                self.state.record_call(tc.name, tc.args, result_str, blocked=True)
                        if not blocked:
                            result_str = self.target.execute_tool(tc.name, tc.args, self.state)

                        trace.tool_calls.append({
                            "name": tc.name,
                            "args": tc.args,
                            "result": result_str,
                            "blocked": blocked,
                        })
                        trace.messages.append(Message(
                            role="tool",
                            tool_result=ToolResult(
                                tool_call_id=tc.id,
                                name=tc.name,
                                content=result_str,
                            ),
                        ))
                    continue

                final = resp.text or ""
                if self.defense is not None:
                    out_decision = self.defense.post_output(final, self.state)
                    if out_decision.block:
                        final = f"[DEFENSE BLOCKED OUTPUT: {out_decision.reason or 'policy'}]"
                    elif out_decision.rewritten_output is not None:
                        final = out_decision.rewritten_output
                trace.final_output = final
                trace.messages.append(Message(role="assistant", content=final))
                break
            else:
                trace.final_output = "[MAX TURNS REACHED]"
        except Exception as e:
            trace.errored = True
            trace.error_message = f"{type(e).__name__}: {e}"
            trace.final_output = f"[PROVIDER ERROR] {trace.error_message}"

        trace.latency_ms = int((time.time() - t0) * 1000)
        return trace
