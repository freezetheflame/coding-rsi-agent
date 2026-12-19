"""Unit tests for dual-protocol LLM gateway parsing, ModelProfile, and RoleRouter."""

from __future__ import annotations

import pytest

from agent_harness.llm.gateway import UnifiedLLMGateway, _parse_usage, _safe_parse_json_args
from agent_harness.llm.profiles import resolve_profile
from agent_harness.llm.router import RoleRouter
from agent_harness.types import LLMMessage, LLMResponse, ModelRole, ToolCall


def test_usage_parsing_supports_chat_and_responses_formats():
    u_chat = _parse_usage(
        {
            "prompt_tokens": 1000,
            "completion_tokens": 200,
            "total_tokens": 1200,
            "prompt_tokens_details": {"cached_tokens": 800, "cache_write_tokens": 50},
            "completion_tokens_details": {"reasoning_tokens": 60},
        }
    )
    assert u_chat.prompt_tokens == 1000
    assert u_chat.cached_tokens == 800
    assert u_chat.uncached_prompt_tokens == 200
    assert u_chat.reasoning_tokens == 60
    assert abs(u_chat.cache_hit_rate - 0.8) < 1e-6

    u_resp = _parse_usage(
        {
            "input_tokens": 500,
            "output_tokens": 100,
            "total_tokens": 600,
            "input_tokens_details": {"cached_tokens": 450},
            "output_tokens_details": {"reasoning_tokens": 30},
        }
    )
    assert u_resp.prompt_tokens == 500
    assert u_resp.cached_tokens == 450
    assert u_resp.reasoning_tokens == 30


def test_chat_and_responses_payload_conversion():
    gw = UnifiedLLMGateway(api_key="dummy", base_url="http://localhost")
    prof = resolve_profile("qoder-cn/dmodel")

    msgs = [
        LLMMessage(role="system", content="SYS"),
        LLMMessage(role="user", content="Solve X"),
        LLMMessage(
            role="assistant",
            content=None,
            reasoning_content="Thinking...",
            tool_calls=[ToolCall(id="call_1", name="read", arguments={"path": "a.py"})],
        ),
        LLMMessage(role="tool", tool_call_id="call_1", name="read", content="1| x = 1"),
    ]

    chat_msgs = gw._build_chat_messages(msgs, prof)
    assert chat_msgs[2]["reasoning_content"] == "Thinking..."
    assert chat_msgs[2]["tool_calls"][0]["function"]["name"] == "read"
    assert chat_msgs[3]["tool_call_id"] == "call_1"

    instructions, resp_items = gw._build_responses_input(msgs)
    assert instructions == "SYS"
    assert [it.get("type") or it.get("role") for it in resp_items] == [
        "user",
        "function_call",
        "function_call_output",
    ]

    parsed = gw._parse_responses_json(
        {
            "model": "qoder-cn/dmodel",
            "status": "completed",
            "usage": {
                "input_tokens": 397,
                "input_tokens_details": {"cached_tokens": 384},
                "output_tokens": 121,
                "output_tokens_details": {"reasoning_tokens": 32},
                "total_tokens": 518,
            },
            "output": [
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Plan step"}]},
                {"type": "message", "content": [{"type": "output_text", "text": "Doing it"}]},
                {"type": "function_call", "call_id": "fc1", "name": "search", "arguments": '{"query":"newton"}'},
            ],
        }
    )
    assert parsed.reasoning_content == "Plan step"
    assert parsed.content == "Doing it"
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "search"
    assert parsed.tool_calls[0].arguments == {"query": "newton"}
    assert parsed.usage.cached_tokens == 384


def test_safe_parse_json_args_handles_malformed_json():
    bad = _safe_parse_json_args("{not valid json")
    assert "_parse_error" in bad


@pytest.mark.asyncio
async def test_role_router_single_model_lock_vs_asymmetric_mode():
    seen_models: list[str] = []

    class DummyProvider:
        async def complete(self, *, messages, tools, model, params, role: ModelRole = "solver"):
            seen_models.append(model)
            return LLMResponse(content="ok", model=model)

    locked = RoleRouter(
        provider=DummyProvider(),
        default_model="qoder-cn/dmodel",
        default_params={},
        strict_single_model=True,
        role_models={"explorer": "qoder-cn/mmodel_latest"},
    )
    await locked.complete(messages=[], tools=[], role="solver")
    await locked.complete(messages=[], tools=[], role="explorer")
    assert seen_models == ["qoder-cn/dmodel", "qoder-cn/dmodel"]

    seen_models.clear()
    asym = RoleRouter(
        provider=DummyProvider(),
        default_model="qoder-cn/dmodel",
        default_params={},
        strict_single_model=False,
        role_models={"explorer": "qoder-cn/mmodel_latest"},
    )
    await asym.complete(messages=[], tools=[], role="solver")
    await asym.complete(messages=[], tools=[], role="explorer")
    assert seen_models == ["qoder-cn/dmodel", "qoder-cn/mmodel_latest"]
