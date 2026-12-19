"""Unified Async LLM Gateway supporting OpenAI Chat Completions & Responses APIs.

Features:
- Dual protocol support: `/chat/completions` and `/responses`
- SSE streaming assembly for content, reasoning_content, parallel tool_calls, and usage
- Per-channel async token-bucket rate limiting + concurrency semaphore
- Exponential backoff with jitter on transient HTTP 429/5xx and stream interruptions
- Zero API key logging or persistence
"""

from __future__ import annotations

import asyncio
import json
import random
import time
from typing import Any, Callable

import httpx

from agent_harness.llm.profiles import ModelProfile, resolve_profile
from agent_harness.types import LLMMessage, LLMResponse, ModelRole, TokenUsage, ToolCall


class AsyncRateLimiter:
    """Sliding-interval token bucket + concurrency gate per model channel."""

    def __init__(self, *, rpm: int, max_concurrency: int) -> None:
        self.rpm = max(1, rpm)
        self.min_interval = 60.0 / float(self.rpm)
        self._sem = asyncio.Semaphore(max(1, max_concurrency))
        self._lock = asyncio.Lock()
        self._next_allowed = 0.0

    async def acquire(self) -> None:
        await self._sem.acquire()
        try:
            async with self._lock:
                now = time.monotonic()
                if now < self._next_allowed:
                    await asyncio.sleep(self._next_allowed - now)
                self._next_allowed = max(time.monotonic(), self._next_allowed) + self.min_interval
        except BaseException:
            self._sem.release()
            raise

    def release(self) -> None:
        self._sem.release()


def _safe_parse_json_args(raw: str) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"_value": parsed}
    except json.JSONDecodeError:
        return {"_parse_error": f"Invalid JSON arguments: {raw[:200]}"}


def _parse_usage(raw_usage: dict[str, Any] | None) -> TokenUsage:
    if not isinstance(raw_usage, dict):
        return TokenUsage()
    prompt = int(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens") or 0)
    completion = int(raw_usage.get("completion_tokens") or raw_usage.get("output_tokens") or 0)
    total = int(raw_usage.get("total_tokens") or (prompt + completion))

    prompt_details = (
        raw_usage.get("prompt_tokens_details")
        or raw_usage.get("input_tokens_details")
        or {}
    )
    comp_details = (
        raw_usage.get("completion_tokens_details")
        or raw_usage.get("output_tokens_details")
        or {}
    )
    cached = int(prompt_details.get("cached_tokens") or 0)
    cache_write = int(prompt_details.get("cache_write_tokens") or 0)
    reasoning = int(comp_details.get("reasoning_tokens") or 0)

    return TokenUsage(
        prompt_tokens=prompt,
        cached_tokens=cached,
        cache_write_tokens=cache_write,
        completion_tokens=completion,
        reasoning_tokens=reasoning,
        total_tokens=total,
    )


class UnifiedLLMGateway:
    """Async OpenAI-compatible gateway implementing the LLMProvider seam."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        rpm_override: int | None = None,
        concurrency_override: int | None = None,
        max_retries: int = 5,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._rpm_override = rpm_override
        self._concurrency_override = concurrency_override
        self._max_retries = max_retries
        self._limiters: dict[str, AsyncRateLimiter] = {}
        self._client: httpx.AsyncClient | None = None

    def _get_client(self, read_timeout: float) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=20.0, read=read_timeout, write=30.0, pool=30.0),
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
            )
        return self._client

    def _get_limiter(self, profile: ModelProfile) -> AsyncRateLimiter:
        key = profile.model_id
        if key not in self._limiters:
            rpm = self._rpm_override if self._rpm_override is not None else profile.default_rpm
            conc = (
                self._concurrency_override
                if self._concurrency_override is not None
                else profile.default_concurrency
            )
            self._limiters[key] = AsyncRateLimiter(rpm=rpm, max_concurrency=conc)
        return self._limiters[key]

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()

    async def complete(
        self,
        *,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]],
        model: str,
        params: dict[str, Any],
        role: ModelRole = "solver",
        on_delta: Callable[[str, str], None] | None = None,
    ) -> LLMResponse:
        profile = resolve_profile(model)
        protocol = str(params.get("protocol") or profile.default_protocol).lower()
        limiter = self._get_limiter(profile)

        last_err: Exception | None = None
        for attempt in range(self._max_retries + 1):
            await limiter.acquire()
            t0 = time.monotonic()
            try:
                if protocol == "responses":
                    resp = await self._call_responses(
                        messages=messages,
                        tools=tools,
                        model=model,
                        params=params,
                        profile=profile,
                        on_delta=on_delta,
                    )
                else:
                    resp = await self._call_chat_completions(
                        messages=messages,
                        tools=tools,
                        model=model,
                        params=params,
                        profile=profile,
                        on_delta=on_delta,
                    )
                resp.latency_ms = int((time.monotonic() - t0) * 1000)
                resp.model = resp.model or model
                return resp
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = exc
                retryable = True
            except httpx.HTTPStatusError as exc:
                last_err = exc
                status = exc.response.status_code
                retryable = status in (408, 409, 429, 500, 502, 503, 504)
            finally:
                limiter.release()

            if not retryable or attempt >= self._max_retries:
                break
            backoff = min(60.0, (2.0**attempt) + random.uniform(0.2, 1.5))
            await asyncio.sleep(backoff)

        assert last_err is not None
        raise RuntimeError(f"LLM request failed after {self._max_retries + 1} attempts: {last_err}") from last_err

    # ------------------------------------------------------------------
    # Protocol 1: OpenAI Chat Completions (/v1/chat/completions)
    # ------------------------------------------------------------------
    def _build_chat_messages(
        self,
        messages: list[LLMMessage],
        profile: ModelProfile,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "assistant":
                item: dict[str, Any] = {"role": "assistant"}
                item["content"] = m.content if m.content is not None else ""
                if profile.retain_reasoning_content and m.reasoning_content:
                    item["reasoning_content"] = m.reasoning_content
                if m.tool_calls:
                    item["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.raw_arguments
                                or json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in m.tool_calls
                    ]
                out.append(item)
            elif m.role == "tool":
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.tool_call_id or "",
                        "content": m.content or "",
                    }
                )
            else:
                out.append({"role": m.role, "content": m.content or ""})
        return out

    async def _call_chat_completions(
        self,
        *,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]],
        model: str,
        params: dict[str, Any],
        profile: ModelProfile,
        on_delta: Callable[[str, str], None] | None = None,
    ) -> LLMResponse:
        use_stream = bool(params.get("stream", profile.stream_default))
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._build_chat_messages(messages, profile),
            "stream": use_stream,
        }
        if tools:
            payload["tools"] = tools
            payload["parallel_tool_calls"] = True

        # Apply temperature respecting model profile constraints
        if profile.fixed_temperature is not None:
            payload["temperature"] = profile.fixed_temperature
        elif "temperature" in params and params["temperature"] is not None:
            payload["temperature"] = params["temperature"]

        max_tokens = params.get("max_tokens") or profile.max_output_tokens
        payload["max_tokens"] = min(int(max_tokens), profile.max_output_tokens)
        if "top_p" in params and params["top_p"] is not None:
            payload["top_p"] = params["top_p"]
        if use_stream:
            payload["stream_options"] = {"include_usage": True}

        url = f"{self._base_url}/chat/completions"
        client = self._get_client(profile.read_timeout_sec)

        if not use_stream:
            r = await client.post(url, json=payload)
            r.raise_for_status()
            return self._parse_chat_json(r.json())

        # SSE streaming assembly
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tc_acc: dict[int, dict[str, str]] = {}
        finish_reason = ""
        usage = TokenUsage()
        resp_model = model

        async with client.stream("POST", url, json=payload) as r:
            if r.status_code >= 400:
                await r.aread()
                r.raise_for_status()
            async for line in r.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if chunk.get("model"):
                    resp_model = str(chunk["model"])
                if chunk.get("usage"):
                    usage = _parse_usage(chunk["usage"])
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                ch0 = choices[0]
                if ch0.get("finish_reason"):
                    finish_reason = str(ch0["finish_reason"])
                delta = ch0.get("delta") or {}
                if delta.get("content"):
                    piece = str(delta["content"])
                    content_parts.append(piece)
                    if on_delta is not None:
                        on_delta("content", piece)
                if delta.get("reasoning_content"):
                    rpiece = str(delta["reasoning_content"])
                    reasoning_parts.append(rpiece)
                    if on_delta is not None:
                        on_delta("reasoning", rpiece)
                for tc_delta in delta.get("tool_calls") or []:
                    idx = int(tc_delta.get("index", 0))
                    is_new = idx not in tc_acc
                    entry = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if tc_delta.get("id"):
                        entry["id"] = str(tc_delta["id"])
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += str(fn["name"])
                        if is_new and on_delta is not None:
                            on_delta("tool_call", entry["name"])
                    if fn.get("arguments"):
                        entry["arguments"] += str(fn["arguments"])

        tool_calls = [
            ToolCall(
                id=entry["id"] or f"call_{idx}",
                name=entry["name"],
                arguments=_safe_parse_json_args(entry["arguments"]),
                raw_arguments=entry["arguments"],
            )
            for idx, entry in sorted(tc_acc.items())
            if entry["name"]
        ]
        return LLMResponse(
            content="".join(content_parts) or None,
            reasoning_content="".join(reasoning_parts) or None,
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=finish_reason,
            model=resp_model,
        )

    def _parse_chat_json(self, data: dict[str, Any]) -> LLMResponse:
        choices = data.get("choices") or []
        if not choices:
            return LLMResponse(usage=_parse_usage(data.get("usage")), model=str(data.get("model") or ""))
        ch0 = choices[0]
        msg = ch0.get("message") or {}
        tool_calls: list[ToolCall] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw_args = str(fn.get("arguments") or "")
            tool_calls.append(
                ToolCall(
                    id=str(tc.get("id") or f"call_{idx}"),
                    name=str(fn.get("name") or ""),
                    arguments=_safe_parse_json_args(raw_args),
                    raw_arguments=raw_args,
                )
            )
        return LLMResponse(
            content=msg.get("content"),
            reasoning_content=msg.get("reasoning_content"),
            tool_calls=tool_calls,
            usage=_parse_usage(data.get("usage")),
            finish_reason=str(ch0.get("finish_reason") or ""),
            model=str(data.get("model") or ""),
        )

    # ------------------------------------------------------------------
    # Protocol 2: OpenAI Responses API (/v1/responses)
    # ------------------------------------------------------------------
    def _build_responses_input(
        self,
        messages: list[LLMMessage],
    ) -> tuple[str | None, list[dict[str, Any]]]:
        instructions_parts: list[str] = []
        items: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                if m.content:
                    instructions_parts.append(m.content)
            elif m.role == "user":
                items.append({"role": "user", "content": m.content or ""})
            elif m.role == "assistant":
                if m.content:
                    items.append({"role": "assistant", "content": m.content})
                for tc in m.tool_calls:
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": tc.id,
                            "name": tc.name,
                            "arguments": tc.raw_arguments
                            or json.dumps(tc.arguments, ensure_ascii=False),
                        }
                    )
            elif m.role == "tool":
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": m.tool_call_id or "",
                        "output": m.content or "",
                    }
                )
        instructions = "\n\n".join(instructions_parts) if instructions_parts else None
        return instructions, items

    def _convert_tools_for_responses(self, tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        converted: list[dict[str, Any]] = []
        for t in tools:
            if t.get("type") == "function" and "function" in t:
                fn = t["function"]
                converted.append(
                    {
                        "type": "function",
                        "name": fn["name"],
                        "description": fn.get("description", ""),
                        "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                    }
                )
            else:
                converted.append(t)
        return converted

    async def _call_responses(
        self,
        *,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]],
        model: str,
        params: dict[str, Any],
        profile: ModelProfile,
        on_delta: Callable[[str, str], None] | None = None,
    ) -> LLMResponse:
        instructions, input_items = self._build_responses_input(messages)
        use_stream = bool(params.get("stream", profile.stream_default))
        payload: dict[str, Any] = {
            "model": model,
            "input": input_items,
            "stream": use_stream,
        }
        if instructions:
            payload["instructions"] = instructions
        if tools:
            payload["tools"] = self._convert_tools_for_responses(tools)
            payload["parallel_tool_calls"] = True

        if profile.fixed_temperature is not None:
            payload["temperature"] = profile.fixed_temperature
        elif "temperature" in params and params["temperature"] is not None:
            payload["temperature"] = params["temperature"]

        max_tokens = params.get("max_tokens") or profile.max_output_tokens
        payload["max_output_tokens"] = min(int(max_tokens), profile.max_output_tokens)

        url = f"{self._base_url}/responses"
        client = self._get_client(profile.read_timeout_sec)

        if not use_stream:
            r = await client.post(url, json=payload)
            r.raise_for_status()
            return self._parse_responses_json(r.json())

        # Responses SSE stream handling
        completed_payload: dict[str, Any] | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        fc_by_id: dict[str, dict[str, str]] = {}

        async with client.stream("POST", url, json=payload) as r:
            if r.status_code >= 400:
                await r.aread()
                r.raise_for_status()
            async for line in r.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                ev_type = ev.get("type", "")
                if ev_type == "response.completed" and isinstance(ev.get("response"), dict):
                    completed_payload = ev["response"]
                elif ev_type == "response.output_text.delta":
                    piece = str(ev.get("delta") or "")
                    content_parts.append(piece)
                    if piece and on_delta is not None:
                        on_delta("content", piece)
                elif ev_type == "response.reasoning_summary_text.delta":
                    rpiece = str(ev.get("delta") or "")
                    reasoning_parts.append(rpiece)
                    if rpiece and on_delta is not None:
                        on_delta("reasoning", rpiece)
                elif ev_type == "response.output_item.added":
                    item = ev.get("item") or {}
                    if item.get("type") == "function_call":
                        iid = str(item.get("id") or item.get("call_id") or len(fc_by_id))
                        fname = str(item.get("name") or "")
                        fc_by_id[iid] = {
                            "call_id": str(item.get("call_id") or iid),
                            "name": fname,
                            "arguments": str(item.get("arguments") or ""),
                        }
                        if fname and on_delta is not None:
                            on_delta("tool_call", fname)
                elif ev_type == "response.function_call_arguments.delta":
                    iid = str(ev.get("item_id") or "")
                    if iid in fc_by_id:
                        fc_by_id[iid]["arguments"] += str(ev.get("delta") or "")
                elif ev_type == "response.output_item.done":
                    item = ev.get("item") or {}
                    if item.get("type") == "function_call":
                        iid = str(item.get("id") or item.get("call_id") or len(fc_by_id))
                        fc_by_id[iid] = {
                            "call_id": str(item.get("call_id") or iid),
                            "name": str(item.get("name") or ""),
                            "arguments": str(item.get("arguments") or ""),
                        }

        if completed_payload is not None:
            return self._parse_responses_json(completed_payload)

        tool_calls = [
            ToolCall(
                id=entry["call_id"],
                name=entry["name"],
                arguments=_safe_parse_json_args(entry["arguments"]),
                raw_arguments=entry["arguments"],
            )
            for entry in fc_by_id.values()
            if entry["name"]
        ]
        return LLMResponse(
            content="".join(content_parts) or None,
            reasoning_content="".join(reasoning_parts) or None,
            tool_calls=tool_calls,
            model=model,
        )

    def _parse_responses_json(self, data: dict[str, Any]) -> LLMResponse:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        output_items = data.get("output") or []

        for item in output_items:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "reasoning":
                for s in item.get("summary") or []:
                    if isinstance(s, dict) and s.get("text"):
                        reasoning_parts.append(str(s["text"]))
            elif itype == "message":
                for c in item.get("content") or []:
                    if isinstance(c, dict) and c.get("text"):
                        content_parts.append(str(c["text"]))
            elif itype == "function_call":
                raw_args = str(item.get("arguments") or "")
                tool_calls.append(
                    ToolCall(
                        id=str(item.get("call_id") or item.get("id") or f"call_{len(tool_calls)}"),
                        name=str(item.get("name") or ""),
                        arguments=_safe_parse_json_args(raw_args),
                        raw_arguments=raw_args,
                    )
                )

        return LLMResponse(
            content="\n".join(content_parts) or None,
            reasoning_content="\n".join(reasoning_parts) or None,
            tool_calls=tool_calls,
            usage=_parse_usage(data.get("usage")),
            finish_reason=str(data.get("status") or ""),
            model=str(data.get("model") or ""),
            raw_items=output_items,
        )
