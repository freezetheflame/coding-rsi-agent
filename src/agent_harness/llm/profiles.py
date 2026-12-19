"""Model capability profiles (protocol quirks, temperature bounds, rate limits)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    default_protocol: str = "chat_completions"  # "chat_completions" | "responses"
    context_window: int = 256_000
    max_output_tokens: int = 16_384
    stream_default: bool = True
    read_timeout_sec: float = 240.0
    fixed_temperature: float | None = None
    reasoning_always_on: bool = False
    retain_reasoning_content: bool = True
    default_rpm: int = 15
    default_concurrency: int = 2
    cached_input_weight: float = 0.1
    output_weight: float = 4.0


BUILTIN_PROFILES: dict[str, ModelProfile] = {
    "qoder-cn/dmodel": ModelProfile(
        model_id="qoder-cn/dmodel",
        default_protocol="chat_completions",
        context_window=256_000,
        max_output_tokens=16_384,
        stream_default=True,
        read_timeout_sec=240.0,
        retain_reasoning_content=True,
        default_rpm=15,
        default_concurrency=2,
    ),
    "qoder-cn/mmodel_latest": ModelProfile(
        model_id="qoder-cn/mmodel_latest",
        default_protocol="chat_completions",
        context_window=512_000,
        max_output_tokens=16_384,
        stream_default=True,
        read_timeout_sec=120.0,
        retain_reasoning_content=True,
        default_rpm=20,
        default_concurrency=2,
    ),
    "subq-savant-1.4": ModelProfile(
        model_id="subq-savant-1.4",
        default_protocol="chat_completions",
        context_window=4_000_000,
        max_output_tokens=32_768,
        stream_default=True,
        read_timeout_sec=240.0,
        fixed_temperature=1.0,
        reasoning_always_on=True,
        retain_reasoning_content=True,
        default_rpm=60,
        default_concurrency=6,
    ),
    "subq-savant-latest": ModelProfile(
        model_id="subq-savant-latest",
        default_protocol="chat_completions",
        context_window=4_000_000,
        max_output_tokens=32_768,
        stream_default=True,
        read_timeout_sec=240.0,
        fixed_temperature=1.0,
        reasoning_always_on=True,
        retain_reasoning_content=True,
        default_rpm=60,
        default_concurrency=6,
    ),
}


def resolve_profile(model_id: str) -> ModelProfile:
    if model_id in BUILTIN_PROFILES:
        return BUILTIN_PROFILES[model_id]
    if model_id.startswith("subq-savant"):
        return BUILTIN_PROFILES["subq-savant-1.4"]
    return ModelProfile(model_id=model_id)
