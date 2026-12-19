"""Configuration loading for shared course config.json and runtime environment."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CourseConfig:
    """Shared config.json contract across V0, V1, and V2."""

    model: str
    params: dict[str, Any]
    limit: int
    metric: str

    @classmethod
    def from_file(cls, path: str | Path) -> "CourseConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        model = str(raw["model"]).strip()
        params = dict(raw.get("params") or {})
        limit = int(raw["limit"])
        metric = str(raw["metric"]).strip()
        if not model:
            raise ValueError("config.json: 'model' must be a non-empty string")
        if limit <= 0:
            raise ValueError("config.json: 'limit' must be a positive integer")
        if not metric:
            raise ValueError("config.json: 'metric' must be a non-empty string")
        return cls(model=model, params=params, limit=limit, metric=metric)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "params": self.params,
            "limit": self.limit,
            "metric": self.metric,
        }


@dataclass(frozen=True)
class RuntimeEnv:
    """Environment-provided secrets and infrastructure paths (never packaged)."""

    api_key: str
    base_url: str
    data_dir: Path
    rpm_limit: int = 15
    max_concurrency: int = 2
    task_timeout_sec: int = 900
    strict_single_model: bool = True
    role_models: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls, *, require_api_key: bool = True) -> "RuntimeEnv":
        file_env = _load_user_env_file()
        api_key = (
            os.environ.get("NEWAPI_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or file_env.get("NEWAPI_KEY")
            or file_env.get("OPENAI_API_KEY")
            or ""
        )
        if require_api_key and not api_key:
            raise RuntimeError(
                "Missing API key. Set NEWAPI_KEY (or OPENAI_API_KEY) environment variable "
                "or place it in ~/.agent-harness/config.env."
            )
        base_url = (
            os.environ.get("NEWAPI_BASE_URL")
            or file_env.get("NEWAPI_BASE_URL")
            or "https://api.freezetheflame.cc/v1"
        ).rstrip("/")
        data_dir = Path(
            os.environ.get("AGENT_DATA_DIR") or file_env.get("AGENT_DATA_DIR") or "data"
        ).resolve()
        rpm_limit = int(os.environ.get("AGENT_RPM_LIMIT") or file_env.get("AGENT_RPM_LIMIT") or "15")
        max_concurrency = int(
            os.environ.get("AGENT_MAX_CONCURRENCY") or file_env.get("AGENT_MAX_CONCURRENCY") or "2"
        )
        task_timeout_sec = int(
            os.environ.get("AGENT_TASK_TIMEOUT_SEC") or file_env.get("AGENT_TASK_TIMEOUT_SEC") or "900"
        )
        strict_raw = os.environ.get("AGENT_STRICT_SINGLE_MODEL") or file_env.get(
            "AGENT_STRICT_SINGLE_MODEL", "1"
        )
        strict_single = strict_raw.lower() not in ("0", "false", "no")
        role_models: dict[str, str] = {}
        for role in ("solver", "explorer", "compressor", "reviewer"):
            key_name = f"AGENT_MODEL_{role.upper()}"
            val = os.environ.get(key_name) or file_env.get(key_name)
            if val:
                role_models[role] = val.strip()
        return cls(
            api_key=api_key,
            base_url=base_url,
            data_dir=data_dir,
            rpm_limit=max(1, rpm_limit),
            max_concurrency=max(1, max_concurrency),
            task_timeout_sec=max(30, task_timeout_sec),
            strict_single_model=strict_single,
            role_models=role_models,
        )


def _load_user_env_file() -> dict[str, str]:
    """Read optional user-global ~/.agent-harness/config.env (never inside any repository)."""
    cfg_file = Path.home() / ".agent-harness" / "config.env"
    if not cfg_file.is_file():
        return {}
    parsed: dict[str, str] = {}
    try:
        for raw_line in cfg_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                parsed[k] = v
    except OSError:
        return {}
    return parsed
