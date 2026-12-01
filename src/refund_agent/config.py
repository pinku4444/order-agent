"""Application settings, loaded from environment variables / .env (prefix ``RA_``)."""

from __future__ import annotations

from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class FaultSpec(BaseSettings):
    """Fault injected into one tool. Used for outage tests and chaos drills."""

    model_config = SettingsConfigDict(extra="forbid")

    mode: Literal["timeout", "error", "flaky"]
    # flaky: the first ``fail_times`` attempts per run fail, later ones succeed
    fail_times: int = 1
    latency_s: float = 0.0


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RA_", env_file=".env", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"

    # --- model ---------------------------------------------------------------------------
    # "openai" = any OpenAI-compatible server (vLLM, llama.cpp). "naive" = deterministic fake model,
    # for load / chaos tests of the infrastructure without a GPU.
    llm_provider: Literal["ollama", "openai", "naive"] = "ollama"
    llm_model: str = "qwen3:4b-instruct"  # Qwen3-4B-Instruct-2507: no thinking, native tools
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str = "not-needed"
    llm_temperature: float = 0.0
    llm_seed: int = 42
    llm_num_ctx: int = 4096  # prompts are ~1-2k tokens; a smaller KV cache matters on 8 GB machines
    llm_timeout_s: float = 120.0
    llm_max_attempts: int = 3
    llm_max_concurrency: int = 2

    # --- agent ---------------------------------------------------------------------------
    max_steps: int = 8
    approval_threshold: Decimal = Decimal("100")
    refund_window_days: int = 30

    # --- tools / resilience ----------------------------------------------------------------
    tool_timeout_s: float = 5.0
    tool_max_attempts: int = 3
    retry_initial_s: float = 0.5
    retry_max_s: float = 4.0
    faults: dict[str, FaultSpec] = Field(default_factory=dict)

    # --- storage ---------------------------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    var_dir: Path = PROJECT_ROOT / "var"
    database_url: str = f"sqlite+aiosqlite:///{PROJECT_ROOT / 'var' / 'refund_agent.db'}"
    # "auto": postgres DB -> AsyncPostgresSaver, sqlite DB -> AsyncSqliteSaver
    checkpointer: Literal["auto", "memory"] = "auto"

    # --- queue / API -----------------------------------------------------------------------
    redis_url: str | None = None  # None = run jobs in-process (dev / tests)
    worker_max_jobs: int = 4
    job_timeout_s: int = 600
    max_queue_depth: int = 200
    requester_api_keys: list[str] = Field(default_factory=lambda: ["dev-requester-key"])
    approver_api_keys: list[str] = Field(default_factory=lambda: ["dev-approver-key"])
    rate_limit: str = "60/minute"

    # --- observability ---------------------------------------------------------------------
    service_name: str = "refund-agent"
    otlp_endpoint: str | None = None  # e.g. http://localhost:6006/v1/traces (Phoenix)
    traces_file: Path | None = PROJECT_ROOT / "var" / "traces.jsonl"
    log_level: str = "INFO"
    log_json: bool = False

    @field_validator("approval_threshold", mode="before")
    @classmethod
    def _decimal(cls, v: object) -> object:
        return Decimal(str(v)) if isinstance(v, int | float) else v

    @property
    def orders_path(self) -> Path:
        return self.data_dir / "orders.json"

    @property
    def policies_path(self) -> Path:
        return self.data_dir / "policies.json"

    @property
    def ledger_path(self) -> Path:
        return self.var_dir / "payments_ledger.json"

    @property
    def escalations_path(self) -> Path:
        return self.var_dir / "escalations.json"


@lru_cache
def get_settings() -> Settings:
    return Settings()
