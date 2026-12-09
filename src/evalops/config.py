import os
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


class ConfigError(Exception):
    pass

class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    database_url: str = ""
    sqlite_path: str = "data/evalops.db"
    bootstrap_admin_key: str = ""
    redact_pii : bool = True
    max_payload_chars: int = Field(20000, ge=100)
    max_batch_traces: int = Field(100, ge=1, le=1000)
    max_spans_per_trace: int = Field(500, ge=1, le=5000)
    ingest_burst: int = Field(60, ge=1)
    ingest_per_sec: float = Field(20.0, gt=0)
    retention_days: int = Field(30, ge=1)
    inline_worker: bool = False
    judge_provider: Literal["heuristic", "gemini"] = "heuristic"
    judge_model: str = "gemini-3.8-flash"
    judge_samples: int = Field(1, ge=1, le=7)
    online_sample_rate: float = Field(0.1, ge=0.0, le=1.0)
    online_judge_budget_per_hour: int = Field(50, ge=0)
    cors_origins: str = ""
    demo_docs_dir: str = "sample/docs"       # documents for the built-in demo target
    allowed_target_hosts: str = ""           # comma list; http targets for eval runs are refused unless the host is listed
    target_bearer: str = ""  
    maintenance_interval_s: int = Field(300, ge=10) 
    pg_pool_max: int = Field(5, ge=1, le=50)
    metrics_token: str = ""                  # if set, GET /metrics requires "Authorization: Bearer <token>"
    max_body_bytes: int = Field(5_000_000, ge=1000)

    @classmethod
    def from_env(cls, env=None) -> "Settings":
        env = os.environ if env is None else env
        raw = {}
        for name in cls.model_fields:
            value = env.get("EVALOPS_" + name.upper())
            if value is not None and value != "":
                raw[name] = value
        try:
            return cls(**raw)
        except ValidationError as exc:
            problems = "; ".join(f"EVALOPS_{'.'.join(str(p) for p in e['loc']).upper()}: {e['msg']}" for e in exc.errors())
            raise ConfigError(f"invalid configuration: {problems}") from exc

    @property
    def uses_postgres(self) -> bool:
        return self.database_url.startswith(("postgres://", "postgresql://"))