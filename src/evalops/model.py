from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .util import valid_id

SpanKind = Literal["llm", "retrieval", "tool", "chain", "agent", "guardrail", "other"]


class SpanIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str | None = None
    parent_id: str | None = None
    kind: SpanKind = "other"
    name: str = Field(min_length=1, max_length=200)
    input: Any = None
    output: Any = None
    start_ts: float
    end_ts: float
    model: str | None = Field(default=None, max_length=200)
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    status: Literal["ok", "error"] = "ok"
    error: str | None = Field(default=None, max_length=2000)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id", "parent_id")
    @classmethod
    def _ids(cls, v):
        if v is not None and not valid_id(v):
            raise ValueError("ids must be 8-64 characters of letters, digits, '_' or '-'")
        return v

class TraceIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str | None = None
    name: str = Field(min_length=1, max_length=200)
    user_id: str | None = Field(default=None, max_length=200)
    session_id: str | None = Field(default=None, max_length=200)
    env: str = Field(default="prod", min_length=1, max_length=40)
    release: str = Field(default="", max_length=100)
    input: Any = None
    output: Any = None
    start_ts: float
    end_ts: float
    status: Literal["ok", "error"] = "ok"
    error: str | None = Field(default=None, max_length=2000)
    tags: list[str] = Field(default_factory=list, max_length=20)
    metadata: dict[str, Any] = Field(default_factory=dict)
    spans: list[SpanIn] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def _id(cls, v):
        if v is not None and not valid_id(v):
            raise ValueError("ids must be 8-64 characters of letters, digits, '_' or '-'")
        return v
    
class IngestBatch(BaseModel):
    traces: list[TraceIn] = Field(min_length=1)


class ScoreIn(BaseModel):
    target_type: Literal["trace", "span", "result"] = "trace"
    target_id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=100)
    value: float
    source: Literal["metric", "judge", "human", "user"] = "user"
    comment: str | None = Field(default=None, max_length=2000)


class DatasetItemIn(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=4000)
    answerable: bool = True
    expected_docs: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    expected_output: str | None = Field(default=None, max_length=8000)
    tags: list[str] = Field(default_factory=list)

class DatasetIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    description: str = Field(default="", max_length=1000)
    items: list[DatasetItemIn] = Field(min_length=1, max_length=5000)

    @field_validator("items")
    @classmethod
    def _unique(cls, items):
        ids = [i.id for i in items]
        if len(ids) != len(set(ids)):
            raise ValueError("item ids must be unique within a dataset")
        return items
    
class EvalRunIn(BaseModel):
    dataset: str = Field(min_length=1, max_length=100)
    target: str = Field(min_length=1, max_length=300)      # e.g. "demo:v1" or "http://host/v1/chat"
    name: str = Field(default="", max_length=200)
    release: str = Field(default="", max_length=100)
    judge: bool = False
    concurrency: int = Field(default=4, ge=1, le=16)
    baseline_run_id: str | None = None

class PromptIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    template: str = Field(min_length=1, max_length=20000)
    label: str = Field(default="", max_length=40)


class Principal(BaseModel):
    """Who is calling, after the API key was checked."""
    project_id: str
    role: Literal["ingest", "admin"]
    key_id: str