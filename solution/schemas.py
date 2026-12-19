"""Input and output contracts for the ticket pipeline."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class LLMOut(BaseModel):
    """Strict flat schema returned by the single per-ticket LLM call."""
    model_config = ConfigDict(extra="forbid")
    solvable: bool
    solvable_reason: str
    is_clear: bool
    missing_information: list[str]
    suggested_rewrite: str
    module: Literal["finance", "inventory", "sales", "procurement", "hr_payroll", "other"]
    requires_developer: bool
    no_answer_in_kb: bool
    used_source_ids: list[str]
    public_summary: str
    public_steps: list[str]
    dev_root_cause: str
    dev_fix_steps: list[str]
    dev_components: list[str]


class TicketIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(pattern=r"^T-[0-9]{4,6}$")
    created_at: str
    client_id: str
    subject: str
    description: str
    priority: Literal["P1", "P2", "P3", "P4"] | None = None
    module: str | None = None
    attachments_text: str | None = None


class Solvable(BaseModel):
    value: bool
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(max_length=400)


class Clarity(BaseModel):
    is_clear: bool
    missing_information: list[str]
    suggested_rewrite: str | None


class Classification(BaseModel):
    module: Literal["finance", "inventory", "sales", "procurement", "hr_payroll", "other"]


class Solution(BaseModel):
    summary: str
    steps: list[str]
    audience: Literal["client", "functional", "support", "developer"]


class TechnicalSolution(BaseModel):
    root_cause_hypothesis: str
    fix_steps: list[str]
    affected_components: list[str] = []


class Citation(BaseModel):
    id: str
    source_type: Literal["ticket", "module_note"] | None = None
    relevance: float | None = Field(default=None, ge=0, le=1)
    quote: str | None = Field(default=None, max_length=500)


class Telemetry(BaseModel):
    latency_ms: float = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0
    model: str = "none"


class Prediction(BaseModel):
    ticket_id: str
    solvable_by_ai: Solvable
    clarity: Clarity
    classification: Classification
    requires_technical_team: bool
    visibility: Literal["direct", "technical_restricted", "manual"]
    solution: Solution | None
    technical_solution: TechnicalSolution | None
    citations: list[Citation]
    similar_ticket_ids: list[str] = []
    confidence: float = Field(ge=0, le=1)
    telemetry: Telemetry
    debug: dict = {}

