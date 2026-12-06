"""Request and response models shared by the assistant, the triage step and the API."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field
from typing_extensions import Literal


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    api_calls: int = 0

    def add(self, response_usage: Any) -> None:
        self.input_tokens += getattr(response_usage, "input_tokens", 0) or 0
        self.output_tokens += getattr(response_usage, "output_tokens", 0) or 0
        self.api_calls += 1


# ---- assistant -------------------------------------------------------------

class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: List[ChatTurn] = Field(default_factory=list, max_length=20)


class ToolCall(BaseModel):
    name: str
    input: Dict[str, Any]
    output: Dict[str, Any]
    is_error: bool = False


class AssistantReply(BaseModel):
    answer: str
    tool_calls: List[ToolCall] = Field(default_factory=list)
    citations: List[str] = Field(default_factory=list)
    skus_mentioned: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    needs_human_review: bool = False
    stop_reason: Optional[str] = None
    model: str
    usage: Usage = Field(default_factory=Usage)
    latency_ms: int = 0


# ---- ticket triage ---------------------------------------------------------

Intent = Literal[
    "fitment_question", "order_status", "return_request",
    "warranty_claim", "product_issue", "other",
]


class TriageRequest(BaseModel):
    email: str = Field(min_length=5, max_length=8000)


class TriageResult(BaseModel):
    """The fields we want from every customer email. Mirrors TRIAGE_SCHEMA in triage.py."""
    intent: Intent
    urgency: Literal["low", "normal", "high"]
    order_number: Optional[str]
    vehicle_year: Optional[int]
    vehicle_make: Optional[str]
    vehicle_model: Optional[str]
    safety_concern: bool
    needs_human_review: bool
    summary: str


class TriageOutcome(BaseModel):
    result: TriageResult
    rule_overrides: List[str] = Field(default_factory=list)
    model: str
    usage: Usage = Field(default_factory=Usage)
    latency_ms: int = 0
