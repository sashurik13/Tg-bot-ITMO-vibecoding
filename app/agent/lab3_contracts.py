"""Validated internal contracts for the Lab 3 supervisor boundary."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import AwareDatetime, Field, field_validator

from app.agent.clock import timezone
from app.agent.models import Model, ShortText


class Component(StrEnum):
    ROUTER = "router"
    SCHEDULE = "schedule"
    KNOWLEDGE = "knowledge"
    LIFESTYLE = "lifestyle"
    BRIEFING = "briefing"


class RouteTarget(StrEnum):
    SCHEDULE = "schedule"
    KNOWLEDGE = "knowledge"
    LIFESTYLE = "lifestyle"
    CLARIFY = "clarify"


Confidence = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class RouteDecision(Model):
    target: RouteTarget
    reason: ShortText
    confidence: Confidence


class AgentRequest(Model):
    request_id: UUID
    trace_id: UUID
    actor_id: int = Field(gt=0)
    text: str = Field(min_length=1, max_length=12000, repr=False)
    intent: Literal["user_query", "daily_briefing"]
    occurred_at: AwareDatetime
    timezone: str

    @field_validator("timezone")
    @classmethod
    def valid_timezone(cls, value: str) -> str:
        timezone(value)
        return value


def build_request(
    *,
    actor_id: int,
    text: str,
    intent: Literal["user_query", "daily_briefing"],
    occurred_at: datetime,
    timezone_name: str,
) -> AgentRequest:
    """Call only with host-derived owner, time and timezone, never model output."""
    return AgentRequest(
        request_id=uuid4(),
        trace_id=uuid4(),
        actor_id=actor_id,
        text=text,
        intent=intent,
        occurred_at=occurred_at,
        timezone=timezone_name,
    )


class ScheduleFacts(Model):
    kind: Literal["schedule"] = "schedule"
    lessons: list[ShortText]


class KnowledgeFacts(Model):
    kind: Literal["knowledge"] = "knowledge"
    sources: list[ShortText]


class WeatherFacts(Model):
    kind: Literal["weather"] = "weather"
    city: ShortText
    temperature_c: float = Field(allow_inf_nan=False)


class EmptyFacts(Model):
    kind: Literal["empty"] = "empty"


Facts = Annotated[
    ScheduleFacts | KnowledgeFacts | WeatherFacts | EmptyFacts, Field(discriminator="kind")
]


class AgentResult(Model):
    status: Literal["success", "needs_clarification", "not_found", "failed"]
    message: str = Field(max_length=4096)
    confidence: Confidence
    facts: Facts
    used_tools: tuple[str, ...]
    error_code: str | None = None


class ModelAnswer(Model):
    """Only these fields may cross from model output into an application result."""

    message: str = Field(max_length=4096)
    confidence: Confidence


def build_result(
    model_output: dict,
    *,
    status: str,
    facts: Facts,
    used_tools: tuple[str, ...],
    error_code: str | None = None,
) -> AgentResult:
    answer = ModelAnswer.model_validate(model_output)
    return AgentResult(
        status=status,
        message=answer.message,
        confidence=answer.confidence,
        facts=facts,
        used_tools=used_tools,
        error_code=error_code,
    )
