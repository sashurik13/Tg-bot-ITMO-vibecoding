from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from app.agent.access_policy import ComponentGateway
from app.agent.errors import AgentError
from app.agent.lab3_contracts import (
    AgentRequest,
    Component,
    EmptyFacts,
    RouteDecision,
    build_request,
    build_result,
)


def test_contract_rejects_unknown_route_and_confidence():
    with pytest.raises(ValidationError):
        RouteDecision(target="other", reason="unknown", confidence=0.5)
    with pytest.raises(ValidationError):
        RouteDecision(target="clarify", reason="unknown", confidence=1.1)


def test_request_requires_aware_time_and_iana_zone():
    values = dict(
        request_id=uuid4(),
        trace_id=uuid4(),
        actor_id=12,
        text="hello",
        intent="user_query",
        occurred_at=datetime(2026, 1, 1),
        timezone="Europe/Moscow",
    )
    with pytest.raises(ValidationError):
        AgentRequest(**values)
    values["occurred_at"] = datetime(2026, 1, 1, tzinfo=UTC)
    values["timezone"] = "Not/A_Zone"
    with pytest.raises(ValidationError):
        AgentRequest(**values)


def test_model_cannot_supply_trusted_identifiers_or_used_tools():
    request = build_request(
        actor_id=12,
        text="hello",
        intent="user_query",
        occurred_at=datetime(2026, 1, 1, tzinfo=UTC),
        timezone_name="Europe/Moscow",
    )
    assert request.actor_id == 12
    with pytest.raises(ValidationError):
        build_result(
            {
                "message": "ok",
                "confidence": 1,
                "actor_id": 13,
                "request_id": str(uuid4()),
                "used_tools": ["add_reminder"],
            },
            status="success",
            facts=EmptyFacts(),
            used_tools=(),
        )


class FakeGateway:
    def __init__(self):
        self.tools = [{"name": "get_schedule"}, {"name": "new_server_tool"}]
        self.resources = [{"uri": "schedule://current-week"}, {"uri": "secret://data"}]
        self.calls = []

    async def list_tools(self):
        return self.tools

    async def list_resources(self):
        return self.resources

    async def call_tool(self, name, arguments):
        self.calls.append(name)
        return {}

    async def read_resource(self, uri):
        self.calls.append(uri)
        return {}


async def test_component_policy_rechecks_discovery_and_denies_unknown():
    fake = FakeGateway()
    schedule = ComponentGateway(fake, Component.SCHEDULE)
    await schedule.call_tool("get_schedule", {})
    await schedule.read_resource("schedule://current-week")
    fake.tools = []
    with pytest.raises(AgentError):
        await schedule.call_tool("get_schedule", {})
    for name in ("new_server_tool", "get_weather", "search_materials"):
        with pytest.raises(AgentError):
            await schedule.call_tool(name, {})
    with pytest.raises(AgentError):
        await schedule.read_resource("secret://data")
    with pytest.raises(AgentError):
        await ComponentGateway(fake, Component.ROUTER).call_tool("get_schedule", {})
    with pytest.raises(AgentError):
        await ComponentGateway(fake, Component.BRIEFING).read_resource("schedule://current-week")
    assert fake.calls == ["get_schedule", "schedule://current-week"]
