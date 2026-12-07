import json
from unittest.mock import AsyncMock

import pytest

from app.agent.clock import SystemClock
from app.agent.decisions import Decision
from app.agent.errors import AgentError, ErrorCode
from app.agent.lab3_contracts import AgentResult
from app.agent.supervisor import (
    KnowledgeAgent,
    LifestyleAgent,
    Router,
    ScheduleAgent,
    Supervisor,
)


class FakeLLM:
    def __init__(self, target, tool=None):
        self.target = target
        self.tool = tool
        self.offered = []

    async def generate(self, **kwargs):
        assert all(
            x in kwargs["instructions"] for x in ("schedule", "knowledge", "lifestyle", "clarify")
        )
        return json.dumps({"target": self.target, "reason": "test", "confidence": 0.9})

    async def decide(self, **kwargs):
        self.offered.append([x["name"] for x in kwargs["tools"]])
        if kwargs["exchanges"]:
            return Decision(kind="answer", text="Проверенный ответ")
        return Decision(kind="tool", name=self.tool, arguments={"date": "2026-11-17"}, call_id="1")


class FakeMCP:
    def __init__(self):
        self.calls = []
        self.resources = []

    async def list_tools(self):
        return [
            {"name": x}
            for x in ("get_schedule", "get_weather", "search_materials", "add_reminder", "unknown")
        ]

    async def list_resources(self):
        return [{"uri": "materials://catalog"}]

    async def read_resource(self, uri):
        self.resources.append(uri)
        return {
            "documents": [
                {
                    "document_id": "python-async",
                    "title": "Async Python",
                    "source": "materials/python_async.md",
                }
            ]
        }

    async def call_tool(self, name, arguments):
        self.calls.append(name)
        if name == "get_schedule":
            return {"date": "2026-11-17", "lessons": []}
        if name == "get_weather":
            return {
                "city": "Москва",
                "country": "Россия",
                "temperature_c": 2,
                "condition": "cloudy",
                "wind_speed": 2,
                "wind_unit": "m/s",
                "observed_at": "2026-11-17T10:00:00+03:00",
                "timezone": "Europe/Moscow",
            }
        if name == "search_materials":
            return {
                "results": [
                    {
                        "document_id": "python-async",
                        "title": "Async Python",
                        "source": "materials/python_async.md",
                        "excerpt": "asyncio",
                    }
                ]
            }
        raise AssertionError(name)


def supervisor(target, tool):
    llm, mcp = FakeLLM(target, tool), FakeMCP()
    service = Supervisor(
        Router(llm),
        ScheduleAgent(llm, mcp),
        KnowledgeAgent(llm, mcp),
        LifestyleAgent(llm, mcp),
        SystemClock(),
    )
    return service, llm, mcp


@pytest.mark.parametrize(
    "target,tool,expected",
    [
        ("schedule", "get_schedule", "schedule"),
        ("knowledge", "search_materials", "knowledge"),
        ("lifestyle", "get_weather", "weather"),
    ],
)
async def test_successful_single_specialist(target, tool, expected):
    service, llm, mcp = supervisor(target, tool)
    result = await service.answer(
        actor_id=1, text="вопрос", history=[], timezone_name="Europe/Moscow"
    )
    assert isinstance(result, AgentResult)
    assert result.status == "success" and result.facts.kind == expected
    assert result.used_tools == (tool,) and mcp.calls == [tool]
    expected_tools = {"get_schedule", "add_reminder"} if tool == "get_schedule" else {tool}
    assert set(llm.offered[0]) == expected_tools
    if target == "knowledge":
        assert mcp.resources == ["materials://catalog"]


@pytest.mark.parametrize("target", ["clarify", "unknown"])
async def test_clarify_or_invalid_route_never_calls_mcp(target):
    service, _, mcp = supervisor(target, "get_schedule")
    result = await service.answer(
        actor_id=1, text="вопрос", history=[], timezone_name="Europe/Moscow"
    )
    assert result.status == "needs_clarification" and mcp.calls == []


@pytest.mark.parametrize(
    "target,forbidden",
    [
        ("schedule", "get_weather"),
        ("knowledge", "add_reminder"),
        ("lifestyle", "add_reminder"),
        ("schedule", "unknown"),
    ],
)
async def test_forbidden_tool_is_never_called(target, forbidden):
    service, _, mcp = supervisor(target, forbidden)
    result = await service.answer(
        actor_id=1, text="вопрос", history=[], timezone_name="Europe/Moscow"
    )
    assert result.status == "failed" and mcp.calls == []


async def test_low_confidence_clarifies_without_mcp():
    service, llm, mcp = supervisor("schedule", "get_schedule")

    async def low_confidence(**kwargs):
        return json.dumps({"target": "schedule", "reason": "uncertain", "confidence": 0.3})

    llm.generate = low_confidence
    result = await service.answer(
        actor_id=1, text="вопрос", history=[], timezone_name="Europe/Moscow"
    )
    assert result.status == "needs_clarification" and mcp.calls == []


async def test_invalid_tool_result_fails_closed():
    service, _, mcp = supervisor("lifestyle", "get_weather")

    async def malformed(name, arguments):
        mcp.calls.append(name)
        return {"temperature_c": "unverified"}

    mcp.call_tool = malformed
    result = await service.answer(
        actor_id=1, text="вопрос", history=[], timezone_name="Europe/Moscow"
    )
    assert result.status == "failed" and result.error_code == "invalid_result"
    assert mcp.calls == ["get_weather"]


async def test_missing_material_search_is_not_found_without_tool_call():
    service, _, mcp = supervisor("knowledge", "search_materials")

    async def no_material_tool():
        return [{"name": "unknown"}]

    mcp.list_tools = no_material_tool
    result = await service.answer(
        actor_id=1, text="вопрос", history=[], timezone_name="Europe/Moscow"
    )
    assert result.status == "not_found" and mcp.calls == []


async def test_valid_route_survives_verbose_model_reason(caplog):
    service, llm, mcp = supervisor("schedule", "get_schedule")
    llm.generate = AsyncMock(
        return_value=json.dumps(
            {
                "target": "schedule",
                "confidence": 0.98,
                "reason": "private-reason " * 20,
            }
        )
    )
    result = await service.answer(
        actor_id=1,
        text="Какие пары завтра?",
        history=[],
        timezone_name="Europe/Moscow",
    )
    assert result.status == "success" and mcp.calls == ["get_schedule"]
    assert "private-reason" not in caplog.text


@pytest.mark.parametrize(
    "raw",
    [
        "private-invalid-json",
        '```json\n{"target":"schedule","reason":"test","confidence":0.9}\n```',
        '{"target":"schedule","reason":"private-missing-confidence"}',
        '{"target":"unknown","reason":"test","confidence":0.9}',
        '{"target":"schedule","reason":"test","confidence":2}',
        '{"target":"schedule","reason":null,"confidence":0.9}',
        "[]",
    ],
)
async def test_invalid_model_route_is_safe_and_requests_clarification(raw, caplog):
    service, llm, mcp = supervisor("schedule", "get_schedule")
    llm.generate = AsyncMock(return_value=raw)
    with pytest.raises(AgentError) as error:
        await service.router.route("private-user-text", [])
    assert error.value.code == ErrorCode.INVALID_RESULT
    result = await service.answer(
        actor_id=1,
        text="private-user-text",
        history=[],
        timezone_name="Europe/Moscow",
    )
    assert result.status == "needs_clarification" and mcp.calls == []
    assert "private-user-text" not in caplog.text
    assert "private-invalid-json" not in caplog.text
    assert "private-missing-confidence" not in caplog.text
