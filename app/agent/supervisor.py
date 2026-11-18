"""Synchronous Lab 3 routing; old conversation modes stay on the Lab 2 path."""

import json
from typing import Protocol

from pydantic import ValidationError

from app.agent.access_policy import TOOL_RIGHTS, ComponentGateway
from app.agent.clock import Clock
from app.agent.decisions import AgentLLM, Decision, ToolExchange
from app.agent.errors import AgentError, ErrorCode
from app.agent.lab3_contracts import (
    AgentRequest,
    AgentResult,
    Component,
    EmptyFacts,
    KnowledgeFacts,
    RouteDecision,
    RouteTarget,
    ScheduleFacts,
    WeatherFacts,
    build_request,
)
from app.agent.mcp_contracts import OUTPUT_MODELS
from app.agent.models import PreparedAction
from app.agent.reminders import ReminderProposal, ReminderService, proposal_catalog
from app.agent.service import ERROR_MESSAGES

CLARIFY = "Уточни, пожалуйста: нужен ответ о расписании, учебных материалах или погоде?"


class RouterLLM(Protocol):
    async def generate(
        self, *, instructions: str, messages: list[dict], temperature: float
    ) -> str: ...


class Router:
    def __init__(self, llm: RouterLLM):
        self.llm = llm

    async def route(self, text: str, history: list[dict]) -> RouteDecision:
        recent = [{"role": x["role"], "content": x["content"]} for x in history[-3:]]
        raw = await self.llm.generate(
            instructions=(
                "Выбери ровно одну цель: schedule, knowledge, lifestyle, clarify. "
                "При неоднозначности выбери clarify. Верни только JSON с полями "
                "target, reason, confidence (0..1). Не выполняй задачу."
            ),
            messages=[*recent, {"role": "user", "content": text}],
            temperature=0,
        )
        return RouteDecision.model_validate(json.loads(raw))


class Specialist:
    component: Component
    instructions: str

    def __init__(self, llm: AgentLLM, mcp, reminders: ReminderService | None = None):
        self.llm = llm
        self.mcp = mcp
        self.reminders = reminders

    async def run(
        self, request: AgentRequest, *, update_id: int | None
    ) -> AgentResult | PreparedAction:
        if self.mcp is None:
            raise AgentError(ErrorCode.MCP_UNAVAILABLE)
        gateway = ComponentGateway(self.mcp, self.component)
        catalog = [
            item
            for item in await self.mcp.list_tools()
            if item["name"] in TOOL_RIGHTS[self.component]
        ]
        if self.component == Component.KNOWLEDGE and not catalog:
            return AgentResult(
                status="not_found",
                message="Локальные материалы пока недоступны.",
                confidence=1,
                facts=EmptyFacts(),
                used_tools=(),
            )
        if self.component == Component.SCHEDULE and self.reminders:
            catalog = proposal_catalog(catalog)
        decision = Decision.model_validate(
            await self.llm.decide(
                instructions=self.instructions,
                messages=[{"role": "user", "content": request.text}],
                tools=catalog,
                exchanges=[],
                temperature=0,
                required=False,
            )
        )
        if decision.kind == "clarify":
            return AgentResult(
                status="needs_clarification",
                message=decision.text,
                confidence=1,
                facts=EmptyFacts(),
                used_tools=(),
            )
        if decision.kind != "tool":
            return AgentResult(
                status="not_found",
                message="Недостаточно проверенных данных.",
                confidence=1,
                facts=EmptyFacts(),
                used_tools=(),
            )
        if decision.name not in TOOL_RIGHTS[self.component]:
            raise AgentError(ErrorCode.UNKNOWN_TOOL)
        if decision.name not in {item["name"] for item in catalog}:
            raise AgentError(ErrorCode.UNKNOWN_TOOL)
        if decision.name == "add_reminder":
            if self.reminders is None or update_id is None:
                raise AgentError(ErrorCode.NOT_CONFIRMED)
            proposal = ReminderProposal.model_validate(decision.arguments)
            return await self.reminders.prepare(
                owner=request.actor_id,
                update_id=update_id,
                arguments=proposal,
            )
        raw = await gateway.call_tool(decision.name, decision.arguments)
        fact = (
            OUTPUT_MODELS[decision.name].model_validate(raw)
            if decision.name in OUTPUT_MODELS
            else None
        )
        if decision.name == "get_schedule":
            facts = ScheduleFacts(lessons=[lesson.title for lesson in fact.lessons])
        elif decision.name == "get_weather":
            facts = WeatherFacts(city=fact.city, temperature_c=fact.temperature_c)
        else:
            if not isinstance(raw, dict) or not isinstance(raw.get("results"), list):
                raise AgentError(ErrorCode.INVALID_RESULT)
            facts = KnowledgeFacts(sources=[item["source"] for item in raw["results"]])
        if isinstance(facts, KnowledgeFacts) and not facts.sources:
            return AgentResult(
                status="not_found",
                message="В локальных материалах ответа нет.",
                confidence=1,
                facts=facts,
                used_tools=(decision.name,),
            )
        answer = Decision.model_validate(
            await self.llm.decide(
                instructions=self.instructions
                + " Используй только проверенный результат инструмента.",
                messages=[{"role": "user", "content": request.text}],
                tools=[],
                exchanges=[ToolExchange(decision=decision, result=raw)],
                temperature=0,
                required=False,
            )
        )
        if answer.kind != "answer":
            raise AgentError(ErrorCode.INVALID_RESULT)
        if isinstance(facts, KnowledgeFacts):
            message = answer.text + "\nИсточники: " + ", ".join(facts.sources)
        elif isinstance(facts, WeatherFacts):
            message = answer.text + f"\nПогода: {facts.city}, {facts.temperature_c:g} °C."
        else:
            message = answer.text
        return AgentResult(
            status="success",
            message=message,
            confidence=1,
            facts=facts,
            used_tools=(decision.name,),
        )


class ScheduleAgent(Specialist):
    component = Component.SCHEDULE
    instructions = (
        "Расписание: get_schedule. Напоминание: только предложение add_reminder "
        "для подтверждения. Дату уточняй."
    )


class KnowledgeAgent(Specialist):
    component = Component.KNOWLEDGE
    instructions = (
        "Отвечай только по локальным материалам search_materials; указывай источники. "
        "Если их нет, не выдумывай ответ."
    )


class LifestyleAgent(Specialist):
    component = Component.LIFESTYLE
    instructions = (
        "Получай погоду только через get_weather; связывай совет с её проверенными значениями."
    )


class Supervisor:
    threshold = 0.65

    def __init__(
        self,
        router: Router,
        schedule: ScheduleAgent,
        knowledge: KnowledgeAgent,
        lifestyle: LifestyleAgent,
        clock: Clock,
    ):
        self.router = router
        self.specialists = {
            RouteTarget.SCHEDULE: schedule,
            RouteTarget.KNOWLEDGE: knowledge,
            RouteTarget.LIFESTYLE: lifestyle,
        }
        self.clock = clock

    async def answer(
        self,
        *,
        actor_id: int,
        text: str,
        history: list[dict],
        timezone_name: str,
        update_id: int | None = None,
    ) -> AgentResult | PreparedAction:
        request = build_request(
            actor_id=actor_id,
            text=text,
            intent="user_query",
            occurred_at=self.clock.now(),
            timezone_name=timezone_name,
        )
        try:
            route = await self.router.route(text, history)
        except (ValidationError, ValueError, TypeError):
            route = None
        if (
            route is None
            or route.target == RouteTarget.CLARIFY
            or route.confidence < self.threshold
        ):
            return AgentResult(
                status="needs_clarification",
                message=CLARIFY,
                confidence=1,
                facts=EmptyFacts(),
                used_tools=(),
            )
        specialist = self.specialists[route.target]
        try:
            result = await specialist.run(request, update_id=update_id)
            if isinstance(result, PreparedAction):
                return result
            return AgentResult.model_validate(result)
        except AgentError as exc:
            return AgentResult(
                status="failed",
                message=ERROR_MESSAGES.get(exc.code, "Запрос не выполнен."),
                confidence=1,
                facts=EmptyFacts(),
                used_tools=(),
                error_code=exc.code.value,
            )
        except (ValidationError, ValueError, TypeError, KeyError):
            return AgentResult(
                status="failed",
                message=ERROR_MESSAGES[ErrorCode.INVALID_RESULT],
                confidence=1,
                facts=EmptyFacts(),
                used_tools=(),
                error_code=ErrorCode.INVALID_RESULT.value,
            )
