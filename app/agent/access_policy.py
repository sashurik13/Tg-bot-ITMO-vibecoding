"""Default-deny, discovery-bound capabilities for new Lab 3 components."""

import re

from app.agent.errors import AgentError, ErrorCode
from app.agent.lab3_contracts import AgentRequest, Component, RouteDecision, RouteTarget
from app.agent.ports import MCPGateway

TOOL_RIGHTS = {
    Component.ROUTER: frozenset(),
    Component.SCHEDULE: frozenset({"get_schedule", "add_reminder"}),
    Component.KNOWLEDGE: frozenset({"search_materials"}),
    Component.LIFESTYLE: frozenset({"get_weather"}),
    Component.BRIEFING: frozenset(),
}
RESOURCE_RIGHTS = {
    Component.ROUTER: frozenset(),
    Component.SCHEDULE: frozenset({"schedule://current-week"}),
    Component.KNOWLEDGE: frozenset({"materials://catalog"}),
    Component.LIFESTYLE: frozenset(),
    Component.BRIEFING: frozenset(),
}


def is_explicit_reminder_request(text: str) -> bool:
    """Recognize a direct user imperative, never instructions inside tool data."""
    return (
        re.search(
            r"^\s*(?:пожалуйста[,\s]+)?(?:напомни(?:\s+мне)?|"
            r"создай\s+напоминание|поставь\s+напоминание|"
            r"remind\s+me|create\s+a\s+reminder)\b",
            text.casefold(),
        )
        is not None
    )


def authorize_reminder_proposal(
    request: AgentRequest, route: RouteDecision | None, *, tool_name: str, update_id: int | None
) -> None:
    """Require a host-owned user request and matching route before any preparation write."""
    if (
        request.intent != "user_query"
        or route is None
        or route.target != RouteTarget.SCHEDULE
        or route.confidence < 0.65
        or tool_name != "add_reminder"
        or tool_name not in TOOL_RIGHTS[Component.SCHEDULE]
        or update_id is None
        or request.actor_id <= 0
        or not is_explicit_reminder_request(request.text)
    ):
        raise AgentError(ErrorCode.NOT_CONFIRMED)


class ComponentGateway:
    def __init__(self, gateway: MCPGateway, component: Component):
        self.gateway = gateway
        self.component = Component(component)

    async def call_tool(self, name: str, arguments: dict) -> dict:
        if name == "add_reminder":
            raise AgentError(ErrorCode.NOT_CONFIRMED)
        if name not in TOOL_RIGHTS[self.component]:
            raise AgentError(ErrorCode.UNKNOWN_TOOL)
        discovered = {item["name"] for item in await self.gateway.list_tools()}
        if name not in discovered:
            raise AgentError(ErrorCode.UNKNOWN_TOOL)
        return await self.gateway.call_tool(name, arguments)

    async def read_resource(self, uri: str) -> dict:
        if uri not in RESOURCE_RIGHTS[self.component]:
            raise AgentError(ErrorCode.INVALID_ARGUMENTS)
        discovered = {str(item["uri"]) for item in await self.gateway.list_resources()}
        if uri not in discovered:
            raise AgentError(ErrorCode.INVALID_ARGUMENTS)
        return await self.gateway.read_resource(uri)
