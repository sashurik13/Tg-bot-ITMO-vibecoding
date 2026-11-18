"""Default-deny, discovery-bound capabilities for new Lab 3 components."""

from app.agent.errors import AgentError, ErrorCode
from app.agent.lab3_contracts import Component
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


class ComponentGateway:
    def __init__(self, gateway: MCPGateway, component: Component):
        self.gateway = gateway
        self.component = Component(component)

    async def call_tool(self, name: str, arguments: dict) -> dict:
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
