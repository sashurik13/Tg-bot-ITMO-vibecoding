from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from aiogram.filters import CommandObject

from app.agent.tracing import TraceRepository, root, sanitized, span
from app.handlers.traces import NOT_FOUND, show_trace


class Store:
    def __init__(self):
        self.spans = []
        self.begin = AsyncMock()
        self.end = AsyncMock()

    async def add_span(self, ctx, **values):
        self.spans.append((ctx, values))


async def test_parent_child_and_failed_specialist():
    store = Store()
    async with root(store, owner=42):
        async with span("telegram", "receive"):
            async with span("router", "route"):
                pass
            with pytest.raises(ValueError):
                async with span("schedule", "run"):
                    raise ValueError("secret prompt and private message")
            async with span("mcp", "call_tool", tool_name="get_schedule"):
                pass
            async with span("telegram", "send"):
                pass
    assert len(store.spans) == 5
    by_component = {entry[1]["metadata"]["component"]: entry[1] for entry in store.spans}
    assert by_component["router"]["parent"] == by_component["telegram"]["span_id"]
    assert by_component["schedule"]["status"] == "failed"
    assert by_component["mcp"]["metadata"]["tool_name"] == "get_schedule"
    assert "secret" not in repr(store.spans)


async def test_invalid_router_response_has_specific_safe_trace_error():
    from app.agent.errors import AgentError
    from app.agent.supervisor import Router

    store = Store()
    router = Router(SimpleNamespace(generate=AsyncMock(return_value="private-invalid-json")))
    async with root(store, owner=42):
        with pytest.raises(AgentError):
            await router.route("private-user-text", [])
    recorded = store.spans[0][1]
    assert recorded["status"] == "failed"
    assert recorded["metadata"]["error_code"] == "invalid_result"
    assert "private" not in repr(store.spans)


def test_allowlist_rejects_sensitive_payloads():
    safe = sanitized(
        component="mcp",
        operation="call_tool",
        tool_name="not_allowed",
        model_name="api-key:secret",
        input_tokens="42",
        output_tokens=-1,
        error_code="private message",
    )
    assert safe["tool_name"] is None and safe["model_name"] is None
    assert safe["input_tokens"] is None and safe["output_tokens"] is None
    assert safe["error_code"] is None
    for key in (
        "prompt",
        "message",
        "document_text",
        "destination_chat_id",
        "actor_id",
        "chain_of_thought",
        "api_token",
        "raw_payload",
    ):
        with pytest.raises(TypeError):
            sanitized(component="mcp", operation="call_tool", **{key: "secret"})


async def test_foreign_and_invalid_trace_same_reply(monkeypatch):
    import app.handlers.traces as module

    sent = AsyncMock()
    monkeypatch.setattr(module, "send_text", sent)
    message = SimpleNamespace(from_user=SimpleNamespace(id=42), chat=SimpleNamespace(id=42))
    store = SimpleNamespace(get=AsyncMock(return_value=None))
    await show_trace(message, CommandObject(prefix="/", command="trace", args=str(uuid4())), store)
    await show_trace(message, CommandObject(prefix="/", command="trace", args="bad-id"), store)
    assert sent.await_args_list[0].args[1] == sent.await_args_list[1].args[1] == NOT_FOUND
    store.get.assert_awaited_once()


async def test_repository_owner_scope():
    identifier = uuid4()
    pool = SimpleNamespace(fetchrow=AsyncMock(return_value=None), fetch=AsyncMock())
    assert await TraceRepository(pool).get(owner=42, trace_id=identifier) is None
    assert pool.fetchrow.await_args.args[1:] == (42, identifier)
    pool.fetch.assert_not_awaited()
