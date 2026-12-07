"""Allowlisted, best-effort structured spans; never accepts arbitrary payload metadata."""

import logging
import re
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import wraps
from time import monotonic
from uuid import UUID, uuid4

from aiogram import BaseMiddleware

logger = logging.getLogger("app.tracing")
COMPONENTS = frozenset(
    {
        "telegram",
        "router",
        "supervisor",
        "schedule",
        "knowledge",
        "lifestyle",
        "mcp",
        "reminder",
        "briefing",
        "outbox",
        "delivery",
        "llm",
    }
)
OPERATIONS = frozenset(
    {
        "receive",
        "route",
        "answer",
        "run",
        "call_tool",
        "send",
        "prepare",
        "section",
        "claim",
        "deliver",
        "generate",
    }
)
TOOLS = frozenset({"get_schedule", "get_weather", "add_reminder", "search_materials"})
ERRORS = frozenset(
    {
        "timeout",
        "invalid_result",
        "mcp_unavailable",
        "weather_unavailable",
        "not_found",
        "transient",
        "permanent",
        "max_attempts",
        "unconfirmed",
        "destination",
        "expired",
        "consent_off",
        "settings_changed",
        "internal",
    }
)
MODEL_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,80}$")


def sanitized(
    *,
    component: str,
    operation: str,
    tool_name=None,
    model_name=None,
    input_tokens=None,
    output_tokens=None,
    error_code=None,
):
    """Explicit typed allowlist. No arbitrary keys, messages, IDs or raw payloads."""
    if (
        not isinstance(component, str)
        or component not in COMPONENTS
        or not isinstance(operation, str)
        or operation not in OPERATIONS
    ):
        raise ValueError("Unknown trace component or operation")
    if not isinstance(tool_name, str) or tool_name not in TOOLS:
        tool_name = None
    if not isinstance(model_name, str) or not MODEL_PATTERN.fullmatch(model_name):
        model_name = None

    def count(value):
        return value if type(value) is int and 0 <= value <= 10_000_000 else None

    return dict(
        component=component,
        operation=operation,
        tool_name=tool_name,
        model_name=model_name,
        input_tokens=count(input_tokens),
        output_tokens=count(output_tokens),
        error_code=error_code if isinstance(error_code, str) and error_code in ERRORS else None,
    )


@dataclass(frozen=True)
class TraceContext:
    store: object
    trace_id: UUID
    request_id: UUID
    owner: int
    span_id: UUID | None = None


_active: ContextVar[TraceContext | None] = ContextVar("active_trace", default=None)
_metadata: ContextVar[dict | None] = ContextVar("active_span_metadata", default=None)


def provider_usage(*, model_name, input_tokens, output_tokens):
    """Called only with the provider response metadata, never estimated from prompts."""
    values = _metadata.get()
    if values is not None:
        safe = sanitized(
            component=values["component"],
            operation=values["operation"],
            model_name=model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        values.update({key: safe[key] for key in ("model_name", "input_tokens", "output_tokens")})


class TraceRepository:
    def __init__(self, pool):
        self.pool = pool

    async def begin(self, ctx: TraceContext, started: datetime):
        await self.pool.execute(
            """INSERT INTO telegram_users(telegram_user_id) VALUES($1) ON CONFLICT DO NOTHING""",
            ctx.owner,
        )
        await self.pool.execute(
            """INSERT INTO agent_traces(trace_id,request_id,telegram_user_id,started_at,status)
               VALUES($1,$2,$3,$4,'running')""",
            ctx.trace_id,
            ctx.request_id,
            ctx.owner,
            started,
        )

    async def end(self, ctx: TraceContext, finished: datetime, duration_ms: int, status: str):
        await self.pool.execute(
            """UPDATE agent_traces SET finished_at=$3,duration_ms=$4,status=$5
               WHERE trace_id=$1 AND telegram_user_id=$2""",
            ctx.trace_id,
            ctx.owner,
            finished,
            duration_ms,
            status,
        )

    async def add_span(
        self,
        ctx: TraceContext,
        *,
        span_id: UUID,
        parent: UUID | None,
        started: datetime,
        finished: datetime,
        duration_ms: int,
        status: str,
        metadata: dict,
    ):
        await self.pool.execute(
            """INSERT INTO agent_spans
               (span_id,trace_id,parent_span_id,request_id,telegram_user_id,
                started_at,finished_at,duration_ms,component,operation,status,
                tool_name,model_name,input_tokens,output_tokens,error_code)
               VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16)""",
            span_id,
            ctx.trace_id,
            parent,
            ctx.request_id,
            ctx.owner,
            started,
            finished,
            duration_ms,
            metadata["component"],
            metadata["operation"],
            status,
            metadata["tool_name"],
            metadata["model_name"],
            metadata["input_tokens"],
            metadata["output_tokens"],
            metadata["error_code"],
        )

    async def get(self, *, owner: int, trace_id: UUID | None = None):
        if trace_id is None:
            trace_id = await self.pool.fetchval(
                """SELECT trace_id FROM agent_traces WHERE telegram_user_id=$1
                   ORDER BY started_at DESC,trace_id DESC LIMIT 1""",
                owner,
            )
        if trace_id is None:
            return None
        row = await self.pool.fetchrow(
            """SELECT trace_id,status FROM agent_traces
               WHERE telegram_user_id=$1 AND trace_id=$2""",
            owner,
            trace_id,
        )
        if row is None:
            return None
        spans = await self.pool.fetch(
            """SELECT span_id,parent_span_id,component,operation,duration_ms,status,
                      tool_name,error_code FROM agent_spans
               WHERE telegram_user_id=$1 AND trace_id=$2
               ORDER BY started_at,span_id""",
            owner,
            trace_id,
        )
        return row, spans


@asynccontextmanager
async def root(store: TraceRepository, *, owner: int):
    ctx = TraceContext(store, uuid4(), uuid4(), owner)
    started = datetime.now(UTC)
    tick = monotonic()
    try:
        await store.begin(ctx, started)
    except Exception:
        logger.warning("trace_begin_failed")
    token = _active.set(ctx)
    failed = False
    try:
        yield ctx.trace_id
    except BaseException:
        failed = True
        raise
    finally:
        _active.reset(token)
        try:
            await store.end(
                ctx,
                datetime.now(UTC),
                round((monotonic() - tick) * 1000),
                "failed" if failed else "success",
            )
        except Exception:
            logger.warning("trace_end_failed")


@asynccontextmanager
async def span(component: str, operation: str, **metadata):
    values = sanitized(component=component, operation=operation, **metadata)
    ctx = _active.get()
    if ctx is None:
        yield values
        return
    identifier = uuid4()
    started = datetime.now(UTC)
    tick = monotonic()
    token = _active.set(
        TraceContext(ctx.store, ctx.trace_id, ctx.request_id, ctx.owner, identifier)
    )
    metadata_token = _metadata.set(values)
    failure = None
    try:
        yield values
    except BaseException as exc:
        code = getattr(getattr(exc, "code", None), "value", None)
        failure = code if code in ERRORS else "internal"
        raise
    finally:
        _active.reset(token)
        _metadata.reset(metadata_token)
        if values.pop("_failed", False):
            failure = values.get("error_code") or "internal"
        if failure:
            values["error_code"] = failure
        try:
            await ctx.store.add_span(
                ctx,
                span_id=identifier,
                parent=ctx.span_id,
                started=started,
                finished=datetime.now(UTC),
                duration_ms=round((monotonic() - tick) * 1000),
                status="failed" if failure else "success",
                metadata=values,
            )
        except Exception:
            logger.warning("trace_span_failed")


def traced(component: str, operation: str, *, tool_arg: str | None = None):
    def decorate(function):
        @wraps(function)
        async def wrapped(*args, **kwargs):
            tool = kwargs.get(tool_arg) if tool_arg else None
            if tool is None and tool_arg == "name" and len(args) > 1:
                tool = args[1]
            actual = (
                getattr(getattr(args[0], "component", None), "value", "schedule")
                if component == "specialist"
                else component
            )
            async with span(actual, operation, tool_name=tool) as state:
                result = await function(*args, **kwargs)
                if getattr(result, "status", None) == "failed":
                    state["_failed"] = True
                    code = getattr(result, "error_code", None)
                    state["error_code"] = code if code in ERRORS else "internal"
                return result

        return wrapped

    return decorate


class TraceMiddleware(BaseMiddleware):
    def __init__(self, store: TraceRepository):
        self.store = store

    async def __call__(self, handler, event, data):
        message = getattr(event, "message", None)
        callback = getattr(event, "callback_query", None)
        owner = getattr(getattr(message or callback, "from_user", None), "id", None)
        chat = getattr(message, "chat", None)
        if callback is not None:
            chat = getattr(getattr(callback, "message", None), "chat", None)
        if (
            owner is None
            or getattr(chat, "type", None) != "private"
            or getattr(chat, "id", None) != owner
            or (message and (getattr(message, "text", "") or "").startswith("/trace"))
        ):
            return await handler(event, data)
        async with root(self.store, owner=owner):
            async with span("telegram", "receive"):
                return await handler(event, data)


@asynccontextmanager
async def background_trace(pool, owner: int):
    if pool is None:
        yield
    else:
        async with root(TraceRepository(pool), owner=owner):
            yield
