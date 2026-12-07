from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from aiogram.types import Message

from app.agent.decisions import Decision
from app.agent.models import PreparedAction, ReminderArgs, ScheduleArgs
from app.agent.reminders import ReminderService
from app.agent.supervisor import KnowledgeAgent, LifestyleAgent, Router, ScheduleAgent, Supervisor
from app.handlers import study

TEXT = "Напомни мне 2026-12-06 в 23:00 проверить бота"


@asynccontextmanager
async def update_lock(**kwargs):
    yield


@pytest.fixture
def assistant():
    now = datetime(2026, 12, 6, 12, tzinfo=UTC)
    clock = Mock(now=lambda: now)

    async def prepare(**kwargs):
        args = kwargs["args"]
        return PreparedAction(
            id=uuid4(),
            state="pending",
            text=args.text,
            remind_at=args.remind_at,
            timezone="Europe/Moscow",
            expires_at=now + timedelta(minutes=5),
            fingerprint="a" * 64,
        )

    repo = Mock(
        prepare=AsyncMock(side_effect=prepare),
        get_timezone=AsyncMock(return_value="Europe/Moscow"),
        update_lock=update_lock,
        replay_message=AsyncMock(return_value=(False, None)),
        finish_message=AsyncMock(),
        confirm=AsyncMock(),
    )
    mcp = Mock(
        list_tools=AsyncMock(
            return_value=[
                {"name": name, "inputSchema": model.model_json_schema()}
                for name, model in (("get_schedule", ScheduleArgs), ("add_reminder", ReminderArgs))
            ]
        ),
        call_tool=AsyncMock(),
        call_confirmed_reminder=AsyncMock(),
    )
    reminders = ReminderService(repo, mcp, None, clock)
    llm = Mock(
        generate=AsyncMock(side_effect=AssertionError("Explicit request must route to schedule")),
        decide=AsyncMock(
            return_value=Decision(
                kind="tool",
                name="add_reminder",
                call_id="synthetic",
                arguments={"text": "проверить бота", "local_time": "2026-12-06T23:00"},
            )
        ),
    )
    supervisor = Supervisor(
        Router(llm),
        ScheduleAgent(llm, mcp, reminders),
        KnowledgeAgent(llm, mcp),
        LifestyleAgent(llm, mcp),
        clock,
    )
    return SimpleNamespace(
        repo=repo,
        mcp=mcp,
        llm=llm,
        reminders=reminders,
        supervisor=supervisor,
    )


@pytest.mark.parametrize("tomorrow", [False, True])
async def test_original_request_reaches_prepare_and_shows_confirmation_buttons(
    assistant, monkeypatch, tomorrow
):
    a = assistant
    text = "Напомни мне завтра в 09:00 проверить бота" if tomorrow else TEXT
    if tomorrow:
        a.llm.decide.return_value = Decision(
            kind="tool",
            name="add_reminder",
            call_id="synthetic",
            arguments={"text": "проверить бота", "local_time": "2026-12-07T09:00"},
        )
    message = Mock(spec=Message)
    message.from_user = SimpleNamespace(id=42)
    message.chat = SimpleNamespace(id=42, type="private")
    message.text = text
    message.answer = AsyncMock()
    message.bot = Mock(send_chat_action=AsyncMock())
    monkeypatch.setattr(study, "get_mode", AsyncMock(return_value="assistant"))
    monkeypatch.setattr(study, "get_temperature", AsyncMock(return_value=0.3))
    monkeypatch.setattr(study, "save_message", AsyncMock())
    monkeypatch.setattr(
        study,
        "get_recent_messages",
        AsyncMock(
            return_value=[
                {"role": "user", "content": text},
            ]
        ),
    )
    await study.answer_study(
        message,
        a.llm,
        Mock(),
        agent=a,
        event_update=SimpleNamespace(update_id=123),
    )
    prepared = a.repo.prepare.await_args.kwargs
    assert prepared["owner"] == 42 and prepared["update_id"] == 123
    assert prepared["args"].text == "проверить бота"
    expected = (
        datetime(2026, 12, 7, 6, tzinfo=UTC) if tomorrow else datetime(2026, 12, 6, 20, tzinfo=UTC)
    )
    assert prepared["args"].remind_at == expected
    assert "2026-12-06T15:00:00+03:00" in a.llm.decide.await_args.kwargs["instructions"]
    assert prepared["expected_timezone"] == "Europe/Moscow"
    sent = message.answer.await_args
    assert "Пока напоминание не создано" in sent.args[0]
    buttons = sent.kwargs["reply_markup"].inline_keyboard[0]
    assert [b.text for b in buttons] == ["Подтвердить", "Отменить"]
    assert buttons[0].callback_data.startswith("rem:c:")
    a.repo.confirm.assert_not_awaited()
    a.mcp.call_tool.assert_not_awaited()
    a.mcp.call_confirmed_reminder.assert_not_awaited()
    a.repo.finish_message.assert_awaited_once_with(owner=42, update_id=123)


async def test_ambiguous_reminder_requests_details_without_preparation(assistant):
    a = assistant
    a.llm.decide.return_value = Decision(kind="answer", text="Когда напомнить?")
    result = await a.supervisor.answer(
        actor_id=42,
        text="Напомни мне потом",
        history=[],
        timezone_name="Europe/Moscow",
        update_id=124,
    )
    assert result.status == "needs_clarification"
    a.repo.prepare.assert_not_awaited()
    a.mcp.call_tool.assert_not_awaited()
    a.mcp.call_confirmed_reminder.assert_not_awaited()


async def test_general_ambiguity_still_uses_router_and_clarifies(assistant):
    a = assistant
    a.llm.generate.side_effect = None
    a.llm.generate.return_value = '{"target":"clarify","reason":"ambiguous","confidence":0.9}'
    result = await a.supervisor.answer(
        actor_id=42,
        text="Помоги с этим",
        history=[],
        timezone_name="Europe/Moscow",
        update_id=125,
    )
    assert result.status == "needs_clarification"
    a.llm.decide.assert_not_awaited()
    a.repo.prepare.assert_not_awaited()
