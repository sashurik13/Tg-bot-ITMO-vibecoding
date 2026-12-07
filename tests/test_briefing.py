from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.agent.briefing import (
    BriefingJob,
    BriefingPreferences,
    BriefingReads,
    BriefingService,
    BriefingWorker,
    eligible_date,
)
from app.agent.mcp_contracts import CityChoice


class Clock:
    def __init__(self, value):
        self.value = value

    def now(self):
        return self.value


async def test_city_requires_separate_confirmation_and_trusted_chat():
    choice = CityChoice(
        city="Moscow", country="Russia", region="Moscow", latitude=55.75, longitude=37.62
    )
    identifier = uuid4()
    repository = SimpleNamespace(
        propose_city=AsyncMock(return_value=identifier),
        city_proposal=AsyncMock(return_value={"query": "Moscow, Russia"}),
        confirm_city=AsyncMock(return_value=True),
        set_preferences=AsyncMock(),
    )
    weather = SimpleNamespace(resolve=AsyncMock(return_value=choice))
    preferences = BriefingPreferences(repository, weather)
    assert await preferences.city(42, 42, "Moscow, Russia") == (identifier, choice)
    repository.confirm_city.assert_not_awaited()
    assert not await preferences.confirm_city(42, 99, identifier)
    assert await preferences.confirm_city(42, 42, identifier)
    assert repository.confirm_city.await_args.kwargs["owner"] == 42
    assert repository.confirm_city.await_args.kwargs["choice"] == choice
    repository.set_preferences.assert_not_awaited()


@pytest.mark.parametrize("zone,hour", [("Europe/Moscow", 5), ("UTC", 8), ("Asia/Tokyo", 23)])
def test_local_eight(zone, hour):
    now = datetime(2026, 11, 20 if hour == 23 else 21, hour, tzinfo=UTC)
    assert eligible_date(now, zone) == date(2026, 11, 21)


@pytest.mark.parametrize("minute,eligible", [(0, True), (60, True), (61, False), (-1, False)])
def test_window(minute, eligible):
    now = datetime(2026, 11, 21, 8, tzinfo=UTC) + timedelta(minutes=minute)
    assert (eligible_date(now, "UTC") is not None) is eligible


@pytest.fixture
def rig():
    clock = Clock(datetime(2026, 11, 21, 8, tzinfo=UTC))
    job = BriefingJob(uuid4(), 42, 42, date(2026, 11, 21), "UTC", "Moscow, Russia", 1)
    repo = SimpleNamespace(
        prepare=AsyncMock(return_value=1),
        claim=AsyncMock(return_value=job),
        current=AsyncMock(return_value=True),
        reminders=AsyncMock(return_value=[]),
        finish=AsyncMock(),
    )
    schedule = SimpleNamespace(for_date=AsyncMock(return_value=SimpleNamespace(lessons=[])))
    weather = SimpleNamespace(current=AsyncMock(return_value=SimpleNamespace(temperature_c=4)))
    service = BriefingService(repo, schedule, weather, clock)
    telegram = SimpleNamespace(send_message=AsyncMock())
    worker = BriefingWorker(repo, service, telegram, clock)
    return clock, job, repo, schedule, weather, telegram, worker


async def test_partial_empty_and_error(rig):
    _, _, repo, schedule, weather, telegram, worker = rig
    weather.current.side_effect = OSError("synthetic")
    await worker.run_once()
    body = telegram.send_message.await_args.kwargs["text"]
    assert "Занятия: данных нет" in body
    assert "Напоминания: данных нет" in body
    assert "Погода: ошибка получения/timeout" in body
    assert "document_id:" in body and "Подготовлено:" in body
    assert repo.finish.await_args.args[1] == "sent"
    schedule.for_date.assert_awaited_once()


async def test_consent_off_before_send(rig):
    _, _, repo, _, _, telegram, worker = rig
    repo.current.return_value = False
    await worker.run_once()
    telegram.send_message.assert_not_awaited()
    assert repo.finish.await_args.args[1] == "failed"


async def test_restart_after_window_is_missed(rig):
    clock, _, repo, _, _, telegram, worker = rig
    clock.value += timedelta(minutes=61)
    await worker.run_once()
    telegram.send_message.assert_not_awaited()
    assert repo.finish.await_args.args[1] == "missed"


async def test_no_write_tool_exposed(rig):
    _, _, _, _, _, _, worker = rig
    assert not hasattr(worker.service, "add_reminder")
    assert not hasattr(worker.service, "set_preferences")
    reads = BriefingReads(SimpleNamespace(reminders=AsyncMock(return_value=[])))
    assert not hasattr(reads, "set_preferences")
    assert not hasattr(reads, "add_reminder")


async def test_specialist_timeout_does_not_hide_other_sections(rig):
    _, _, _, schedule, weather, telegram, worker = rig
    schedule.for_date.side_effect = TimeoutError()
    await worker.run_once()
    body = telegram.send_message.await_args.kwargs["text"]
    assert "Занятия: ошибка получения/timeout" in body
    assert "Напоминания: данных нет" in body
    assert "Погода (Moscow, Russia): 4 °C" in body
