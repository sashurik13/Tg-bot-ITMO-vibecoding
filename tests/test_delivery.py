from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from aiogram.exceptions import TelegramBadRequest, TelegramNetworkError

from app.agent.delivery import Delivery, DeliveryWorker


class Clock:
    def __init__(self):
        self.value = datetime(2026, 11, 21, 12, tzinfo=UTC)

    def now(self):
        return self.value


@pytest.fixture
def rig():
    clock = Clock()
    job = Delivery(uuid4(), 42, 42, "Synthetic task", clock.now(), 1, True)
    repo = SimpleNamespace(
        prepare=AsyncMock(return_value=1),
        claim=AsyncMock(return_value=job),
        current=AsyncMock(return_value=True),
        finish=AsyncMock(),
    )
    telegram = SimpleNamespace(send_message=AsyncMock())
    return clock, job, repo, telegram, DeliveryWorker(repo, telegram, clock)


@pytest.mark.parametrize(
    "minutes,status,send", [(0, "sent", True), (15, "sent", True), (16, "missed", False)]
)
async def test_due_boundary_and_missed(rig, minutes, status, send):
    clock, job, repo, telegram, worker = rig
    clock.value += timedelta(minutes=minutes)
    assert await worker.run_once()
    assert repo.finish.await_args.args[1] == status
    assert telegram.send_message.await_count == int(send)
    if minutes == 15:
        assert "задержкой" in telegram.send_message.await_args.kwargs["text"]


async def test_future_is_not_claimed(rig):
    _, _, repo, telegram, worker = rig
    repo.claim.return_value = None
    assert not await worker.run_once()
    telegram.send_message.assert_not_awaited()


@pytest.mark.parametrize(
    "failure,attempts,status,code",
    [
        ("transient", 1, "retry", "transient"),
        ("transient", 3, "failed", "max_attempts"),
        ("permanent", 1, "failed", "permanent"),
    ],
)
async def test_errors(rig, failure, attempts, status, code):
    _, job, repo, telegram, worker = rig
    repo.claim.return_value = Delivery(
        job.event_id, 42, 42, job.text, job.remind_at, attempts, True
    )
    method = SimpleNamespace()  # aiogram exceptions require a method object
    telegram.send_message.side_effect = (
        TelegramBadRequest(method, "synthetic")
        if failure == "permanent"
        else TelegramNetworkError(method, "synthetic")
    )
    await worker.run_once()
    assert repo.finish.await_args.args[1:] == (status, code)


@pytest.mark.parametrize(
    "confirmed,destination,current,code",
    [
        (False, 42, True, "unconfirmed"),
        (True, 99, True, "destination"),
        (True, 42, False, "unconfirmed"),
    ],
)
async def test_authorization(rig, confirmed, destination, current, code):
    _, job, repo, telegram, worker = rig
    repo.claim.return_value = Delivery(
        job.event_id, 42, destination, job.text, job.remind_at, 1, confirmed
    )
    repo.current.return_value = current
    await worker.run_once()
    assert repo.finish.await_args.args[1:] == ("failed", code)
    telegram.send_message.assert_not_awaited()


async def test_recovery_after_restart(rig):
    clock, job, repo, telegram, _ = rig
    repo.claim.return_value = Delivery(job.event_id, 42, 42, job.text, job.remind_at, 2, True)
    restarted = DeliveryWorker(repo, telegram, clock)
    await restarted.run_once()
    assert repo.finish.await_args.args[1] == "sent"
