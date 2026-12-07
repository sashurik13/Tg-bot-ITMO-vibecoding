"""Persistent reminder outbox. One attempt is claimed transactionally before any I/O."""

import asyncio
import logging
from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID

from aiogram.exceptions import TelegramAPIError, TelegramBadRequest, TelegramForbiddenError

from app.agent.clock import Clock, utc
from app.agent.tracing import background_trace, span, traced

logger = logging.getLogger("app.agent.delivery")
WINDOW = timedelta(minutes=15)
LEASE = timedelta(seconds=90)
BACKOFF = (timedelta(seconds=30), timedelta(minutes=2))


@dataclass(frozen=True, repr=False)
class Delivery:
    event_id: UUID
    owner: int
    destination: int
    text: str
    remind_at: object
    attempts: int
    confirmed: bool


class DeliveryRepository:
    def __init__(self, pool, clock: Clock):
        self.pool, self.clock = pool, clock

    async def prepare(self) -> int:
        """Stable event ID is reminder ID; the unique constraint resolves racing prepares."""
        now = utc(self.clock.now())
        result = await self.pool.execute(
            """INSERT INTO reminder_delivery_jobs
               (event_id, reminder_id, telegram_user_id, destination_chat_id,
                next_attempt_at, created_at)
               SELECT r.id, r.id, r.telegram_user_id, r.telegram_user_id,
                      r.remind_at, $1
               FROM reminders r JOIN prepared_actions a
                 ON a.id = r.action_id AND a.telegram_user_id = r.telegram_user_id
               WHERE a.state = 'executed'
               ON CONFLICT DO NOTHING""",
            now,
        )
        return int(result.split()[-1])

    async def claim(self) -> Delivery | None:
        now = utc(self.clock.now())
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute(
                """UPDATE reminder_delivery_jobs SET status='failed',
                   lease_until=NULL, error_code='max_attempts'
                   WHERE status='processing' AND attempts=3 AND lease_until <= $1""",
                now,
            )
            row = await connection.fetchrow(
                """SELECT j.event_id, j.telegram_user_id AS owner,
                          j.destination_chat_id AS destination, j.attempts,
                          r.text, r.remind_at, a.state = 'executed' AS confirmed
                   FROM reminder_delivery_jobs j
                   JOIN reminders r ON r.id = j.reminder_id
                     AND r.telegram_user_id = j.telegram_user_id
                   JOIN prepared_actions a ON a.id = r.action_id
                     AND a.telegram_user_id = j.telegram_user_id
                   WHERE j.attempts < 3 AND
                     ((j.status IN ('pending', 'retry') AND j.next_attempt_at <= $1)
                       OR (j.status = 'processing' AND j.lease_until <= $1))
                   ORDER BY j.next_attempt_at, j.event_id
                   FOR UPDATE OF j SKIP LOCKED LIMIT 1""",
                now,
            )
            if row is None:
                return None
            await connection.execute(
                """UPDATE reminder_delivery_jobs SET status='processing',
                   attempts=attempts+1, started_at=$2, lease_until=$3, error_code=NULL
                   WHERE event_id=$1""",
                row["event_id"],
                now,
                now + LEASE,
            )
            return Delivery(
                row["event_id"],
                row["owner"],
                row["destination"],
                row["text"],
                row["remind_at"],
                row["attempts"] + 1,
                row["confirmed"],
            )

    async def current(self, job: Delivery) -> bool:
        return bool(
            await self.pool.fetchval(
                """SELECT a.state = 'executed' AND j.destination_chat_id = j.telegram_user_id
                      AND r.telegram_user_id = j.telegram_user_id
               FROM reminder_delivery_jobs j
               JOIN reminders r ON r.id=j.reminder_id AND r.telegram_user_id=j.telegram_user_id
               JOIN prepared_actions a ON a.id=r.action_id AND a.telegram_user_id=j.telegram_user_id
               WHERE j.event_id=$1 AND j.telegram_user_id=$2
                 AND j.destination_chat_id=$3 AND j.status='processing'""",
                job.event_id,
                job.owner,
                job.destination,
            )
        )

    async def finish(self, job: Delivery, status: str, error_code: str | None = None) -> None:
        now = utc(self.clock.now())
        next_at = (
            now + BACKOFF[min(job.attempts - 1, len(BACKOFF) - 1)] if status == "retry" else now
        )
        await self.pool.execute(
            """UPDATE reminder_delivery_jobs SET status=$4, error_code=$5,
               lease_until=NULL, next_attempt_at=$6,
               sent_at=CASE WHEN $4='sent' THEN $7 ELSE sent_at END
               WHERE event_id=$1 AND telegram_user_id=$2 AND destination_chat_id=$3
                 AND status='processing' AND attempts=$8""",
            job.event_id,
            job.owner,
            job.destination,
            status,
            error_code,
            next_at,
            now,
            job.attempts,
        )


class DeliveryWorker:
    def __init__(self, repository: DeliveryRepository, telegram, clock: Clock):
        self.repository, self.telegram, self.clock = repository, telegram, clock

    async def run_once(self) -> bool:
        await self.repository.prepare()
        job = await self.repository.claim()
        if job is None:
            return False
        async with background_trace(getattr(self.repository, "pool", None), job.owner):
            async with span("outbox", "claim"):
                pass
            return await self._deliver(job)

    @traced("delivery", "deliver")
    async def _deliver(self, job: Delivery) -> bool:
        if (
            job.destination != job.owner
            or not job.confirmed
            or not await self.repository.current(job)
        ):
            await self.repository.finish(
                job, "failed", "destination" if job.destination != job.owner else "unconfirmed"
            )
            return True
        if job.attempts > 3:
            await self.repository.finish(job, "failed", "max_attempts")
            return True
        delay = utc(self.clock.now()) - utc(job.remind_at)
        if delay > WINDOW:
            await self.repository.finish(job, "missed", "expired")
            return True
        body = f"Напоминание: {job.text}"
        if delay > timedelta(0):
            body = f"Напоминание (доставлено с задержкой): {job.text}"
        try:
            await self.telegram.send_message(chat_id=job.destination, text=body, parse_mode=None)
        except (TelegramForbiddenError, TelegramBadRequest):
            await self.repository.finish(job, "failed", "permanent")
        except (TelegramAPIError, TimeoutError, OSError):
            exhausted = job.attempts >= 3
            await self.repository.finish(
                job,
                "failed" if exhausted else "retry",
                "max_attempts" if exhausted else "transient",
            )
        else:
            await self.repository.finish(job, "sent")
        return True

    async def run(self) -> None:
        while True:
            try:
                handled = await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("delivery_cycle_failed error_type=%s", type(exc).__name__)
                handled = False
            if not handled:
                await asyncio.sleep(5)
