"""Read-only daily briefing composition and persistent outbox delivery."""

import asyncio
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from uuid import UUID, uuid4

from aiogram.exceptions import TelegramAPIError, TelegramBadRequest, TelegramForbiddenError

from app.agent.clock import Clock, timezone, utc
from app.agent.delivery import BACKOFF, LEASE
from app.agent.materials import catalog
from app.agent.mcp_contracts import CityChoice
from app.agent.models import ScheduleArgs
from app.agent.tracing import background_trace, span, traced

WINDOW = timedelta(minutes=60)


def eligible_date(now: datetime, zone: str):
    """Only today's 08:00–09:00 local window; never replay older local dates."""
    local = utc(now).astimezone(timezone(zone))
    if time(8) <= local.time().replace(tzinfo=None) <= time(9):
        return local.date()
    return None


@dataclass(frozen=True, repr=False)
class BriefingJob:
    event_id: object
    owner: int
    destination: int
    local_date: object
    zone: str
    city: str
    attempts: int


class BriefingRepository:
    def __init__(self, pool, clock: Clock):
        self.pool, self.clock = pool, clock

    async def set_preferences(
        self,
        *,
        owner: int,
        consent: bool | None = None,
        city: str | None = None,
        private_chat_id: int,
    ) -> None:
        if owner != private_chat_id:
            raise ValueError("Private chat required")
        if city is not None and (not city.strip() or len(city.strip()) > 100):
            raise ValueError("Invalid city")
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute(
                """INSERT INTO telegram_users(telegram_user_id,private_destination_chat_id)
                   VALUES($1,$1) ON CONFLICT(telegram_user_id) DO UPDATE
                   SET private_destination_chat_id=$1""",
                owner,
            )
            await connection.execute(
                """INSERT INTO user_settings(telegram_user_id,briefing_consent,briefing_city)
                   VALUES($1,COALESCE($2,false),$3)
                   ON CONFLICT(telegram_user_id) DO UPDATE SET
                   briefing_consent=COALESCE($2,user_settings.briefing_consent),
                   briefing_city=COALESCE($3,user_settings.briefing_city)""",
                owner,
                consent,
                city.strip() if city else None,
            )

    async def enable(self, owner: int, chat: int) -> bool:
        if owner != chat:
            return False
        async with self.pool.acquire() as connection, connection.transaction():
            row = await connection.fetchrow(
                """SELECT timezone,briefing_city,briefing_city_confirmed FROM user_settings
                   WHERE telegram_user_id=$1 FOR UPDATE""",
                owner,
            )
            if (
                row is None
                or not row["timezone"]
                or not row["briefing_city"]
                or not row["briefing_city_confirmed"]
            ):
                return False
            await connection.execute(
                """UPDATE user_settings SET briefing_consent=true WHERE telegram_user_id=$1""",
                owner,
            )
            await connection.execute(
                """UPDATE telegram_users SET private_destination_chat_id=$1
                   WHERE telegram_user_id=$1""",
                owner,
            )
            return True

    async def propose_city(self, *, owner: int, chat: int, query: str, choice: CityChoice) -> UUID:
        if owner != chat:
            raise ValueError("Private chat required")
        identifier = uuid4()
        now = utc(self.clock.now())
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute(
                """INSERT INTO telegram_users(telegram_user_id,private_destination_chat_id)
                   VALUES($1,$1) ON CONFLICT(telegram_user_id) DO UPDATE
                   SET private_destination_chat_id=$1""",
                owner,
            )
            await connection.execute(
                """INSERT INTO briefing_city_proposals
                   (id,telegram_user_id,query,city,country,region,created_at,expires_at)
                   VALUES($1,$2,$3,$4,$5,$6,$7,$8)""",
                identifier,
                owner,
                query,
                choice.city,
                choice.country,
                choice.region,
                now,
                now + timedelta(minutes=5),
            )
        return identifier

    async def city_proposal(self, *, owner: int, identifier: UUID):
        return await self.pool.fetchrow(
            """SELECT query,city,country,region FROM briefing_city_proposals
               WHERE telegram_user_id=$1 AND id=$2 AND consumed_at IS NULL
                 AND expires_at > $3""",
            owner,
            identifier,
            utc(self.clock.now()),
        )

    async def confirm_city(
        self, *, owner: int, chat: int, identifier: UUID, choice: CityChoice
    ) -> bool:
        if owner != chat:
            return False
        now = utc(self.clock.now())
        async with self.pool.acquire() as connection, connection.transaction():
            proposal = await connection.fetchrow(
                """SELECT city,country,region FROM briefing_city_proposals
                   WHERE telegram_user_id=$1 AND id=$2 AND consumed_at IS NULL
                     AND expires_at > $3 FOR UPDATE""",
                owner,
                identifier,
                now,
            )
            if proposal is None or (proposal["city"], proposal["country"], proposal["region"]) != (
                choice.city,
                choice.country,
                choice.region,
            ):
                return False
            await connection.execute(
                """INSERT INTO user_settings
                   (telegram_user_id,briefing_city,briefing_city_country,
                    briefing_city_region,briefing_city_latitude,briefing_city_longitude,
                    briefing_city_confirmed)
                   VALUES($1,$2,$3,$4,$5,$6,true)
                   ON CONFLICT(telegram_user_id) DO UPDATE SET
                   briefing_city=$2,briefing_city_country=$3,briefing_city_region=$4,
                   briefing_city_latitude=$5,briefing_city_longitude=$6,
                   briefing_city_confirmed=true""",
                owner,
                choice.city,
                choice.country,
                choice.region,
                choice.latitude,
                choice.longitude,
            )
            await connection.execute(
                """UPDATE briefing_city_proposals SET consumed_at=$3
                   WHERE telegram_user_id=$1 AND id=$2""",
                owner,
                identifier,
                now,
            )
            return True

    async def notifications(self, *, owner: int):
        return await self.pool.fetchrow(
            """SELECT timezone,briefing_city,briefing_city_country,
                      briefing_city_confirmed,briefing_consent
               FROM user_settings WHERE telegram_user_id=$1""",
            owner,
        )

    async def prepare(self) -> int:
        now = utc(self.clock.now())
        rows = await self.pool.fetch(
            """SELECT u.telegram_user_id AS owner, u.private_destination_chat_id AS destination,
                      s.timezone, s.briefing_city
               FROM telegram_users u JOIN user_settings s USING(telegram_user_id)
               WHERE s.briefing_consent AND s.timezone IS NOT NULL
                 AND s.briefing_city_confirmed
                 AND u.private_destination_chat_id=u.telegram_user_id"""
        )
        count = 0
        for row in rows:
            day = eligible_date(now, row["timezone"])
            if day is None:
                continue
            result = await self.pool.execute(
                """INSERT INTO reminder_delivery_jobs
                   (event_id,event_type,telegram_user_id,destination_chat_id,
                    local_date,next_attempt_at,created_at)
                   SELECT briefing_event_id($1,$2),'briefing',$1,$1,$2,$3,$3
                   FROM telegram_users u JOIN user_settings s USING(telegram_user_id)
                   WHERE u.telegram_user_id=$1 AND u.private_destination_chat_id=$1
                     AND s.briefing_consent AND s.briefing_city_confirmed
                     AND s.timezone=$4 AND s.briefing_city=$5
                   ON CONFLICT DO NOTHING""",
                row["owner"],
                day,
                now,
                row["timezone"],
                row["briefing_city"],
            )
            count += int(result.split()[-1])
        return count

    async def claim(self) -> BriefingJob | None:
        now = utc(self.clock.now())
        async with self.pool.acquire() as connection, connection.transaction():
            await connection.execute(
                """UPDATE reminder_delivery_jobs SET status='failed',lease_until=NULL,
                   error_code='max_attempts' WHERE event_type='briefing'
                   AND status='processing' AND attempts=3 AND lease_until <= $1""",
                now,
            )
            row = await connection.fetchrow(
                """SELECT j.event_id,j.telegram_user_id AS owner,
                          j.destination_chat_id AS destination,j.local_date,
                          j.attempts,s.timezone AS zone,s.briefing_city AS city
                   FROM reminder_delivery_jobs j
                   JOIN user_settings s USING(telegram_user_id)
                   WHERE j.event_type='briefing' AND j.attempts<3
                     AND ((j.status IN ('pending','retry') AND j.next_attempt_at <= $1)
                       OR (j.status='processing' AND j.lease_until <= $1))
                   ORDER BY j.next_attempt_at,j.event_id
                   FOR UPDATE OF j SKIP LOCKED LIMIT 1""",
                now,
            )
            if row is None:
                return None
            await connection.execute(
                """UPDATE reminder_delivery_jobs SET status='processing',
                   attempts=attempts+1,started_at=$2,lease_until=$3,error_code=NULL
                   WHERE event_id=$1""",
                row["event_id"],
                now,
                now + LEASE,
            )
            return BriefingJob(
                row["event_id"],
                row["owner"],
                row["destination"],
                row["local_date"],
                row["zone"],
                row["city"],
                row["attempts"] + 1,
            )

    async def current(self, job: BriefingJob) -> bool:
        return bool(
            await self.pool.fetchval(
                """SELECT s.briefing_consent AND s.briefing_city_confirmed
                      AND s.timezone=$4 AND s.briefing_city=$5
                      AND u.private_destination_chat_id=$3 AND $2=$3
               FROM reminder_delivery_jobs j
               JOIN user_settings s USING(telegram_user_id)
               JOIN telegram_users u USING(telegram_user_id)
               WHERE j.event_id=$1 AND j.telegram_user_id=$2
                 AND j.destination_chat_id=$3 AND j.status='processing'""",
                job.event_id,
                job.owner,
                job.destination,
                job.zone,
                job.city,
            )
        )

    async def reminders(self, job: BriefingJob):
        return await self.pool.fetch(
            """SELECT r.text,r.remind_at FROM reminders r
               JOIN prepared_actions a ON a.id=r.action_id
                 AND a.telegram_user_id=r.telegram_user_id
               WHERE r.telegram_user_id=$1 AND a.state='executed'
                 AND (r.remind_at AT TIME ZONE $2)::date=$3
               ORDER BY r.remind_at,r.id LIMIT 20""",
            job.owner,
            job.zone,
            job.local_date,
        )

    async def finish(self, job: BriefingJob, status: str, code: str | None = None):
        now = utc(self.clock.now())
        next_at = now + BACKOFF[min(job.attempts - 1, 1)] if status == "retry" else now
        await self.pool.execute(
            """UPDATE reminder_delivery_jobs SET status=$4,error_code=$5,
               next_attempt_at=$6,lease_until=NULL,
               sent_at=CASE WHEN $4='sent' THEN $7 ELSE sent_at END
               WHERE event_id=$1 AND telegram_user_id=$2 AND destination_chat_id=$3
                 AND status='processing' AND attempts=$8""",
            job.event_id,
            job.owner,
            job.destination,
            status,
            code,
            next_at,
            now,
            job.attempts,
        )


class BriefingService:
    """Only read ports; no mutation tool or setting writer is held by this service."""

    def __init__(self, repository, schedule, weather, clock: Clock):
        self.repository, self.schedule, self.weather, self.clock = (
            repository,
            schedule,
            weather,
            clock,
        )

    @traced("briefing", "prepare")
    async def compose(self, job: BriefingJob) -> str:
        async def section(coro, tool_name=None):
            try:
                async with span("briefing", "section", tool_name=tool_name):
                    return await asyncio.wait_for(coro, timeout=4)
            except Exception:
                return None

        schedule, reminders, weather = await asyncio.wait_for(
            asyncio.gather(
                section(
                    self.schedule.for_date(ScheduleArgs(date=job.local_date.isoformat())),
                    "get_schedule",
                ),
                section(self.repository.reminders(job)),
                section(self.weather.current(job.city), "get_weather"),
            ),
            timeout=5,
        )
        prepared_at = utc(self.clock.now()).astimezone(timezone(job.zone))
        parts = [
            f"Сводка на {job.local_date.isoformat()} ({job.zone})",
            f"Подготовлено: {prepared_at.isoformat(timespec='minutes')}",
        ]
        if schedule is None:
            parts.append("Занятия: ошибка получения/timeout")
        elif not schedule.lessons:
            parts.append("Занятия: данных нет")
        else:
            parts.append("Занятия: " + "; ".join(str(item) for item in schedule.lessons)[:1000])
        if reminders is None:
            parts.append("Напоминания: ошибка получения/timeout")
        elif not reminders:
            parts.append("Напоминания: данных нет")
        else:
            parts.append("Напоминания: " + "; ".join(row["text"] for row in reminders)[:1000])
        if weather is None:
            parts.append("Погода: ошибка получения/timeout")
        else:
            parts.append(f"Погода ({job.city}): {weather.temperature_c:g} °C")
        documents = catalog().documents
        focus = documents[job.local_date.toordinal() % len(documents)]
        parts.append(f"Учебный focus: {focus.title} (document_id: {focus.document_id})")
        return "\n".join(parts)


class BriefingPreferences:
    def __init__(self, repository: BriefingRepository, weather):
        self.repository, self.weather = repository, weather

    async def off(self, owner: int, chat: int):
        await self.repository.set_preferences(owner=owner, private_chat_id=chat, consent=False)

    async def city(self, owner: int, chat: int, city: str):
        if owner != chat or not city.strip() or len(city.strip()) > 100:
            raise ValueError("Invalid city")
        try:
            choice = await asyncio.wait_for(self.weather.resolve(city.strip()), timeout=10)
        except Exception:
            raise ValueError("City not confirmed") from None
        identifier = await self.repository.propose_city(
            owner=owner, chat=chat, query=city.strip(), choice=choice
        )
        return identifier, choice

    async def confirm_city(self, owner: int, chat: int, identifier: UUID) -> bool:
        if owner != chat:
            return False
        proposal = await self.repository.city_proposal(owner=owner, identifier=identifier)
        if proposal is None:
            return False
        try:
            choice = await asyncio.wait_for(self.weather.resolve(proposal["query"]), timeout=10)
        except Exception:
            return False
        return await self.repository.confirm_city(
            owner=owner, chat=chat, identifier=identifier, choice=choice
        )

    async def notifications(self, owner: int):
        return await self.repository.notifications(owner=owner)

    async def on(self, owner: int, chat: int) -> bool:
        return await self.repository.enable(owner, chat)


class BriefingReads:
    """Narrow repository port exposed to composition."""

    def __init__(self, repository: BriefingRepository):
        self._repository = repository

    async def reminders(self, job: BriefingJob):
        return await self._repository.reminders(job)


class BriefingWorker:
    def __init__(
        self, repository: BriefingRepository, service: BriefingService, telegram, clock: Clock
    ):
        self.repository, self.service, self.telegram, self.clock = (
            repository,
            service,
            telegram,
            clock,
        )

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
    async def _deliver(self, job: BriefingJob) -> bool:
        if job.destination != job.owner or not await self.repository.current(job):
            await self.repository.finish(job, "failed", "consent_off")
            return True
        local = utc(self.clock.now()).astimezone(timezone(job.zone))
        if (
            local.date() != job.local_date
            or eligible_date(self.clock.now(), job.zone) != job.local_date
        ):
            await self.repository.finish(job, "missed", "expired")
            return True
        try:
            body = await self.service.compose(job)
        except Exception:
            await self.repository.finish(job, "failed", "permanent")
            return True
        if (
            not await self.repository.current(job)
            or eligible_date(self.clock.now(), job.zone) != job.local_date
        ):
            await self.repository.finish(job, "failed", "consent_off")
            return True
        try:
            await self.telegram.send_message(chat_id=job.destination, text=body, parse_mode=None)
        except (TelegramBadRequest, TelegramForbiddenError):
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

    async def run(self):
        while True:
            try:
                handled = await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                handled = False
            if not handled:
                await asyncio.sleep(5)
