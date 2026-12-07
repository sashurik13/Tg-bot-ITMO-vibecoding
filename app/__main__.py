import argparse
import asyncio
import logging

from aiogram import Dispatcher

from app.agent.briefing import (
    BriefingPreferences,
    BriefingReads,
    BriefingRepository,
    BriefingService,
    BriefingWorker,
)
from app.agent.clock import SystemClock
from app.agent.delivery import DeliveryRepository, DeliveryWorker
from app.agent.runtime import agent_runtime
from app.agent.schedule import JsonScheduleSource, ScheduleService
from app.agent.tracing import TraceMiddleware, TraceRepository
from app.agent.weather import AiohttpJSONClient, OpenMeteoWeather
from app.config import PROJECT_ROOT, ConfigError, Settings
from app.db import create_pool
from app.handlers.briefing import router as briefing_router
from app.handlers.reminders import router as reminders_router
from app.handlers.study import router
from app.handlers.traces import router as traces_router
from app.health import HealthState, start_health_server
from app.llm import OpenAILLMClient
from app.logging_setup import configure_logging
from app.startup import check_telegram
from app.telegram import create_bot
from scripts.migrate import migrate

logger = logging.getLogger("app")


async def run(settings: Settings) -> None:
    state = HealthState()
    bot = create_bot(settings)
    runner = None
    llm = None
    delivery_task = None
    briefing_task = None
    try:
        applied = await migrate(settings, PROJECT_ROOT / "migrations")
        logger.info("Схема PostgreSQL актуальна; новых миграций: %d.", len(applied))
        state.pool = await create_pool(settings)
        logger.info("PostgreSQL подключён: SELECT 1 выполнен.")
        await check_telegram(bot)
        logger.info("Telegram доступен. Бот запускает polling.")
        llm = OpenAILLMClient(settings)

        dispatcher = Dispatcher()
        trace_store = TraceRepository(state.pool)
        dispatcher.update.outer_middleware(TraceMiddleware(trace_store))
        dispatcher.include_router(traces_router)
        dispatcher.include_router(reminders_router)
        dispatcher.include_router(briefing_router)
        dispatcher.include_router(router)

        runner = await start_health_server(state, settings.health_port)
        async with agent_runtime(settings, llm, state.pool) as agent:
            if settings.lab2.enabled:
                clock = SystemClock()
                briefing_repo = BriefingRepository(state.pool, clock)
                weather = OpenMeteoWeather(
                    AiohttpJSONClient(
                        settings.lab2.weather_timeout, settings.lab2.weather_read_retries
                    )
                )
                schedule = ScheduleService(
                    JsonScheduleSource(settings.lab2.schedule_path),
                    clock,
                    settings.lab2.schedule_timezone,
                )
                briefing_preferences = BriefingPreferences(briefing_repo, weather)
                briefing_task = asyncio.create_task(
                    BriefingWorker(
                        briefing_repo,
                        BriefingService(BriefingReads(briefing_repo), schedule, weather, clock),
                        bot,
                        clock,
                    ).run()
                )
                delivery_task = asyncio.create_task(
                    DeliveryWorker(DeliveryRepository(state.pool, clock), bot, clock).run()
                )
            state.polling_task = asyncio.create_task(
                dispatcher.start_polling(
                    bot,
                    db=state.pool,
                    llm=llm,
                    agent=agent,
                    trace_store=trace_store,
                    briefing_preferences=briefing_preferences if settings.lab2.enabled else None,
                    config=settings,
                    allowed_updates=dispatcher.resolve_used_update_types(),
                    close_bot_session=False,
                )
            )
            state.initialized = True
            try:
                await state.polling_task
            finally:
                if not state.polling_task.done():
                    state.polling_task.cancel()
                    await asyncio.gather(state.polling_task, return_exceptions=True)
    finally:
        state.initialized = False
        if delivery_task is not None:
            delivery_task.cancel()
            await asyncio.gather(delivery_task, return_exceptions=True)
        if briefing_task is not None:
            briefing_task.cancel()
            await asyncio.gather(briefing_task, return_exceptions=True)
        if state.polling_task and not state.polling_task.done():
            state.polling_task.cancel()
            await asyncio.gather(state.polling_task, return_exceptions=True)
        if runner:
            await runner.cleanup()
        await bot.session.close()
        if llm:
            await llm.close()
        if state.pool:
            try:
                async with asyncio.timeout(10):
                    await state.pool.close()
            except TimeoutError:
                state.pool.terminate()


def main() -> int:
    parser = argparse.ArgumentParser(description="Учебный Telegram AI-ассистент")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()
    try:
        settings = Settings.load(args.env_file)
    except ConfigError as exc:
        print(str(exc))
        return 1
    configure_logging(settings)
    try:
        asyncio.run(run(settings))
    except KeyboardInterrupt:
        logger.info("Бот остановлен.")
    except ConfigError as exc:
        logger.error("%s", exc)
        return 1
    except Exception as exc:
        logger.error(
            "Не удалось запустить бот. Проверьте БД, токен и прокси. error_type=%s",
            type(exc).__name__,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
