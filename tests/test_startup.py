from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiogram.exceptions import TelegramUnauthorizedError
from aiogram.methods import GetMe

from app.config import ConfigError, Settings
from app.startup import check_telegram


def bot():
    return SimpleNamespace(
        get_me=AsyncMock(),
        get_webhook_info=AsyncMock(return_value=SimpleNamespace(url="")),
    )


async def test_telegram_recovers_after_timeout(monkeypatch):
    client = bot()
    client.get_me.side_effect = [TimeoutError("private-detail"), None]
    sleep = AsyncMock()
    monkeypatch.setattr("app.startup.asyncio.sleep", sleep)
    await check_telegram(client)
    assert client.get_me.await_count == 2
    client.get_webhook_info.assert_awaited_once()
    sleep.assert_awaited_once_with(2)


async def test_telegram_exhausted_retries_are_safe_and_actionable(monkeypatch, caplog):
    client = bot()
    client.get_me.side_effect = TimeoutError("private-detail")
    monkeypatch.setattr("app.startup.asyncio.sleep", AsyncMock())
    with pytest.raises(ConfigError, match="TELEGRAM_PROXY_URL") as error:
        await check_telegram(client)
    assert client.get_me.await_count == 3
    assert "private-detail" not in str(error.value) + caplog.text


async def test_bad_token_fails_without_retry():
    client = bot()
    client.get_me.side_effect = TelegramUnauthorizedError(GetMe(), "private-detail")
    with pytest.raises(ConfigError, match="BOT_TOKEN"):
        await check_telegram(client)
    assert client.get_me.await_count == 1


async def test_existing_webhook_is_preserved():
    client = bot()
    client.get_webhook_info.return_value.url = "https://example.invalid/webhook"
    with pytest.raises(ConfigError, match="webhook"):
        await check_telegram(client)


async def test_migration_failure_prevents_polling_and_closes_session(monkeypatch):
    from app import __main__ as app

    client = MagicMock(session=SimpleNamespace(close=AsyncMock()))
    monkeypatch.setattr(app, "create_bot", lambda settings: client)
    migrate = AsyncMock(side_effect=RuntimeError("migration failed"))
    pool = AsyncMock()
    telegram = AsyncMock()
    monkeypatch.setattr(app, "migrate", migrate)
    monkeypatch.setattr(app, "create_pool", pool)
    monkeypatch.setattr(app, "check_telegram", telegram)
    with pytest.raises(RuntimeError, match="migration failed"):
        await app.run(Settings(bot_token="synthetic", postgres_password="synthetic"))
    migrate.assert_awaited_once()
    pool.assert_not_awaited()
    telegram.assert_not_awaited()
    client.session.close.assert_awaited_once()
