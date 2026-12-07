"""Bounded Telegram startup checks with safe, actionable failures."""

import asyncio
import logging

from aiogram.exceptions import (
    TelegramNetworkError,
    TelegramServerError,
    TelegramUnauthorizedError,
)

from app.config import ConfigError

logger = logging.getLogger("app.startup")


async def check_telegram(bot) -> None:
    for attempt in range(1, 4):
        try:
            async with asyncio.timeout(30):
                await bot.get_me()
                webhook = await bot.get_webhook_info()
        except TelegramUnauthorizedError:
            raise ConfigError(
                "BOT_TOKEN: Telegram отклонил токен. Проверьте его в BotFather."
            ) from None
        except (TelegramNetworkError, TelegramServerError, TimeoutError, OSError):
            logger.warning("telegram_startup_unavailable attempt=%d", attempt)
            if attempt == 3:
                raise ConfigError(
                    "Telegram недоступен после трёх попыток. Проверьте доступ к "
                    "api.telegram.org и TELEGRAM_PROXY_URL в .env. "
                    "Если прямое соединение заблокировано, укажите рабочий HTTP/SOCKS5-прокси."
                ) from None
            await asyncio.sleep(2)
            continue
        if webhook.url:
            raise ConfigError(
                "У бота установлен webhook. Удалите его перед запуском polling "
                "или используйте отдельного учебного бота."
            )
        return
