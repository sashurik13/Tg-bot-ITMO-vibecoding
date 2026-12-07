"""Private Telegram commands for explicit briefing preferences."""

from uuid import UUID

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message

from app.telegram import send_text

router = Router(name="briefing")
router.message.filter(F.chat.type == "private")


@router.message(Command("briefing_off"))
async def briefing_off(message: Message, briefing_preferences=None):
    if briefing_preferences is None or message.from_user.id != message.chat.id:
        return
    await briefing_preferences.off(message.from_user.id, message.chat.id)
    await send_text(message, "Ежедневная сводка отключена.")


@router.message(Command("city", "briefing_city"))
async def briefing_city(message: Message, command: CommandObject, briefing_preferences=None):
    if briefing_preferences is None or message.from_user.id != message.chat.id:
        return
    if not command.args:
        await send_text(message, "Укажите город, регион и страну.")
        return
    try:
        identifier, city = await briefing_preferences.city(
            message.from_user.id, message.chat.id, command.args
        )
    except (ValueError, TimeoutError):
        await send_text(message, "Город не подтверждён. Уточните город, регион и страну.")
        return
    markup = InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Подтвердить город", callback_data=f"city:c:{identifier.hex}"
                )
            ]
        ]
    )
    await send_text(
        message,
        f"Подтвердить город: {city.city}, {city.region}, {city.country}?",
        reply_markup=markup,
    )


@router.callback_query(F.data.startswith("city:c:"))
async def confirm_city(callback: CallbackQuery, briefing_preferences=None):
    if briefing_preferences is None or not isinstance(callback.message, Message):
        return
    if callback.message.chat.type != "private" or callback.message.chat.id != callback.from_user.id:
        return
    try:
        identifier = UUID((callback.data or "").split(":", 2)[2])
    except (ValueError, IndexError):
        return
    success = await briefing_preferences.confirm_city(
        callback.from_user.id, callback.message.chat.id, identifier
    )
    await callback.answer()
    await send_text(
        callback.message,
        "Город подтверждён." if success else "Подтверждение устарело. Укажите /city снова.",
    )


@router.message(Command("notifications"))
async def notifications(message: Message, briefing_preferences=None):
    if briefing_preferences is None or message.from_user.id != message.chat.id:
        return
    row = await briefing_preferences.notifications(message.from_user.id)
    if row is None:
        await send_text(message, "Настройки сводки ещё не заданы.")
        return
    city = (
        f"{row['briefing_city']}, {row['briefing_city_country']}"
        if row["briefing_city_confirmed"]
        else "не подтверждён"
    )
    status = "включена" if row["briefing_consent"] else "выключена"
    await send_text(
        message, f"Часовой пояс: {row['timezone'] or 'не задан'}. Город: {city}. Сводка: {status}."
    )


@router.message(Command("briefing_on"))
async def briefing_on(message: Message, briefing_preferences=None):
    if briefing_preferences is None or message.from_user.id != message.chat.id:
        return
    if await briefing_preferences.on(message.from_user.id, message.chat.id):
        await send_text(message, "Ежедневная сводка включена на 08:00 местного времени.")
    else:
        await send_text(message, "Сначала установите /timezone и подтвердите город через /city.")
