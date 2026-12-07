"""Owner-scoped, safe trace display."""

from uuid import UUID

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.types import Message

from app.telegram import send_text

router = Router(name="traces")
router.message.filter(F.chat.type == "private")
NOT_FOUND = "Трасса не найдена."


@router.message(Command("trace"))
async def show_trace(message: Message, command: CommandObject, trace_store=None):
    if trace_store is None or message.from_user.id != message.chat.id:
        return
    argument = (command.args or "last").strip()
    try:
        identifier = None if argument == "last" else UUID(argument)
    except (ValueError, AttributeError):
        await send_text(message, NOT_FOUND)
        return
    result = await trace_store.get(owner=message.from_user.id, trace_id=identifier)
    if result is None:
        await send_text(message, NOT_FOUND)
        return
    trace, spans = result
    lines = [f"Трасса {trace['trace_id']} ({trace['status']}):"]
    for item in spans[:40]:
        suffix = ""
        if item["tool_name"]:
            suffix += f" tool={item['tool_name']}"
        if item["error_code"]:
            suffix += f" error={item['error_code']}"
        lines.append(
            f"{item['component']}/{item['operation']} {item['duration_ms']} мс "
            f"{item['status']}{suffix}"
        )
    await send_text(message, "\n".join(lines))
