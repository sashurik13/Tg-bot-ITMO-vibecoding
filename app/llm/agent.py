"""Responses native function calling with a strict structured-output fallback."""

import json
import logging
import time
from copy import deepcopy
from uuid import uuid4

from openai import BadRequestError, OpenAIError
from pydantic import ValidationError

from app.agent.decisions import Decision, StructuredDecision
from app.llm.client import (
    LLMError,
    provider_error_details,
    provider_error_kind,
    response_failure_details,
    unsupported_parameter,
)

logger = logging.getLogger("app.llm.agent")


def strict_parameters(schema: dict) -> dict:
    """Project discovered schemas into the provider's strict tool format.

    The model must supply fields with defaults too. MCP validation and its
    original optional fields remain owned by the discovered schema.
    """
    result = deepcopy(schema)

    def visit(node):
        if not isinstance(node, dict):
            return
        node.pop("default", None)
        properties = node.get("properties")
        if isinstance(properties, dict):
            node["required"] = list(properties)
            for child in properties.values():
                visit(child)
        for child in node.get("$defs", {}).values():
            visit(child)
        visit(node.get("items"))
        for keyword in ("anyOf", "allOf", "oneOf"):
            for child in node.get(keyword, []):
                visit(child)

    visit(result)
    return result


def _function_calling_unsupported(exc: BadRequestError) -> bool:
    status, code, param = provider_error_details(exc)
    return status in {400, 422} and (
        param in {"tools", "tool_choice", "parallel_tool_calls", "strict"}
        or (isinstance(param, str) and param.startswith("tools."))
        or code in {"unsupported_tools", "tool_use_not_supported"}
    )


class AgentResponses:
    def __init__(self, client, model: str, max_output_tokens: int, mode: str = "auto"):
        self.client = client
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.mode = mode

    async def _request(self, *, stage: str, **kwargs):
        request_id = uuid4().hex[:12]
        started = time.monotonic()
        payload = {
            "model": self.model,
            "max_output_tokens": self.max_output_tokens,
            "store": False,
            **kwargs,
        }
        try:
            try:
                response = await self.client.responses.create(**payload)
            except BadRequestError as exc:
                if not unsupported_parameter(exc, "temperature"):
                    raise
                status, code, _ = provider_error_details(exc)
                logger.warning(
                    "agent_llm_capability_fallback request=%s stage=%s "
                    "feature=temperature status_code=%s provider_code=%s",
                    request_id,
                    stage,
                    status,
                    code,
                )
                payload.pop("temperature")
                response = await self.client.responses.create(**payload)
        except BadRequestError:
            raise
        except (OpenAIError, TimeoutError, OSError) as exc:
            kind = provider_error_kind(exc)
            status_code, provider_code, _ = provider_error_details(exc)
            logger.warning(
                "agent_llm_failed request=%s stage=%s kind=%s error_type=%s "
                "status_code=%s provider_code=%s duration_ms=%d",
                request_id,
                stage,
                kind,
                type(exc).__name__,
                status_code,
                provider_code,
                round((time.monotonic() - started) * 1000),
            )
            raise LLMError(
                "Agent request failed",
                kind=kind,
                stage=stage,
                status_code=status_code,
                provider_code=provider_code,
            ) from None
        status, provider_code, reason = response_failure_details(response)
        if (
            status not in {None, "completed"}
            or getattr(response, "error", None)
            or getattr(response, "incomplete_details", None)
        ):
            kind = "incomplete" if status == "incomplete" or reason else "unavailable"
            logger.warning(
                "agent_llm_unfinished request=%s stage=%s kind=%s response_status=%s "
                "provider_code=%s reason=%s duration_ms=%d",
                request_id,
                stage,
                kind,
                status,
                provider_code,
                reason,
                round((time.monotonic() - started) * 1000),
            )
            raise LLMError(
                "Incomplete agent response",
                kind=kind,
                stage=stage,
                provider_code=provider_code,
                reason=reason,
            )
        return response

    async def _structured(self, model, *, instructions, messages, temperature, stage):
        try:
            response = await self._request(
                stage=f"{stage}.json_schema",
                instructions=instructions,
                input=messages,
                temperature=temperature,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": model.__name__,
                        "strict": True,
                        "schema": model.model_json_schema(),
                    }
                },
            )
        except BadRequestError as exc:
            status, code, param = provider_error_details(exc)
            logger.warning(
                "agent_llm_capability_fallback stage=%s feature=json_schema "
                "status_code=%s provider_code=%s parameter=%s",
                stage,
                status,
                code,
                param,
            )
            return await self._prompted_json(
                model,
                instructions=instructions,
                messages=messages,
                temperature=temperature,
                stage=stage,
            )
        try:
            return model.model_validate_json(response.output_text)
        except (ValidationError, ValueError, TypeError, AttributeError):
            logger.warning(
                "agent_llm_invalid_output stage=%s format=json_schema error_type=validation",
                stage,
            )
            return await self._prompted_json(
                model,
                instructions=instructions,
                messages=messages,
                temperature=temperature,
                stage=stage,
            )

    async def _prompted_json(self, model, *, instructions, messages, temperature, stage):
        schema = json.dumps(model.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
        try:
            response = await self._request(
                stage=f"{stage}.prompted_json",
                instructions=(
                    instructions
                    + "\nВерни только один JSON-объект без Markdown и пояснений. "
                    + "Он обязан соответствовать JSON Schema: "
                    + schema
                ),
                input=messages,
                temperature=temperature,
            )
        except BadRequestError as exc:
            status, code, _ = provider_error_details(exc)
            logger.warning(
                "agent_llm_incompatible stage=%s format=prompted_json "
                "status_code=%s provider_code=%s",
                stage,
                status,
                code,
            )
            raise LLMError(
                "Provider rejected structured agent response",
                kind="incompatible",
                stage=f"{stage}.prompted_json",
                status_code=status,
                provider_code=code,
            ) from None
        try:
            return model.model_validate_json(response.output_text)
        except (ValidationError, ValueError, TypeError, AttributeError):
            logger.warning(
                "agent_llm_incompatible stage=%s format=prompted_json error_type=validation",
                stage,
            )
            raise LLMError(
                "Provider did not return valid structured agent response",
                kind="incompatible",
                stage=f"{stage}.prompted_json",
            ) from None

    async def decide(
        self,
        *,
        instructions,
        messages,
        tools,
        exchanges,
        temperature,
        required,
    ):
        if self.mode == "structured":
            return await self._fallback(
                instructions,
                messages,
                tools,
                exchanges,
                temperature,
                required,
            )
        inputs = list(messages)
        for exchange in exchanges:
            call = exchange.decision
            inputs.extend(
                call.continuation
                or [
                    {
                        "type": "function_call",
                        "call_id": call.call_id,
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    }
                ]
            )
            inputs.append(
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": json.dumps(exchange.result, ensure_ascii=False),
                }
            )
        functions = [
            {
                "type": "function",
                "name": tool["name"],
                "description": tool.get("description") or "",
                "parameters": strict_parameters(tool.get("inputSchema", tool.get("input_schema"))),
                "strict": True,
            }
            for tool in tools
        ]
        try:
            response = await self._request(
                stage="decide.native",
                instructions=instructions,
                input=inputs,
                temperature=temperature,
                tools=functions,
                parallel_tool_calls=False,
                tool_choice="required" if required else "auto",
            )
        except BadRequestError as exc:
            status, code, param = provider_error_details(exc)
            if self.mode == "auto" and _function_calling_unsupported(exc):
                logger.warning(
                    "agent_llm_capability_fallback stage=decide.native feature=function_calling "
                    "status_code=%s provider_code=%s parameter=%s",
                    status,
                    code,
                    param,
                )
                return await self._fallback(
                    instructions,
                    messages,
                    tools,
                    exchanges,
                    temperature,
                    required,
                )
            raise LLMError(
                "Provider rejected native function calling",
                kind=provider_error_kind(exc),
                stage="decide.native",
                status_code=status,
                provider_code=code,
            ) from None
        try:
            output = getattr(response, "output", [])
            calls = [item for item in output if item.type == "function_call"]
            if calls:
                if len(calls) != 1:
                    raise ValueError
                call = calls[0]
                return Decision(
                    kind="tool",
                    name=call.name,
                    arguments=json.loads(call.arguments),
                    call_id=call.call_id,
                    continuation=[
                        item.model_dump(mode="json", exclude_none=True) for item in output
                    ],
                )
            return Decision(kind="answer", text=response.output_text)
        except (ValueError, TypeError, AttributeError, ValidationError):
            if self.mode == "auto":
                logger.warning(
                    "agent_llm_capability_fallback stage=decide.native "
                    "feature=function_calling error_type=invalid_output"
                )
                return await self._fallback(
                    instructions,
                    messages,
                    tools,
                    exchanges,
                    temperature,
                    required,
                )
            raise LLMError(
                "Invalid native agent decision",
                kind="incompatible",
                stage="decide.native",
            ) from None

    async def _fallback(self, instructions, messages, tools, exchanges, temperature, required):
        inputs = list(messages)
        for exchange in exchanges:
            inputs.append(
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "type": "tool_result",
                            "name": exchange.decision.name,
                            "data": exchange.result,
                        },
                        ensure_ascii=False,
                    ),
                }
            )
        envelope = await self._structured(
            StructuredDecision,
            instructions=instructions + "\nВерни структурированное решение. "
            "Для tool: text пуст, name из каталога, arguments_json — JSON-объект аргументов. "
            "Для answer/clarify: text — ответ, name и arguments_json равны null. "
            f"Вызов обязателен: {required}. Каталог: " + json.dumps(tools, ensure_ascii=False),
            messages=inputs,
            temperature=temperature,
            stage="decide.structured",
        )
        try:
            return Decision(
                kind=envelope.kind,
                text=envelope.text,
                name=envelope.name,
                arguments=json.loads(envelope.arguments_json) if envelope.arguments_json else {},
                call_id=uuid4().hex if envelope.kind == "tool" else "",
            )
        except (ValueError, TypeError, ValidationError):
            logger.warning(
                "agent_llm_incompatible stage=decide.structured.validation error_type=validation"
            )
            raise LLMError(
                "Invalid fallback decision",
                kind="incompatible",
                stage="decide.structured.validation",
            ) from None
