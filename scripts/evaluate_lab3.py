"""Run the unchanged 15-case Lab 3 routing set against one real provider model."""

import argparse
import asyncio
import json
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

from app.agent.lab3_contracts import RouteDecision
from app.agent.supervisor import ROUTER_INSTRUCTIONS
from app.config import ConfigError, Settings
from app.llm import LLMError, OpenAILLMClient

DATASET = Path(__file__).resolve().parents[1] / "docs/evaluation/lab3-routing.json"
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "docs/evaluation/lab3-results.json"
REVISED_INSTRUCTIONS = (
    ROUTER_INSTRUCTIONS + " Расписание, занятия и просьбы напомнить относятся к schedule; "
    "вопросы по учебным документам — к knowledge; текущая погода и одежда — "
    "к lifestyle. Если запрос затрагивает несколько целей без ясного приоритета, "
    "выбери clarify."
)


def load_cases(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data["cases"]
    expected = {"schedule": 4, "knowledge": 4, "lifestyle": 4, "clarify": 3}
    if (
        data.get("version") != 1
        or len(cases) != 15
        or Counter(case["expected_target"] for case in cases) != expected
        or len({case["id"] for case in cases}) != 15
    ):
        raise ValueError("The Lab 3 base dataset must contain 15 unique 4/4/4/3 cases")
    return cases


class ProviderAdapter:
    def __init__(self, client):
        self.client = client
        self.last = None

    async def generate(self, **kwargs):
        self.last = await self.client.generate_result(**kwargs)
        return self.last.text


async def evaluate(
    settings: Settings,
    *,
    dataset: Path = DATASET,
    output: Path = DEFAULT_OUTPUT,
    client=None,
    repeat_errors: bool = False,
    reason: str | None = None,
) -> dict:
    if settings.openai_model in {"openrouter/free", "openrouter/auto"}:
        raise ValueError("Use one concrete model for the entire evaluation")
    if (await asyncio.to_thread(dataset.resolve)) == (await asyncio.to_thread(output.resolve)):
        raise ValueError("Output must not overwrite the base dataset")
    cases = await asyncio.to_thread(load_cases, dataset)
    if repeat_errors:
        document = json.loads(await asyncio.to_thread(output.read_text, encoding="utf-8"))
        if (
            not document.get("baseline_complete")
            or document["requested_model"] != settings.openai_model
        ):
            raise ValueError("A complete baseline from the same model is required")
        if document.get("repeat_cases") or reason != "specialist-boundaries":
            raise ValueError("Use one documented specialist-boundaries revision")
        failed = {
            item["id"]
            for item in document["baseline_cases"]
            if item["actual_route"] != item["expected_route"]
        }
        if not failed:
            raise ValueError("No incorrect routes to repeat")
        selected = [case for case in cases if case["id"] in failed]
        document["revision"] = {"name": "explicit-specialist-boundaries", "reason": reason}
        key, instructions = "repeat_cases", REVISED_INSTRUCTIONS
    else:
        document = {
            "dataset": "lab3-routing.json",
            "requested_model": settings.openai_model,
            "actual_model": None,
            "temperature": 0,
            "history_messages": 0,
            "route_only": True,
            "baseline_complete": False,
            "baseline_cases": [],
            "routing_accuracy": None,
            "repeat_cases": [],
            "revision": None,
        }
        selected, key, instructions = cases, "baseline_cases", ROUTER_INSTRUCTIONS

    owned = client is None
    client = client or OpenAILLMClient(settings)
    adapter = ProviderAdapter(client)

    async def save():
        output.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(
            output.write_text,
            json.dumps(document, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    try:
        for case in selected:
            adapter.last = None
            started = monotonic()
            actual = confidence = None
            error_code = None
            try:
                # Measure the model, including real usage, rather than host routing rules.
                raw = await adapter.generate(
                    instructions=instructions,
                    messages=[{"role": "user", "content": case["query"]}],
                    temperature=0,
                )
                decision = RouteDecision.model_validate(json.loads(raw))
                actual, confidence = decision.target.value, decision.confidence
            except (ValueError, TypeError, KeyError):
                error_code = "invalid_route"
            result = adapter.last
            if result is None:
                raise RuntimeError("Provider returned no usable response metadata")
            if document["actual_model"] is None:
                document["actual_model"] = result.model
            elif result.model != document["actual_model"]:
                raise RuntimeError("Provider switched models during the evaluation")
            document[key].append(
                {
                    "id": case["id"],
                    "expected_route": case["expected_target"],
                    "actual_route": actual,
                    "confidence": confidence,
                    "used_tools": [],
                    "duration_ms": round((monotonic() - started) * 1000),
                    "model_name": result.model,
                    "input_tokens": result.input_tokens,
                    "output_tokens": result.output_tokens,
                    "error_code": error_code,
                }
            )
            await save()
        if not repeat_errors:
            document["baseline_complete"] = True
            correct = sum(
                item["expected_route"] == item["actual_route"]
                for item in document["baseline_cases"]
            )
            document["routing_accuracy"] = {
                "correct": correct,
                "total": 15,
                "fraction": correct / 15,
                "target_met": correct >= 12,
            }
        else:
            document["repeat_complete"] = True
        document["finished_at_utc"] = datetime.now(UTC).isoformat()
        await save()
        return document
    finally:
        if owned:
            await client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--model", help="Concrete model; defaults to OPENAI_MODEL")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeat-errors", action="store_true")
    parser.add_argument("--reason", choices=["specialist-boundaries"])
    args = parser.parse_args()
    try:
        settings = Settings.load(args.env_file)
        if args.model:
            settings = replace(settings, openai_model=args.model)
        result = asyncio.run(
            evaluate(
                settings, output=args.output, repeat_errors=args.repeat_errors, reason=args.reason
            )
        )
    except (ConfigError, LLMError, ValueError, OSError, RuntimeError):
        print("Evaluation не завершён: проверьте API, модель, конфигурацию и файл результатов.")
        return 1
    accuracy = result["routing_accuracy"]
    if accuracy is not None:
        print(f"routing_accuracy={accuracy['correct']}/15; target_met={accuracy['target_met']}")
    else:
        print("Повтор ошибочных случаев завершён; сравнение сохранено в JSON.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
