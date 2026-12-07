import json

import pytest

from app.config import Settings
from app.llm.client import LLMResult
from scripts.evaluate_lab3 import DATASET, evaluate, load_cases


class FakeProvider:
    def __init__(self, routes):
        self.routes = iter(routes)
        self.calls = []

    async def generate_result(self, **kwargs):
        self.calls.append(kwargs)
        target = next(self.routes)
        return LLMResult(
            text=json.dumps({"target": target, "reason": "synthetic", "confidence": 0.9}),
            model="synthetic-fixed-model",
            input_tokens=11,
            output_tokens=7,
        )


async def test_base_cases_are_unchanged_and_usage_is_provider_metadata(tmp_path):
    cases = load_cases(DATASET)
    provider = FakeProvider([case["expected_target"] for case in cases])
    settings = Settings(
        bot_token="synthetic", postgres_password="synthetic", openai_model="synthetic-fixed-model"
    )
    output = tmp_path / "routing.json"
    result = await evaluate(settings, output=output, client=provider)
    assert result["routing_accuracy"] == {
        "correct": 15,
        "total": 15,
        "fraction": 1,
        "target_met": True,
    }
    assert len(provider.calls) == 15
    assert all(call["temperature"] == 0 and len(call["messages"]) == 1 for call in provider.calls)
    assert all(
        row["used_tools"] == [] and row["input_tokens"] == 11 and row["output_tokens"] == 7
        for row in result["baseline_cases"]
    )
    assert output.exists()


async def test_repeat_only_wrong_routes_after_one_revision(tmp_path):
    cases = load_cases(DATASET)
    routes = [
        "clarify" if index == 0 else case["expected_target"] for index, case in enumerate(cases)
    ]
    settings = Settings(
        bot_token="synthetic", postgres_password="synthetic", openai_model="synthetic-fixed-model"
    )
    output = tmp_path / "routing.json"
    await evaluate(settings, output=output, client=FakeProvider(routes))
    provider = FakeProvider(["schedule"])
    result = await evaluate(
        settings,
        output=output,
        client=provider,
        repeat_errors=True,
        reason="specialist-boundaries",
    )
    assert len(provider.calls) == 1
    assert [row["id"] for row in result["repeat_cases"]] == ["schedule_1"]
    assert result["routing_accuracy"]["correct"] == 14
    with pytest.raises(ValueError):
        await evaluate(
            settings,
            output=output,
            client=provider,
            repeat_errors=True,
            reason="specialist-boundaries",
        )
