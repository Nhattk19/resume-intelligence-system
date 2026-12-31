import json
from types import SimpleNamespace

import httpx
import pytest

from src.chatbot.gemini import InvalidResponse
from src.chatbot.generator import answer
from src.chatbot.llm_factory import create_chatbot
from src.chatbot.query_processor import Plan, classify
from src.chatbot.qwen import Qwen
from src.chatbot.qwen_model import MODEL
from src.evaluation import llm_judge
from src.evaluation.qa_metrics import score


def test_no_credit_for_invalid_output():
    calls = []

    def broken(*args, **kwargs):
        calls.append(1)
        raise InvalidResponse("invalid response")

    api = SimpleNamespace(generate=broken, refuse_invalid_output=True)
    trace = {}
    prediction = answer(api, None, "test", None, trace=trace)
    assert len(calls) == 2
    assert not prediction["citations"] and not prediction["answerable"]
    assert trace["validation_error"] == "invalid response"
    assert not score({"answerable": False}, prediction, [], {}, validation_failed=True)[
        "correct_refusal"
    ]
    api.refuse_invalid_output = False
    with pytest.raises(InvalidResponse):
        answer(api, None, "test", None)


def test_local_needs_no_gemini_key(monkeypatch):
    settings = {"context_size": 8192}
    monkeypatch.setattr(
        "src.chatbot.qwen.Qwen", lambda name, options, device: (name, options, device)
    )
    monkeypatch.setattr("src.chatbot.gemini.dotenv_values", lambda *a, **k: {})
    config = {"rag": {"model": MODEL, "provider": "llama_cpp", "llama_cpp": settings}}
    assert create_chatbot(config) == (MODEL, settings, "auto")
    config["rag"]["provider"] = "typo"
    with pytest.raises(ValueError, match="Unknown"):
        create_chatbot(config)


def test_schema_and_invalid_json_retry():
    # No network or model weights needed to check the response contract.
    api = Qwen.__new__(Qwen)
    api.runtime = "stub"
    api.model = MODEL
    api.settings = {"seed": 42, "temperature": 0}
    api.calls = api.in_tokens = api.out_tokens = api.invalid_json = 0

    def reply(request):
        payload = json.loads(request.content)
        assert payload["model"] == "Qwen3.5-4B-Q6_K"
        assert payload["chat_template_kwargs"]["enable_thinking"] is False
        assert payload["response_format"]["schema"] == Plan.model_json_schema()
        assert json.loads(payload["messages"][1]["content"]) == {"question": "Hello?"}
        text = (
            "bad"
            if api.calls == 0
            else Plan(
                intent="out_of_domain", mentions=[], language="en"
            ).model_dump_json()
        )
        return httpx.Response(
            200,
            json={
                "usage": {"prompt_tokens": 50, "completion_tokens": 12},
                "choices": [{"finish_reason": "stop", "message": {"content": text}}],
            },
        )

    with httpx.Client(
        transport=httpx.MockTransport(reply), base_url="http://127.0.0.1"
    ) as client:
        api.client = client
        assert classify(api, "Hello?").intent == "out_of_domain"
    assert api.calls == 2
    assert api.invalid_json == 1
    assert api.usage()["input_tokens"] == 100
    assert api.usage()["estimated_usd"] == api.usage()["external_calls"] == 0


def test_local_does_not_silently_truncate():
    api = Qwen.__new__(Qwen)
    api.model = MODEL
    api.settings = {"seed": 42, "temperature": 0}
    api.calls = api.in_tokens = api.out_tokens = api.invalid_json = 0
    reply = httpx.Response(
        200,
        json={
            "usage": {"prompt_tokens": 50, "completion_tokens": 12},
            "choices": [{"finish_reason": "length"}],
        },
    )
    api.client = SimpleNamespace(post=lambda *args, **kwargs: reply)
    with pytest.raises(RuntimeError, match="truncated"):
        api.generate("test", {}, Plan, routing=True)


def test_separate_judge(tmp_path, monkeypatch):
    config = {"rag": {"model": MODEL, "provider": "llama_cpp"}}
    path = tmp_path / "judge.json"
    with pytest.raises(ValueError, match="judge_model"):
        llm_judge.judge_batch([], [], config, "", path)
    config["evaluation"] = {
        "judge_model": "gemini-3.5-flash-lite",
        "requests_per_minute": 8,
    }
    captured = []

    def stub(model):
        captured.append(model)
        return SimpleNamespace(close=lambda: None, usage=dict, set_rate=captured.append)

    monkeypatch.setattr(llm_judge, "Gemini", stub)
    info = llm_judge.judge_batch([], [], config, "", path)
    assert captured == ["gemini-3.5-flash-lite", 8]
    assert info["model"] == captured[0]
