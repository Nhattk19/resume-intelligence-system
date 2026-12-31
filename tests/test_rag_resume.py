import json
from types import SimpleNamespace

import httpx
import pytest

from src.chatbot.gemini import Gemini, retry_info
from src.chatbot.query_processor import Plan
from src.evaluation import qa_metrics as qa


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setattr(
        "src.chatbot.gemini.dotenv_values", lambda *a, **kw: {"GEMINI_API_KEY": "dummy"}
    )


def test_retry_and_throttle(monkeypatch, key):
    api = Gemini("demo")
    api.set_rate(8)
    now = [0.0]
    monkeypatch.setattr("src.chatbot.gemini.time.monotonic", lambda: now[0])
    monkeypatch.setattr(
        "src.chatbot.gemini.time.sleep",
        lambda delay: now.__setitem__(0, now[0] + delay),
    )
    monkeypatch.setattr("src.chatbot.gemini.random.uniform", lambda a, b: 0)
    busy = httpx.Response(
        429,
        headers={"Retry-After": "2"},
        json={
            "error": {
                "details": [
                    {"retryDelay": "19.5s"},
                    {"violations": [{"quotaId": "RequestsPerMinute"}]},
                ]
            }
        },
    )
    assert retry_info(busy) == (19.5, "RequestsPerMinute")
    ok = httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": Plan(
                                    intent="multi_candidate", mentions=[], language="en"
                                ).model_dump_json()
                            }
                        ]
                    }
                }
            ]
        },
    )
    replies = iter(
        [
            busy,
            ok,
            ok,
            httpx.Response(
                429,
                json={
                    "error": {
                        "details": [{"violations": [{"quotaId": "RequestsPerDay"}]}]
                    }
                },
            ),
        ]
    )
    monkeypatch.setattr(api.client, "post", lambda *a, **kw: next(replies))
    try:
        api.generate("", {}, Plan)
        api.generate("", {}, Plan)
        assert now[0] == 27
        with pytest.raises(RuntimeError, match="RequestsPerDay"):
            api.generate("", {}, Plan)
    finally:
        api.close()


def test_resume_after_interrupted_answer(tmp_path, key, monkeypatch):
    args = SimpleNamespace(
        labels=tmp_path / "labels",
        output=tmp_path / "metrics.json",
        config=tmp_path / "cfg",
        jd=tmp_path / "jd",
    )
    args.labels.mkdir()
    (args.labels / "qa_gold.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "id": i,
                    "question": str(i),
                    "answer": "",
                    "citations": [],
                    "answerable": False,
                }
            )
            + "\n"
            for i in range(3)
        )
    )
    cfg = {"rag": {"model": "gemini-3.5-flash-lite"}}
    engine = SimpleNamespace(
        store=SimpleNamespace(catalog={}, name="test"), close=lambda: None
    )
    monkeypatch.setattr(qa, "Retriever", lambda _: engine)
    called = []

    def answer(api, get_engine, question, jd, ranking, trace):
        called.append(question)
        api.calls += 1
        api.in_tokens += 20
        api.out_tokens += 10
        if len(called) == 2:
            raise RuntimeError("HTTP 429")
        return {"answerable": False, "answer": "Unknown", "citations": []}

    monkeypatch.setattr(qa, "answer", answer)
    with pytest.raises(RuntimeError, match="429"):
        qa.evaluate_cli(args, cfg)
    checkpoint = tmp_path / "metrics.json.checkpoint.json"
    assert len(json.loads(checkpoint.read_text())["results"]) == 1
    assert not args.output.exists()
    with pytest.raises(ValueError, match="Checkpoint"):
        qa.evaluate_cli(args, {"rag": {"model": "changed"}})
    cfg["rag"]["requests_per_minute"] = 4
    qa.evaluate_cli(args, cfg)
    report = json.loads(args.output.read_text())
    assert called == ["0", "1", "1", "2"]
    assert [r["id"] for r in report["results"]] == [0, 1, 2]
    assert report["usage"] == {
        "calls": 4,
        "input_tokens": 80,
        "output_tokens": 40,
        "estimated_usd": 0.000124,
    }
    assert not checkpoint.exists()
