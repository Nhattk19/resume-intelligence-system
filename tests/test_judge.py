import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
import yaml
from pydantic import ValidationError

import run
from src.chatbot.gemini import Gemini, InvalidResponse
from src.chatbot.generator import Claim, Draft
from src.chatbot.query_processor import Plan
from src.evaluation import judge_validation as human
from src.evaluation import llm_judge as judge
from src.evaluation.qa_metrics import aggregate


def verdict(score=73, ref="C1"):
    return judge.Judgment(
        answer_correctness=score,
        missing_facts=[],
        incorrect_facts=[],
        unsupported_claims=[],
        citation_evaluations=[judge.Support(citation_id=ref, support="supported")],
        justification="Evidence verified.",
    )


def test_score_and_citations():
    for bad in [-1, 101, 0.5, True, "90"]:
        with pytest.raises(ValidationError):
            verdict(bad)
    for good in [0, 1, 37, 89, 100]:
        assert verdict(good).answer_correctness == good
    api = SimpleNamespace(generate=lambda *a, **k: verdict(ref="C2"))
    with pytest.raises(InvalidResponse):
        judge.judge_one(api, "test", {"predicted_citations": [{"citation_id": "C1"}]})
    metrics = aggregate(
        [
            {
                "judge": verdict().model_dump(),
                "scores": {
                    "retrieval": {"mrr": 1},
                    "valid_citations": 1,
                    "citations": 1,
                },
            },
            {"scores": {"correct_refusal": True}},
        ]
    )
    assert metrics["qa"]["answer_correctness"] == 73
    assert metrics["qa"]["citation_support"] == 1
    assert (
        "answer_token_f1" not in metrics["qa"]
        and "answer_exact_match" not in metrics["qa"]
    )


def test_human_validation(tmp_path):
    path = tmp_path / "labels.jsonl"
    rows = [
        {"id": i, "answerable": True, "answer": "a", "question": "q", "citations": []}
        for i in range(15)
    ]
    results = [
        {"id": i, "prediction": {"answer": "A"}, "judge": {"answer_correctness": i + 3}}
        for i in range(15)
    ]
    human.prepare(path, rows, results)
    samples = list(map(json.loads, path.read_text().splitlines()))
    assert len(samples) == 12 and "judge" not in samples[0]
    assert human.validate(path, rows, results)["status"] == "pending"
    for sample in samples:
        sample["human_score"] = sample["id"]
    path.write_text("".join(json.dumps(r) + "\n" for r in samples))
    human.prepare(path, rows, results)
    stats = human.validate(path, rows, results)
    assert (
        stats["status"] == "complete"
        and stats["mae"] == 3
        and stats["spearman_correlation"] == pytest.approx(1)
    )
    assert stats["agreement_at_5"] == 1
    results[samples[0]["id"]]["prediction"]["answer"] = "changed"
    assert human.validate(path, rows, results)["rated"] == 11
    assert human.compare([0, 0], [2, 8])["spearman_correlation"] is None


def test_judge_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.chatbot.gemini.dotenv_values", lambda *a, **k: {"GEMINI_API_KEY": "test"}
    )
    calls = []

    def generate(self, prompt, data, schema, judging):
        calls.append(data["question"])
        if len(calls) == 2:
            raise RuntimeError("429")
        return verdict()

    monkeypatch.setattr(Gemini, "generate", generate)
    rows = [
        {
            "id": i,
            "question": str(i),
            "answer": "a",
            "answerable": i != 2,
            "citations": [],
        }
        for i in range(3)
    ]
    results = [
        {
            "id": i,
            "prediction": {
                "answerable": True,
                "answer": "a",
                "citations": [{"quote": "a"}],
            },
        }
        for i in range(3)
    ]

    def check():
        return judge.judge_batch(
            rows, results, {"rag": {"model": "test"}}, "", tmp_path / "judge.json"
        )

    with pytest.raises(RuntimeError):
        check()
    assert check()["questions"] == 2
    assert calls == ["0", "1", "1"]
    rows[0]["answer"] = "b"
    with pytest.raises(ValueError, match="checkpoint"):
        check()


def test_all_cli(tmp_path, monkeypatch):
    """Use temporary input and isolated Qdrant, with stubbed encoders and Gemini."""
    import numpy as np
    from tokenizers import Tokenizer, models, pre_tokenizers

    class Encoder:
        def __init__(self, threads, device):
            self.tokenizer = Tokenizer(
                models.WordLevel({"<unk>": 0}, unk_token="<unk>")
            )
            self.tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()

        def encode(self, texts):
            return np.ones((len(texts), 1024))

    for mod in ("src.indexing.vector_store", "src.retrieval.retriever"):
        monkeypatch.setattr(mod + ".Embedding", Encoder)
    monkeypatch.setattr(
        "src.retrieval.retriever.Reranker",
        lambda n, device: SimpleNamespace(rank=lambda q, h: h),
    )
    monkeypatch.setattr(
        "src.chatbot.gemini.dotenv_values", lambda *a, **kw: {"GEMINI_API_KEY": "test"}
    )
    calls = []

    def generate(self, system, data, schema, **kw):
        calls.append(schema)
        if schema is judge.Judgment:
            assert data["claims"][0]["citation_ids"] == ["C1"]
            assert "reference_answer" in data and "scores" not in data
            return verdict(87)
        assert "reference_answer" not in data
        if schema is Plan:
            return Plan(
                intent="single_candidate", mentions=["Lina Teston"], language="en"
            )
        return Draft(
            answerable=True, claims=[Claim(text="Python", evidence_ids=["E1"])]
        )

    monkeypatch.setattr(Gemini, "generate", generate)
    config = yaml.safe_load((run.ROOT / "configs/config.yaml").read_text())
    config["rag"]["index_dir"] = str(tmp_path / "index")
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.chdir(tmp_path)
    for p in ("data/raw", "labels", "configs"):
        Path(p).mkdir(parents=True)
    Path("configs/config.yaml").write_text(yaml.safe_dump(config))
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text(
            (30, 50),
            "Lina Teston\nSoftware Engineer\nSkills: Python\nBuilt web services for the travel industry.",
        )
        pdf.save("data/raw/demo.pdf")

    def cli(cmd):
        monkeypatch.setattr(sys, "argv", ["run.py"] + cmd.split())
        assert run.main() == 0

    cli("extract --input data/raw --output extracted")
    record = json.loads(Path("extracted/demo.json").read_text())
    Path("labels/ie_gold.json").write_text(json.dumps({"demo": record}))
    Path("labels/qa_gold.jsonl").write_text(
        json.dumps(
            {
                "id": 1,
                "question": "Which language does Lina Teston use?",
                "answer": "Python",
                "answerable": True,
                "citations": [{"resume_id": "demo", "page": 1, "quote": "Python"}],
            }
        )
    )
    cli("eval --labels labels/ --output metrics.json")
    data = json.loads(Path("metrics.json").read_text(encoding="utf-8"))
    assert data["ie"]["micro"]["f1"] == 1 and data["retrieval"]["mrr"] == 1
    assert data["qa"]["answer_correctness"] == 87
    assert data["judge"]["human_validation"]["status"] == "pending"
    assert not Path("index/catalog.json").exists()
    cli(
        "eval --task validate --predictions metrics.json --labels labels/ --output reviewed.json --answers answers.jsonl"
    )
    assert set(json.loads(Path("answers.jsonl").read_text())) == {
        "id",
        "answerable",
        "answer",
        "citations",
    }
    assert calls == [Plan, Draft, judge.Judgment]
    cli(
        "eval --task judge --predictions metrics.json --labels labels/ --output rescored.json"
    )
    assert calls == [Plan, Draft, judge.Judgment, judge.Judgment]
    assert (
        json.loads(Path("rescored.json").read_text(encoding="utf-8"))["qa"][
            "answer_correctness"
        ]
        == 87
    )
