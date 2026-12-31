"""No API keys, model downloads, real resumes or evaluation labels required."""

import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from src.chatbot.citation import assemble, evidence
from src.chatbot.gemini import Gemini, InvalidResponse
from src.chatbot.generator import Claim, Draft, answer, ask_cli
from src.chatbot.query_processor import Plan
from src.indexing.chunker import chunks
from src.indexing.vector_store import Store, build
from src.retrieval.retriever import criteria, resolve


def tokenizer():
    t = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return t


def doc(key, *pages):
    return {
        "resume_id": key,
        "pages": [
            {"page": i, "source_file": f"{key}.pdf", "text": s}
            for i, s in enumerate(pages, 1)
        ],
    }


def test_chunk_offsets_and_page_boundary():
    source = doc("k", "A B C D E F G", "Ứng viên\nlập trình")
    hits = list(chunks(source, tokenizer(), 4, 1))
    assert [p["text"] for p in hits] == ["A B C D", "D E F G", "Ứng viên\nlập trình"]
    assert [p["page"] for p in hits] == [1, 1, 2]
    with pytest.raises(ValueError):
        list(chunks(source, tokenizer(), 4, 4))


def test_index_filter_and_replacement(tmp_path, monkeypatch):
    class Encoder:
        def __init__(self, threads, device):
            self.tokenizer = tokenizer()

        def encode(self, texts):
            return np.ones((len(texts), 1024))

    cfg = {
        "cpu_threads": 1,
        "rag": {"index_dir": str(tmp_path), "chunk_size": 50, "overlap": 5},
    }
    data = [(doc(k, "Python"), {"name": k}) for k in ("one", "two")]
    monkeypatch.setattr("src.indexing.vector_store.Embedding", Encoder)
    monkeypatch.setattr("src.indexing.vector_store.documents", lambda *a: data)
    for _ in range(2):
        build(tmp_path, cfg)
        store = Store(cfg["rag"])
        try:
            assert len(store.catalog) == len(data)
            hits = store.search(np.ones(1024), "one", 20)
            assert len(hits) == 1 and hits[0]["resume_id"] == "one"
            assert len(store.client.get_collections().collections) == 1
        finally:
            store.close()
        data.pop()


def test_identity():
    plan = Plan(intent="single_candidate", mentions=["An Do"], language="vi")
    catalog = {"unrelated": {"name": None, "pages": ["An Đỗ\nPython"]}}
    assert resolve(catalog, plan) == ["unrelated"]
    catalog["copy"] = catalog["unrelated"]
    assert not resolve(catalog, plan)
    assert not resolve({"An Do": {"name": None, "pages": ["Python"]}}, plan)


def test_citations_validate_page_and_both_sides():
    catalog = {"a": {"name": "A", "pages": ["x", "  Data engineer"]}}
    hit = list(chunks(doc("a", "x", "  Data engineer"), tokenizer()))[-1]
    items, refs = evidence(catalog, [hit, hit])
    assert len(items) == 1
    draft = Draft(
        answerable=True, claims=[Claim(text="Engineer", evidence_ids=["E1", "E1"])]
    )
    result = assemble(draft, catalog, refs, ["a"])
    assert result["citations"] == [
        {"resume_id": "a", "page": 2, "quote": "Data engineer"}
    ]
    with pytest.raises(InvalidResponse):
        assemble(draft, catalog, refs, ["a", "b"])
    draft.claims[0].evidence_ids = ["X"]
    with pytest.raises(InvalidResponse):
        assemble(draft, catalog, refs, [])
    with pytest.raises(ValueError):
        evidence(catalog, [dict(hit, text="Altered")])


class Stub:
    def __init__(self, intent, names, draft=None):
        self.plan = Plan(intent=intent, mentions=names, language="vi")
        self.draft = draft
        self.calls = []

    def generate(self, prompt, data, schema, routing=False):
        self.calls.append(data)
        return self.plan if routing else self.draft

    def close(self):
        pass


def test_ood_jsonl_no_index(tmp_path, monkeypatch):
    api = Stub("out_of_domain", [])
    monkeypatch.setattr("src.chatbot.generator.create_chatbot", lambda config: api)
    path = tmp_path / "input"
    path.write_text(
        '{"id":42,"question":"Hi","extra":"ignore"}\n{"id":"02","question":"Hello"}'
    )
    args = SimpleNamespace(
        questions=path, output=tmp_path / "out", jd=tmp_path / "absent"
    )
    ask_cli(args, {"rag": {"model": "test"}})
    rows = [json.loads(s) for s in args.output.read_text(encoding="utf8").splitlines()]
    assert [r["id"] for r in rows] == [42, "02"]
    assert all(not r["answerable"] and r["citations"] == [] for r in rows)
    assert api.calls == [{"question": "Hi"}, {"question": "Hello"}]


@pytest.mark.parametrize(
    "intent", ["single_candidate", "multi_candidate", "comparison", "job_matching"]
)
def test_domain_routes(tmp_path, intent):
    catalog = {k: {"name": k, "pages": [k + " Python"]} for k in ("An", "Binh")}
    names = {"single_candidate": ["An"], "comparison": ["An", "Binh"]}.get(intent, [])
    jd = tmp_path / "jd"
    if intent == "job_matching":
        jd.write_text("Python developer")

    def retrieve(q, keys, job):
        assert keys == (names or list(catalog))
        return [next(chunks(doc(k, *catalog[k]["pages"]), tokenizer())) for k in keys]

    engine = SimpleNamespace(store=SimpleNamespace(catalog=catalog), retrieve=retrieve)
    api = Stub(intent, names, Draft(answerable=False, claims=[]))
    result = answer(api, lambda: engine, "An Binh", jd)
    assert not result["answerable"] and not result["citations"]
    assert ("job_description" in api.calls[-1]) == (intent == "job_matching")
    assert len(api.calls) == 2


def test_gemini_transient_error_then_success(monkeypatch):
    monkeypatch.setattr(
        "src.chatbot.gemini.dotenv_values",
        lambda *a, **kw: {"GEMINI_API_KEY": "test-only"},
    )
    monkeypatch.setattr("src.chatbot.gemini.time.sleep", lambda _: None)
    client = Gemini("gemini-3.5-flash-lite")
    calls = []
    plan = Plan(intent="out_of_domain", mentions=[], language="vi")

    def post(url, json):
        calls.append(json)
        if len(calls) == 1:
            raise httpx.ReadTimeout("Timeout")
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"parts": [{"text": plan.model_dump_json()}]}}
                ],
                "usageMetadata": {"promptTokenCount": 50, "totalTokenCount": 70},
            },
        )

    monkeypatch.setattr(client.client, "post", post)
    try:
        assert (
            client.generate("prompt", {"question": "Hello"}, Plan, routing=True) == plan
        )
        assert len(calls) == 2
        assert client.in_tokens == 50 and client.out_tokens == 20
        assert "test-only" not in str(calls)
    finally:
        client.close()


def test_missing_key(monkeypatch):
    monkeypatch.setattr("src.chatbot.gemini.dotenv_values", lambda *a, **kw: {})
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        Gemini("gemini-3.5-flash-lite")


def test_rerank_precedes_per_person_limit():
    from src.retrieval.retriever import Retriever

    engine = Retriever.__new__(Retriever)
    engine.rag = {"retrieve_k": 20, "rerank_k": 5, "per_candidate": 1}
    engine.encoder = SimpleNamespace(encode=lambda texts: [1])
    engine.store = SimpleNamespace(
        search=lambda v, k, n: [
            {"resume_id": k, "text": t, "chunk_id": k + t} for t in ("low", "high")
        ]
    )
    engine.reranker = SimpleNamespace(rank=lambda q, ps: list(reversed(ps)))
    chosen = engine.retrieve("question", ["a", "b", "c"], "")
    assert [p["resume_id"] for p in chosen] == ["a", "b", "c"]
    assert [p["text"] for p in chosen] == ["high"] * 3


def test_dynamic_requirements():
    assert criteria("# Role\n## Yêu cầu\n- Rust\n- Linux\n## Benefits\n- Laptop") == [
        "Rust",
        "Linux",
    ]
    assert criteria("Must know Java.") == ["Must know Java."]
