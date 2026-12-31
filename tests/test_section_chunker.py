"""Synthetic fixtures only. No credentials, real CVs or gold labels."""

from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from src.chatbot.citation import evidence
from src.indexing.chunker import chunks
from src.indexing.section_chunker import section_chunks
from src.indexing.vector_store import Store, build_documents, index_settings
from src.retrieval.retriever import Retriever


@pytest.fixture
def tokenizer():
    t = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return t


def document(*texts):
    return {
        "resume_id": "demo",
        "pages": [
            {"page": n, "text": text, "source_file": "demo.pdf"}
            for n, text in enumerate(texts, 1)
        ],
    }


def test_page_text_preserved_and_citable(tokenizer):
    texts = [
        "  An Đỗ\r\n• Technical Skills: Java\nPROJECTS\nA\n",
        "Employment History (continued)\nPart B\nSkills: C#",
    ]
    hits = list(section_chunks(document(*texts), tokenizer))
    assert [h["section"] for h in hits] == [
        "header",
        "skills",
        "projects",
        "experience",
        "skills",
    ]
    assert len({h["chunk_id"] for h in hits}) == 5
    assert [h["page"] for h in hits] == [1, 1, 1, 2, 2]
    assert all(h["strategy"] == "section" for h in hits)
    assert all(texts[h["page"] - 1][h["start"] : h["end"]] == h["text"] for h in hits)
    items, refs = evidence({"demo": {"name": "An Đỗ", "pages": texts}}, hits)
    assert len(items) == len(refs) == 5
    assert "Technical Skills: Java" in items[1]["text"]


def test_overlap_only_inside_long_section(tokenizer):
    doc = document("Experience\nA B C D E F\nEducation\nBA")
    hits = list(section_chunks(doc, tokenizer, size=4, overlap=1))
    assert [h["text"] for h in hits] == [
        "Experience\nA B C",
        "C D E F",
        "Education\nBA",
    ]
    assert hits[0]["end"] > hits[1]["start"]
    assert hits[1]["end"] < hits[2]["start"]


def test_unknown_heading_falls_back_without_loss(tokenizer):
    doc = document("EXPER1ENCE\nA B C D E F G", "   ", "a b c d")
    actual = list(section_chunks(doc, tokenizer, 4, 1))
    expected = list(chunks(doc, tokenizer, 4, 1))
    assert actual == [dict(h, section="unknown", strategy="section") for h in expected]


def test_successive_headings_keep_offsets_and_blocks(tokenizer):
    lines = ["PROJECTS", "Skills", "SQL", "Skills: API", "Summary", "hello"]
    doc = document("\n".join(lines))
    doc["pages"][0]["blocks"] = [{"order": i, "text": s} for i, s in enumerate(lines)]
    hits = list(section_chunks(doc, tokenizer))
    assert [h["block_orders"] for h in hits] == [[0], [1, 2], [3], [4, 5]]
    assert [h["section"] for h in hits] == ["projects", "skills", "skills", "other"]


def test_bad_window_and_page_rejected(tokenizer):
    doc = document("Skills\nSQL")
    with pytest.raises(ValueError):
        list(section_chunks(doc, tokenizer, 3, 3))
    doc["pages"][0]["page"] = 2
    with pytest.raises(ValueError):
        list(section_chunks(doc, tokenizer))


def test_index_isolation_and_search(tmp_path, tokenizer, monkeypatch):
    class LocalEncoder:
        def __init__(self, threads, device):
            self.tokenizer = tokenizer

        def encode(self, texts):
            return np.ones((len(texts), 1024))

    monkeypatch.setattr("src.indexing.vector_store.Embedding", LocalEncoder)
    rag = {"index_dir": str(tmp_path), "chunk_size": 256, "overlap": 48}
    settings = {**rag, "chunk_strategy": "section"}
    assert index_settings(rag) == index_settings({**rag, "chunk_strategy": "token"})
    with pytest.raises(ValueError):
        index_settings({**rag, "chunk_strategy": "missing"})
    data = [(document("Skills: Python\nProjects\nDemo"), {"name": "An"})]
    build_documents(data, {"cpu_threads": 1, "rag": settings})
    with pytest.raises(ValueError, match="incompatible"):
        Store(rag)
    with closing(Store(settings)) as store:
        hits = store.search(np.ones(1024), "demo", 20)
        assert {h["section"] for h in hits} == {"skills", "projects"}


@pytest.mark.parametrize(
    "limit, sizes, expected",
    [
        (5, [12], [5]),
        (10, [8], [8]),
        (10, [12, 7], [10, 7]),
        (10, [12, 7, 5], [2, 2, 2]),
    ],
)
def test_limit_per_resume_after_global_ranking(limit, sizes, expected):
    engine = Retriever.__new__(Retriever)
    engine.rag = {"retrieve_k": 20, "rerank_k": limit, "per_candidate": 2}
    engine.encoder = SimpleNamespace(encode=lambda texts: [None])
    engine.reranker = SimpleNamespace(rank=lambda query, hits: hits)

    def search(vector, key, count):
        return [
            {"resume_id": key, "page": i + 1, "chunk_id": f"{key}:{i}"}
            for i in range(min(count, sizes[key]))
        ]

    engine.store = SimpleNamespace(search=search)
    ranking = []
    keys = list(range(len(sizes)))
    result = engine.retrieve("query", keys, "", ranking=ranking)
    assert len(ranking) == sum(sizes)
    assert [sum(p["resume_id"] == k for p in result) for k in keys] == expected
    assert engine.last_timings["kept_counts"] == expected
