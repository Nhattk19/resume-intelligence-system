import json
import sys
from pathlib import Path

import numpy as np
import pymupdf
import pytest
import yaml
from tokenizers import Tokenizer, models, pre_tokenizers

import run
from src.evaluation.evaluator import evaluation_index
from src.indexing import sources, vector_store


def write_pdf(path, language):
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text(
            (40, 40), f"Demo Person\nDeveloper\nSkills: {language}\nBuilt web services."
        )
        pdf.save(path)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    class Encoder:
        def __init__(self, threads, device):
            self.tokenizer = Tokenizer(models.WordLevel({"?": 0}, unk_token="?"))
            self.tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()

        def encode(self, texts):
            return np.ones((len(texts), 1024))

    monkeypatch.setattr(vector_store, "Embedding", Encoder)
    config = yaml.safe_load(
        (run.ROOT / "configs/config.yaml").read_text(encoding="utf-8")
    )
    config["rag"]["index_dir"] = str(tmp_path / "index")
    raw = tmp_path / "raw"
    raw.mkdir()
    write_pdf(raw / "demo.pdf", "Python")
    export = tmp_path / "extracted"
    monkeypatch.setattr(
        sys, "argv", ["run.py", "extract", "--input", str(raw), "--output", str(export)]
    )
    assert run.main() == 0
    return raw, export, config, tmp_path / "checkpoint.json"


def unexpected(*args, **kwargs):
    pytest.fail("Unexpected preprocessing or embedding")


def test_reuse_main_and_resume(corpus, monkeypatch):
    raw, export, config, checkpoint = corpus
    monkeypatch.setattr(sources, "process", unexpected)
    monkeypatch.setattr(sources, "extract", unexpected)
    vector_store.build(export, config)
    monkeypatch.setattr(vector_store, "Embedding", unexpected)
    assert evaluation_index(raw, config, checkpoint)[2] == "cached_index"
    base = Path(config["rag"]["index_dir"])
    assert not (base / "evaluation").exists()
    name = sources.read_json(base / "catalog.json")["collection"]
    checkpoint.write_text(json.dumps({"signature": {"collection": name}}))
    assert evaluation_index(raw, config, checkpoint)[2] == "cached_index"
    config["pdf_dpi"] += 1
    with pytest.raises(ValueError, match="Checkpoint"):
        evaluation_index(raw, config, checkpoint)


def test_reuse_export_on_chunk_change(corpus, monkeypatch):
    raw, export, config, checkpoint = corpus
    vector_store.build(export, config)
    before = (raw.parent / "index/catalog.json").read_bytes()
    config["rag"]["chunk_size"] += 1
    monkeypatch.setattr(sources, "process", unexpected)
    monkeypatch.setattr(sources, "extract", unexpected)
    assert evaluation_index(raw, config, checkpoint)[2] == "cached_export"
    monkeypatch.setattr(vector_store, "Embedding", unexpected)
    assert evaluation_index(raw, config, checkpoint)[2] == "cached_index"
    assert (raw.parent / "index/catalog.json").read_bytes() == before


def test_changed_corpus_keeps_private_index(corpus):
    raw, _export, config, checkpoint = corpus
    vector_store.build(raw, config)
    before = (raw.parent / "index/catalog.json").read_bytes()
    write_pdf(raw / "demo.pdf", "Java")
    local, _, mode = evaluation_index(raw, config, checkpoint)
    assert mode == "fresh"
    catalog = sources.read_json(Path(local["rag"]["index_dir"]) / "catalog.json")
    assert "Java" in catalog["resumes"]["demo"]["pages"][0]
    assert (raw.parent / "index/catalog.json").read_bytes() == before


def test_damaged_export_falls_back_to_raw(corpus):
    raw, export, config, checkpoint = corpus
    (export / "demo.json").write_text("{}")
    assert evaluation_index(raw, config, checkpoint)[2] == "fresh"
