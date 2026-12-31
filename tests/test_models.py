import shutil
from pathlib import Path

import pytest
import yaml

from src.document_processing.ocr import ROOT, verify_models


def config():
    return yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))


def test_bundled_models(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    detection, recognition = verify_models(config())
    assert Path(detection).parent == Path(recognition).parent == ROOT / "models/ocr"


def test_bad_model_files(tmp_path):
    local = config()
    shutil.copytree(ROOT / "models/ocr", tmp_path / "models/ocr")
    shutil.copyfile(ROOT / "models/checksums.json", tmp_path / "models/checksums.json")
    local["model_dir"] = str(tmp_path / "models/ocr")
    path = Path(local["model_dir"]) / local["recognition_model"] / "inference.json"
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_models(local)
    path.unlink()
    with pytest.raises(FileNotFoundError, match="Missing OCR file"):
        verify_models(local)
