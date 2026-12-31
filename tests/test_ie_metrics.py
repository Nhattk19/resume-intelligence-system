import json
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest

from src.evaluation.ie_metrics import evaluate


def resume(**changes):
    return {
        "name": None,
        "email": None,
        "phone": None,
        "education": [],
        "experience": [],
        "skills": [],
        "projects": [],
        "certifications": [],
        **changes,
    }


def test_no_credit_for_empty_fields_and_no_matching_across_people():
    gold = {"a": resume(name="Jane"), "b": resume(email="b@example.org")}
    predictions = {"a": resume(email="b@example.org"), "b": resume(name="Jane")}
    result = evaluate(gold, predictions)
    assert result["micro"] == {
        "tp": 0,
        "fp": 2,
        "fn": 2,
        "precision": 0,
        "recall": 0,
        "f1": 0,
    }
    assert result["fields"]["phone"]["exact_count"] == 2
    assert result["fields"]["phone"]["tp"] == 0


def test_normalization_and_strict_equality_are_separate():
    gold = resume(name="Hà Lê", phone="+1 (234) 567-8901", skills=["C++", "Go"])
    prediction = resume(
        name=" HA\u0300   LÊ ", phone="+12345678901", skills=["go", "C++"]
    )
    result = evaluate({"cv": gold}, {"cv": prediction})
    assert result["micro"]["tp"] == 4
    assert result["exact_count"] == 0
    assert result["errors"]["cv"]["name"] == {
        "gold_indices": [],
        "prediction_indices": [],
    }


def test_duplicate_skills_and_ocr_errors_count():
    gold = resume(skills=["Python", "CI/CD", "C++"])
    prediction = resume(skills=["Python", "Python", "Cl/CD", "C"])
    result = evaluate({"cv": gold}, {"cv": prediction})
    field = result["fields"]["skills"]
    assert (field["tp"], field["fp"], field["fn"]) == (1, 3, 2)
    assert field["f1"] == pytest.approx(2 / 7)
    assert result["errors"]["cv"]["skills"] == {
        "gold_indices": [1, 2],
        "prediction_indices": [1, 2, 3],
    }


def test_aggregate_by_field_and_by_group():
    gold = {"a": resume(name="Jane", skills=["A", "B"]), "b": resume(name="John")}
    predictions = {"a": resume(name="Jane", skills=["A"]), "b": resume(name="James")}
    metadata = {"a": {"format": "png", "pages": 1}, "b": {"format": "jpg", "pages": 2}}
    result = evaluate(gold, predictions, metadata)
    assert result["micro"]["f1"] == pytest.approx(4 / 7)
    assert result["macro"]["f1"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert result["by_pages"]["2"]["micro"]["f1"] == 0
    assert result["by_format"]["png"]["micro"]["f1"] == pytest.approx(4 / 5)


def test_match_complete_records_once_and_preserve_highlight_boundaries():
    job = {
        "company": "A",
        "title": "Tester",
        "start_date": None,
        "end_date": None,
        "highlights": ["First.", "Second."],
    }
    other = {**job, "company": "B", "duration_months": 2}
    gold = resume(experience=[job, other])
    reordered = {**job, "duration_months": None, "highlights": ["Second.", "First."]}
    pred = resume(experience=[other, reordered])
    assert evaluate({"a": gold}, {"a": pred})["micro"]["tp"] == 2
    for change in (
        {"highlights": ["First. Second."]},
        {"duration_months": 3},
        {"company": "C"},
    ):
        pred = resume(experience=[job, {**other, **change}])
        scores = evaluate({"a": gold}, {"a": pred})["fields"]["experience"]
        assert (scores["tp"], scores["fp"], scores["fn"]) == (1, 1, 1)


def test_coverage_and_validation():
    gold = {"labeled": resume()}
    result = evaluate(gold, {**gold, "unlabeled": resume(name="Extra")})
    assert result["resumes"] == result["exact_count"] == 1
    assert result["unlabeled_ids"] == ["unlabeled"]
    assert result["micro"]["f1"] == 0
    with pytest.raises(ValueError, match="Missing predictions"):
        evaluate(gold, {})
    with pytest.raises(ValueError, match="Invalid IE record"):
        evaluate(gold, {"labeled": resume(projects=[{"name": "Missing description"}])})
    with pytest.raises(ValueError, match="cannot be empty"):
        evaluate({}, {})


def test_cli_fresh_and_saved(tmp_path):
    labels = tmp_path / "labels"
    labels.mkdir()
    raw = tmp_path / "raw"
    raw.mkdir()
    saved = tmp_path / "predictions"
    saved.mkdir()
    gold = resume(name="Jane Doe", skills=["Go", "Python"])
    (labels / "ie_gold.json").write_text(json.dumps({"sample": gold}))
    (saved / "sample.json").write_text(
        json.dumps(resume(name="Jane Doe", skills=["Go"]))
    )
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((30, 30), "Jane Doe\nSkills: Go")
        pdf.save(raw / "sample.pdf")
    run = Path(__file__).resolve().parents[1] / "run.py"
    cmd = [
        sys.executable,
        run,
        "eval",
        "--labels",
        "labels",
        "--output",
        "metrics.json",
    ]
    for option, folder, mode in (
        ("--input", "raw", "fresh"),
        ("--predictions", "predictions", "saved"),
    ):
        subprocess.run([*cmd, option, folder], cwd=tmp_path, check=True)
        result = json.loads((tmp_path / "metrics.json").read_text())["ie"]
        assert result["source"]["mode"] == mode
        assert result["fields"]["skills"]["recall"] == 0.5
        assert result["micro"]["f1"] == pytest.approx(0.8)
