"""Opt-in test with local models and invented PDFs. --live sends synthetic data to Gemini."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pymupdf
import yaml

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, "run.py", *args], cwd=ROOT, check=True)


def smoke(path, live):
    raw = path / "raw"
    raw.mkdir()
    for key, name, skills, project in [
        (
            "demo1",
            "Lina Teston",
            "Python, FastAPI, PostgreSQL",
            "Built a Python web service with FastAPI and PostgreSQL.",
        ),
        (
            "demo2",
            "Remy Demo",
            "Java, Spring Boot",
            "Wrote a Java payment service with Spring Boot.",
        ),
    ]:
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text(
                (50, 60),
                f"{name}\nSoftware Engineer\nSKILLS\n{skills}\nPROJECTS\n{project}\nWorked on a small software development team.",
            )
            pdf.save(raw / f"{key}.pdf")

    config = yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
    config["rag"]["index_dir"] = str(path / "index")
    cfg = path / "config.yaml"
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    run("extract", "--input", raw, "--output", path / "extracted", "--config", cfg)
    run("index", "--input", path / "extracted", "--config", cfg)
    catalog = json.loads((path / "index/catalog.json").read_text(encoding="utf-8"))[
        "resumes"
    ]
    assert set(catalog) == {"demo1", "demo2"}
    if not live:
        return
    jd = path / "role.md"
    jd.write_text(
        "Backend developer.\n## Requirements\n- Python\n- FastAPI\n## Preferred\n- PostgreSQL",
        encoding="utf-8",
    )
    questions = [
        "What programming language does Lina Teston use?",
        "Which candidates list Java?",
        "Compare Lina Teston and Remy Demo by programming language.",
        "Who is the best match for the job description?",
        "What is the capital of France?",
        "Where was Lina Teston born?",
    ]
    inputs, outputs = path / "q.jsonl", path / "answers.jsonl"
    inputs.write_text(
        "".join(
            json.dumps({"id": i, "question": q}) + "\n" for i, q in enumerate(questions)
        ),
        encoding="utf-8",
    )
    run("ask", "--questions", inputs, "--config", cfg, "--jd", jd, "--output", outputs)
    rows = [
        json.loads(line) for line in outputs.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == len(questions)
    for i, row in enumerate(rows):
        print(questions[i], row["answer"])
        assert row["id"] == i and row["answerable"] == (i < 4)
        assert bool(row["citations"]) == row["answerable"]
        for citation in row["citations"]:
            pages = catalog[citation["resume_id"]]["pages"]
            assert 1 <= citation["page"] <= len(pages)
            assert (
                citation["quote"] and citation["quote"] in pages[citation["page"] - 1]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Calls Gemini API and may incur charges"
    )
    with TemporaryDirectory() as tmp:
        smoke(Path(tmp), parser.parse_args().live)
