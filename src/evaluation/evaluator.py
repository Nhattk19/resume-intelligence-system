"""One-command evaluation and offline human review of frozen predictions."""

import json
import time
from contextlib import closing
from pathlib import Path
from statistics import mean

from src.indexing.models import ROOT
from src.indexing.sources import (
    documents,
    export_signature,
    has_raw,
    raw_signature,
    read_json,
)
from src.indexing.vector_store import Store, build_documents, index_signature

from . import ie_metrics, judge_validation, qa_metrics
from .ie_metrics import fingerprint
from .llm_judge import judge_batch

METHOD = {
    "retrieval": "Macro Recall@3 and reciprocal rank over distinct reranked (resume_id, page) pairs for answerable questions. A miss scores zero.",
    "answer_correctness": "Mean independent Gemini score (integer 0 to 100) over answerable questions including false refusals. Same model as generator, subject to self-preference bias.",
    "citation_accuracy": "Fraction of predicted citations on reference pages with verbatim page text, over answerable questions.",
    "citation_coverage": "Fraction of answerable questions with at least one valid citation.",
    "citation_support": "Fraction labeled supported among all predicted citations for answerable questions. Partial, unsupported and contradicted do not count as fully supported. Use claim links when available, otherwise compare to the answer.",
    "correct_refusal_rate": "Fraction of unanswerable questions with answerable=false and no citations.",
    "human_validation": "Blind 0-100 ratings. MAE in points, fractions within 5 and 10 points, Spearman with average ranks for ties. Null for unavailable or undefined scores.",
}


def matching_index(rag, signature, collection):
    path = ROOT / rag["index_dir"]
    if not (path / "catalog.json").is_file() or not (path / "qdrant").is_dir():
        return False
    try:
        data = read_json(path / "catalog.json")
        if (
            data.get("signature") != signature
            or (collection and data["collection"] != collection)
            or data["resumes_sha256"] != fingerprint(data["resumes"])
        ):
            return False
        with closing(Store(rag)):
            return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def evaluation_index(folder, config, checkpoint):
    """Never replace the grader's index. Reuse only matching inputs and settings."""
    rag = config["rag"]
    source = raw_signature(folder, config)
    signature = index_signature(source, rag)
    base = ROOT / rag["index_dir"]
    path = base / "evaluation" / signature[:16]
    local = {**config, "rag": {**rag, "index_dir": str(path)}}
    collection = (
        read_json(checkpoint)["signature"]["collection"]
        if checkpoint.exists()
        else None
    )
    for candidate in (config, local):
        if matching_index(candidate["rag"], signature, collection):
            print(
                f"[eval] Reusing IE and index: {candidate['rag']['index_dir']}",
                flush=True,
            )
            return candidate, source, "cached_index"
    if collection:
        raise ValueError(
            "Checkpoint index changed or missing. Choose a new --output path."
        )

    export = folder.parent / "extracted"
    records = None
    try:
        if export_signature(export) == source and not has_raw(export):
            records = list(documents(export, config))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"[eval] Ignoring invalid export: {exc}", flush=True)
    if records:
        print("[eval] Reusing extracted CVs. Building evaluation index.", flush=True)
        mode = "cached_export"
    else:
        print("[eval] No matching cache. Processing raw CVs once.", flush=True)
        records = documents(folder, config)
        mode = "fresh"
    build_documents(records, local, source=source)
    return local, source, mode


def full_index(args, config, checkpoint):
    local, signature, mode = evaluation_index(args.input, config, checkpoint)
    path = ROOT / local["rag"]["index_dir"]
    catalog = read_json(path / "catalog.json")["resumes"]
    predictions = {k: v["ie"] for k, v in catalog.items()}
    metadata = {
        k: ie_metrics.source_metadata(
            Path(v["source_file"]), set(v["methods"]), len(v["pages"])
        )
        for k, v in catalog.items()
    }
    ie = ie_metrics.report(
        read_json(args.labels / "ie_gold.json"),
        predictions,
        metadata,
        {"mode": mode, "config": config, "corpus_sha256": signature},
    )
    return local, ie


def load_predictions(path, rows):
    saved = read_json(path)
    results = saved.get("results", [])
    if [r["id"] for r in results] != [r["id"] for r in rows]:
        raise ValueError("Saved predictions must match QA labels in ID and order")
    if saved.get("labels_sha256", fingerprint(rows)) != fingerprint(rows):
        raise ValueError("QA labels have changed since this evaluation")
    return saved


def refresh_scores(saved, rows, config):
    base = ROOT / config["rag"]["index_dir"]
    paths = [base / "catalog.json", *(base / "evaluation").glob("*/catalog.json")]
    catalog = next(
        (
            c
            for c in (read_json(p) for p in paths if p.is_file())
            if c["collection"] == saved["collection"]
        ),
        None,
    )
    if catalog is None:
        raise ValueError("Saved predictions refer to a different source index")
    for row, result in zip(rows, saved["results"], strict=True):
        ranking = [tuple(item) for item in result["ranked_pages"]]
        result["scores"] = qa_metrics.score(
            row,
            result["prediction"],
            ranking,
            catalog["resumes"],
            validation_failed="validation_error" in result,
        )
        result.pop("judge", None)
        result.pop("judge_seconds", None)
    return saved


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def export_answers(path, results):
    lines = []
    for result in results:
        p = result["prediction"]
        row = {
            "id": result["id"],
            **{key: p[key] for key in ("answer", "citations", "answerable")},
        }
        lines.append(json.dumps(row, ensure_ascii=False))
    save(path, "\n".join(lines) + "\n")


def evaluate_cli(args, config):
    start = time.monotonic()
    reviews = args.reviews or args.labels / "judge_validation.jsonl"
    protected = {
        p.resolve()
        for p in [args.predictions, args.jd, args.config, reviews, ROOT / ".env"]
        if p
    }
    for path in (args.output, args.answers):
        if path and (
            path.resolve() in protected
            or path.resolve().is_relative_to(args.labels.resolve())
        ):
            raise ValueError("Use separate files for inputs and evaluation outputs")
    if reviews.resolve() in {
        p.resolve()
        for p in (
            args.labels / "qa_gold.jsonl",
            args.labels / "ie_gold.json",
            ROOT / ".env",
        )
    }:
        raise ValueError("Use a dedicated review JSONL file")
    if args.answers and args.answers.resolve() == args.output.resolve():
        raise ValueError("Use a separate JSONL file for answers")
    rows = qa_metrics.load_labels(args.labels / "qa_gold.jsonl")
    rag_checkpoint = args.output.with_name(args.output.name + ".checkpoint.json")
    judge_checkpoint = args.output.with_name(
        args.output.name + ".judge.checkpoint.json"
    )
    ie = None
    if args.task in {"judge", "validate"}:
        report = load_predictions(args.predictions, rows)
        if args.task == "judge":
            report = refresh_scores(report, rows, config)
        elif "judge" not in report:
            raise ValueError("Validation requires a report with completed judgments")
    else:
        if args.task == "all":
            config, ie = full_index(args, config, rag_checkpoint)
        report = qa_metrics.evaluate_cli(args, config, finalize=False)
    results = report["results"]
    if args.answers:
        export_answers(args.answers, results)
    if not args.reviews and reviews.exists():
        # Never overwrite a review sheet or carry ratings over to a different answer.
        current = {
            row["id"]: result["prediction"]
            for row, result in zip(rows, results, strict=True)
        }
        samples = [
            json.loads(line)
            for line in reviews.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        if any(current.get(s["id"]) != s.get("prediction") for s in samples):
            suffix = fingerprint([rows, list(current.values())])[:12]
            reviews = reviews.with_name(f"judge_validation_{suffix}.jsonl")
    reviews.parent.mkdir(parents=True, exist_ok=True)
    judge_validation.prepare(reviews, rows, results)
    if args.task != "validate":
        jd = args.jd.read_text(encoding="utf-8-sig") if args.jd.exists() else ""
        judge = judge_batch(rows, results, config, jd, judge_checkpoint)
        report.update(qa_metrics.aggregate(results))
        if ie is not None:
            report["ie"] = ie
        report["judge"] = judge
        report["labels_sha256"] = fingerprint(rows)
        report["method"] = METHOD.copy()
        if report.get("model") != judge["model"]:
            report["method"]["answer_correctness"] = (
                "Mean independent Gemini score (integer 0 to 100) over answerable "
                "questions including false refusals. Judge differs from generator."
            )
        rag_usage = report["usage"].get("rag", report["usage"])
        report["usage"] = {
            "rag": rag_usage,
            "judge": judge["usage"],
            "combined_estimated_usd": round(
                rag_usage["estimated_usd"] + judge["usage"]["estimated_usd"], 8
            )
            if "estimated_usd" in rag_usage and "estimated_usd" in judge["usage"]
            else None,
        }
        judge_times = [r["judge_seconds"] for r in results if "judge_seconds" in r]
        report["latency"] = {
            "rag_mean_seconds": mean(r["seconds"] for r in results),
            "judge_mean_seconds": mean(judge_times) if judge_times else None,
            "judge_total_seconds": round(sum(judge_times), 3),
            "current_invocation_seconds": round(time.monotonic() - start, 3),
        }
    report["judge"]["human_validation"] = judge_validation.validate(
        reviews, rows, results
    )
    print(f"Manual ratings: {reviews}", flush=True)
    save(args.output, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if args.task in {"all", "rag"}:
        rag_checkpoint.unlink(missing_ok=True)
    if args.task != "validate":
        judge_checkpoint.unlink(missing_ok=True)
    print(
        json.dumps(
            {k: report[k] for k in ("retrieval", "qa", "judge", "usage", "latency")},
            indent=2,
        )
    )
