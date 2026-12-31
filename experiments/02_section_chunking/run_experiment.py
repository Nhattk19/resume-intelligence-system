"""Evaluate section-based chunking with up to ten passages per resume."""

import argparse
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import mean, median

import yaml

OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.ie_metrics import fingerprint
from src.evaluation.llm_judge import PROMPT
from src.evaluation.qa_metrics import load_labels
from src.indexing.chunker import chunks
from src.indexing.sources import read_json
from src.indexing.vector_store import build_documents, index_settings

CONFIG = ROOT / "configs/experiment_section.yaml"
LIMIT = 10
PENDING_STATS = ROOT / "outputs/section/chunk_statistics.json"


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


def baseline_source(baseline, config):
    source = baseline["ie"]["source"]
    original = source["config"]
    expected = {
        **original,
        # Source pages are reused verbatim, including for older CPU baselines.
        "device": config["device"],
        "rag": {
            **original["rag"],
            "rerank_k": LIMIT,
            "chunk_strategy": "section",
            "index_dir": "data/index/experiments/section",
        },
    }
    if config != expected or baseline["model"] != config["rag"]["model"]:
        raise ValueError(
            "Only the section strategy, destination and specified limit may change"
        )
    if (
        baseline["judge"]["model"] != baseline["model"]
        or fingerprint(PROMPT.read_text(encoding="utf8"))
        != baseline["judge"]["prompt_sha256"]
    ):
        raise ValueError("Judge differs from the baseline")
    if (
        fingerprint(load_labels(ROOT / "labels/qa_gold.jsonl"))
        != baseline["labels_sha256"]
    ):
        raise ValueError("QA labels differ from the baseline")
    path = ROOT / original["rag"]["index_dir"]
    for file in [path / "catalog.json", *(path / "evaluation").glob("*/catalog.json")]:
        if not file.is_file():
            continue
        catalog = read_json(file)
        if catalog["collection"] == baseline["collection"]:
            if (
                catalog["settings"] != index_settings(original["rag"])
                or fingerprint({k: v["ie"] for k, v in catalog["resumes"].items()})
                != source["predictions_sha256"]
            ):
                raise ValueError("Baseline catalog mismatch")
            return catalog
    raise ValueError(
        "Missing matching Gemini catalog. Run the full baseline eval first."
    )


def records(resumes):
    for key, record in resumes.items():
        pages = [
            {
                "text": text,
                "page": i,
                "source_file": record["source_file"],
                "extraction_method": method,
            }
            for i, (text, method) in enumerate(
                zip(record["pages"], record["methods"], strict=True), 1
            )
        ]
        yield {"resume_id": key, "pages": pages}, record["ie"]


def describe(parts, tokenizer, resumes):
    lengths = []
    counts = Counter()
    spans = {}
    for p in parts:
        key, page = p["resume_id"], p["page"]
        text = resumes[key]["pages"][page - 1]
        if text[p["start"] : p["end"]] != p["text"] or not p["text"].strip():
            raise ValueError("Invalid chunk offsets")
        spans.setdefault((key, page), []).append((p["start"], p["end"]))
        counts[key] += 1
        lengths.append(len(tokenizer.encode(p["text"], add_special_tokens=False).ids))
    for key, record in resumes.items():
        for i, text in enumerate(record["pages"], 1):
            end = 0
            for a, b in sorted(spans.get((key, i), [])):
                if text[end:a].strip():
                    raise ValueError("Skipped non-whitespace page content")
                end = max(end, b)
            if text[end:].strip():
                raise ValueError("Skipped page suffix")
    return {
        "chunks": len(parts),
        "mean_tokens": mean(lengths),
        "median_tokens": median(lengths),
        "max_tokens": max(lengths),
        "under_32_tokens": sum(n < 32 for n in lengths),
        "min_per_resume": min(counts.values()),
        "max_per_resume": max(counts.values()),
        "section_counts": dict(Counter(p.get("section", "token") for p in parts)),
    }


def prepare(baseline, config):
    source = baseline_source(baseline, config)
    resumes = source["resumes"]
    rag = config["rag"]
    catalog_path = ROOT / rag["index_dir"] / "catalog.json"
    if catalog_path.exists():
        catalog = read_json(catalog_path)
        for path in (
            PENDING_STATS,
            OUTPUT / "chunk_statistics.json",
        ):
            if not path.is_file():
                continue
            stats = read_json(path)
            if (
                stats["collection"] == catalog["collection"]
                and catalog["settings"] == index_settings(rag)
                and catalog["resumes"] == resumes
                and stats["same_source_sha256"] == fingerprint(resumes)
                and stats["baseline_collection"] == source["collection"]
                and stats["section"]["chunks"] == catalog["chunk_count"]
            ):
                print("Reusing section index", catalog["collection"], flush=True)
                return stats
    if (OUTPUT / "metrics.json.checkpoint.json").exists():
        raise ValueError("Cannot replace the index during a pending evaluation")
    started = time.perf_counter()
    parts, tokenizer = build_documents(records(resumes), config)
    elapsed = round(time.perf_counter() - started, 3)
    catalog = read_json(catalog_path)
    if catalog["resumes"] != resumes:
        raise ValueError("Source text or IE changed")
    token_parts = [
        p
        for doc, _ in records(resumes)
        for p in chunks(doc, tokenizer, rag["chunk_size"], rag["overlap"])
    ]
    if len(token_parts) != source["chunk_count"]:
        raise ValueError("Cannot reproduce baseline chunk count")
    stats = {
        "baseline_collection": source["collection"],
        "collection": catalog["collection"],
        "same_source_sha256": fingerprint(resumes),
        "resumes": len(resumes),
        "pages": sum(len(r["pages"]) for r in resumes.values()),
        "token": describe(token_parts, tokenizer, resumes),
        "section": describe(parts, tokenizer, resumes),
        "section_index_seconds": elapsed,
    }
    save(PENDING_STATS, stats)
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def run():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--index-only", action="store_true", help="No Gemini calls")
    mode.add_argument(
        "--summary-only", action="store_true", help="Read completed metrics only"
    )
    args = parser.parse_args()
    baseline = read_json(ROOT / "metrics.json")
    config = yaml.safe_load(CONFIG.read_text(encoding="utf8"))
    metrics, stats_path = OUTPUT / "metrics.json", OUTPUT / "chunk_statistics.json"
    if args.summary_only:
        stats = read_json(stats_path)
    else:
        stats = prepare(baseline, config)
        if args.index_only:
            return
        review_dir = ROOT / "outputs/section" / stats["collection"] / f"top{LIMIT}"
        # Reuse the review path only when resuming this exact run.
        marker = review_dir / "pending.txt"
        if (OUTPUT / "metrics.json.checkpoint.json").exists() and marker.is_file():
            reviews = review_dir / marker.read_text(encoding="utf8")
        else:
            review_dir.mkdir(parents=True, exist_ok=True)
            reviews = review_dir / "reviews.jsonl"
            if reviews.exists():
                reviews = review_dir / f"reviews_{time.time_ns()}.jsonl"
            marker.write_text(reviews.name, encoding="utf8")
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-u",
                "run.py",
                "eval",
                "--task",
                "rag",
                "--config",
                str(CONFIG),
                "--labels",
                "labels",
                "--output",
                str(metrics),
                "--answers",
                str(OUTPUT / "answers.jsonl"),
                "--reviews",
                str(reviews),
            ],
            cwd=ROOT,
            check=True,
        )
        save(stats_path, stats)
        marker.unlink(missing_ok=True)
    compare(baseline, read_json(metrics), stats)


def summarize(report):
    rows = report["results"]
    times = sorted(row["seconds"] for row in rows)
    usage = report["usage"]
    rag = usage["rag"]
    timings = [row["retrieval_timing"] for row in rows if "retrieval_timing" in row]
    return {
        "model": report["model"],
        "collection": report["collection"],
        "rag_questions": len(rows),
        "retrieval_questions": report["retrieval"]["questions"],
        "recall@3": report["retrieval"]["recall@3"],
        "mrr": report["retrieval"]["mrr"],
        **report["qa"],
        "valid_citations": sum(r["scores"].get("valid_citations", 0) for r in rows),
        "citations": sum(r["scores"].get("citations", 0) for r in rows),
        "false_refusals": [
            r["id"]
            for r in rows
            if "retrieval" in r["scores"] and not r["prediction"]["answerable"]
        ],
        "mean_seconds": mean(times),
        "p95_seconds": times[math.ceil(0.95 * len(times)) - 1],
        "rag_total_seconds": round(sum(times), 3),
        "retrieval_timing": {
            "measured_queries": len(timings),
            "retrieval_mean_seconds": mean(t["retrieval_seconds"] for t in timings),
            "rerank_mean_seconds": mean(t["rerank_seconds"] for t in timings),
            "mean_candidates": mean(t["rerank_candidates"] for t in timings),
        }
        if timings
        else None,
        "rag_calls": rag["calls"],
        "rag_input_tokens": rag["input_tokens"],
        "rag_output_tokens": rag["output_tokens"],
        "rag_estimated_usd": rag["estimated_usd"],
        "judge_calls": usage["judge"]["calls"],
        "judge_estimated_usd": usage["judge"]["estimated_usd"],
        "total_estimated_usd": usage["combined_estimated_usd"],
    }


def verify_limits(trial):
    for row in trial["results"]:
        trace = row.get("retrieval_timing")
        if not trace:
            continue
        counts = trace["kept_counts"]
        expected = LIMIT if len(counts) <= 2 else 2
        if (
            trace["chunk_limit_per_resume"] != expected
            or not counts
            or any(n > expected or n < 1 for n in counts)
            or sum(counts) > trace["rerank_candidates"]
        ):
            raise ValueError(f"Unexpected evidence limit for {row['id']}")


def compare(base, trial, stats):
    if (
        base["collection"] != stats["baseline_collection"]
        or trial["collection"] != stats["collection"]
        or base["labels_sha256"] != trial["labels_sha256"]
        or base["model"] != trial["model"]
        or base["judge"]["model"] != trial["judge"]["model"]
        or base["judge"]["prompt_sha256"] != trial["judge"]["prompt_sha256"]
        or [r["id"] for r in base["results"]] != [r["id"] for r in trial["results"]]
    ):
        raise ValueError("Cannot compare different runs")
    before, after = summarize(base), summarize(trial)
    verify_limits(trial)
    after["rerank_k"] = LIMIT
    before["rerank_k"] = base["ie"]["source"]["config"]["rag"]["rerank_k"]
    changed_intent = [
        a["id"]
        for a, b in zip(base["results"], trial["results"], strict=True)
        if a.get("intent") != b.get("intent")
    ]
    comparison = {
        "baseline": before,
        "experiment": after,
        "baseline_chunks": stats["token"]["chunks"],
        "section_chunks": stats["section"]["chunks"],
        "section_index_seconds": stats["section_index_seconds"],
        "same_source_sha256": stats["same_source_sha256"],
        "same_labels_sha256": trial["labels_sha256"],
        "same_judge_prompt_sha256": trial["judge"]["prompt_sha256"],
        "changed_intent": changed_intent,
        "experiment_minus_baseline": {
            k: round(after[k] - before[k], 8)
            for k in (
                "recall@3",
                "mrr",
                "answer_correctness",
                "citation_support",
                "citation_accuracy",
                "citation_coverage",
                "correct_refusal_rate",
                "mean_seconds",
                "p95_seconds",
                "rag_input_tokens",
                "rag_estimated_usd",
                "total_estimated_usd",
            )
            if before[k] is not None and after[k] is not None
        },
    }
    save(OUTPUT / "benchmark.json", comparison)
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    run()
