"""Live evaluation. Only question text enters the normal RAG pipeline."""

import time
from contextlib import closing
from statistics import mean

from pydantic import BaseModel, ConfigDict, Field

from src.chatbot.generator import answer
from src.chatbot.llm_factory import create_chatbot
from src.indexing.sources import digest, read_json, write_json
from src.retrieval.retriever import Retriever

from .retrieval_metrics import page_key, score_ranking, summarize


class Citation(BaseModel):
    resume_id: str
    page: int = Field(ge=1)
    quote: str


class Reference(BaseModel):
    model_config = ConfigDict(strict=True)
    id: str | int
    question: str = Field(min_length=1)
    answer: str
    answerable: bool
    citations: list[Citation]


def load_labels(path):
    rows = []
    ids = set()
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = Reference.model_validate_json(line).model_dump()
        except ValueError:
            raise ValueError(f"Invalid QA label at line {i}") from None
        if (
            row["id"] in ids
            or not row["question"].strip()
            or (
                row["answerable"]
                and (not row["answer"].strip() or not row["citations"])
            )
        ):
            raise ValueError(f"Duplicate ID or incomplete reference at line {i}")
        ids.add(row["id"])
        rows.append(row)
    if not rows:
        raise ValueError("Empty QA labels")
    return rows


def score(row, prediction, ranking, catalog, *, validation_failed=False):
    if not row["answerable"]:
        return {
            "correct_refusal": not validation_failed
            and not prediction["answerable"]
            and not prediction["citations"]
        }
    relevant = {page_key(c) for c in row["citations"]}
    valid = 0
    for citation in prediction["citations"]:
        key, number = page_key(citation)
        if (
            (key, number) in relevant
            and key in catalog
            and 1 <= number <= len(catalog[key]["pages"])
            and citation["quote"].strip()
            and citation["quote"] in catalog[key]["pages"][number - 1]
        ):
            valid += 1
    return {
        "retrieval": score_ranking(row["citations"], ranking),
        "valid_citations": valid,
        "citations": len(prediction["citations"]),
    }


def aggregate(results):
    positive = [r["scores"] for r in results if "retrieval" in r["scores"]]
    negative = [
        r["scores"]["correct_refusal"]
        for r in results
        if "correct_refusal" in r["scores"]
    ]
    total = sum(r["citations"] for r in positive)
    valid = sum(r["valid_citations"] for r in positive)
    judgments = [r["judge"] for r in results if "judge" in r]
    supports = [c["support"] for j in judgments for c in j["citation_evaluations"]]
    return {
        "retrieval": summarize([r["retrieval"] for r in positive]),
        "qa": {
            "answerable": len(positive),
            "unanswerable": len(negative),
            "answer_correctness": mean(j["answer_correctness"] for j in judgments)
            if judgments
            else None,
            "citation_support": supports.count("supported") / len(supports)
            if supports
            else None,
            "citation_accuracy": valid / total if total else None,
            "citation_coverage": mean(int(r["valid_citations"] > 0) for r in positive)
            if positive
            else None,
            "correct_refusal_rate": mean(map(int, negative)) if negative else None,
        },
    }


def evaluate_cli(args, config, *, finalize=True):
    if args.output.resolve() in {
        args.config.resolve(),
        args.jd.resolve(),
    } or args.output.resolve().is_relative_to(args.labels.resolve()):
        raise ValueError("Save metrics separately from labels, config and JD")
    rows = load_labels(args.labels / "qa_gold.jsonl")
    checkpoint = args.output.with_name(args.output.name + ".checkpoint.json")
    with (
        closing(create_chatbot(config)) as api,
        closing(Retriever(config)) as engine,
    ):
        catalog = engine.store.catalog
        if config["rag"].get("provider", "gemini") == "gemini":
            api.set_rate(config["rag"].get("requests_per_minute", 8))
        for row in rows:
            for c in row["citations"]:
                key, number = page_key(c)
                if key not in catalog or number > len(catalog[key]["pages"]):
                    raise ValueError(
                        f"Reference page for {row['id']} missing from index"
                    )
        signature = {
            "version": 2,
            "labels": digest(args.labels / "qa_gold.jsonl"),
            "jd": digest(args.jd) if args.jd.is_file() else None,
            "collection": engine.store.name,
            "settings": {
                k: v for k, v in config["rag"].items() if k != "requests_per_minute"
            },
        }
        results = []
        if checkpoint.exists():
            saved = read_json(checkpoint)
            if saved.get("signature") != signature:
                raise ValueError(
                    "Checkpoint does not match labels, JD, index or settings. Use a new --output path."
                )
            results = saved["results"]
            # Recompute page scores when resuming checkpoints from older metric versions.
            for row, result in zip(rows, results, strict=False):
                if row["answerable"]:
                    ranking = [tuple(page) for page in result["ranked_pages"]]
                    result["scores"]["retrieval"] = score_ranking(
                        row["citations"], ranking
                    )
            if [r["id"] for r in results] != [r["id"] for r in rows[: len(results)]]:
                raise ValueError(
                    "Checkpoint question IDs do not match. Use a new --output path."
                )
            usage = saved["usage"]
            api.calls = usage["calls"]
            api.in_tokens = usage["input_tokens"]
            api.out_tokens = usage["output_tokens"]
            if "invalid_json" in usage:
                api.invalid_json = usage["invalid_json"]
            print(f"Resuming: {len(results)}/{len(rows)} completed", flush=True)
        print(f"Checkpoint: {checkpoint}", flush=True)
        for i, row in enumerate(rows[len(results) :], len(results) + 1):
            print(f"[{i}/{len(rows)}] {row['id']}", flush=True)
            ranking = []
            trace = {}
            start = time.monotonic()
            try:
                prediction = answer(
                    api,
                    lambda: engine,
                    row["question"],
                    args.jd,
                    ranking=ranking,
                    trace=trace,
                )
                scores = score(
                    row,
                    prediction,
                    ranking,
                    catalog,
                    validation_failed="validation_error" in trace,
                )
                results.append(
                    {
                        "id": row["id"],
                        **trace,
                        "seconds": round(time.monotonic() - start, 3),
                        "prediction": prediction,
                        "ranked_pages": ranking,
                        "scores": scores,
                    }
                )
            finally:
                # Preserve billed routing calls even if generation or Ctrl+C interrupts a question.
                write_json(
                    checkpoint,
                    {"signature": signature, "results": results, "usage": api.usage()},
                )
        metrics = aggregate(results)
        metrics.update(
            {
                "model": api.model,
                "collection": engine.store.name,
                "usage": api.usage(),
                "results": results,
            }
        )
        if finalize:
            write_json(args.output, metrics)
            checkpoint.unlink(missing_ok=True)
        return metrics
