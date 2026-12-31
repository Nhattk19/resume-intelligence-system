"""Process, extract, evaluate IE, index and query resumes."""

import argparse
import json
import sys
from pathlib import Path

import yaml

from src.device import DEVICES
from src.document_processing.ocr import OCR
from src.document_processing.pipeline import discover, process

ROOT = Path(__file__).resolve().parent


def save(folder, key, record):
    folder.mkdir(exist_ok=True, parents=True)
    tmp = folder / f"{key}.json.tmp"
    tmp.write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(folder / f"{key}.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    indexing = commands.add_parser("index", help="Build a local Qdrant index")
    indexing.add_argument("--input", required=True, type=Path)
    ask = commands.add_parser("ask", help="Answer JSONL questions with citations")
    ask.add_argument("--questions", required=True, type=Path)
    ask.add_argument("--output", required=True, type=Path)
    ask.add_argument("--jd", type=Path, default=ROOT / "job_description.md")
    for command in (ask, indexing):
        command.add_argument("--device", choices=DEVICES)
        command.add_argument(
            "--config", type=Path, default=ROOT / "configs/config.yaml"
        )
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--output", required=True, type=Path)
    shared.add_argument("--device", choices=DEVICES)
    shared.add_argument("--config", type=Path, default=ROOT / "configs/config.yaml")
    inputs = argparse.ArgumentParser(add_help=False, parents=[shared])
    inputs.add_argument("--input", required=True, type=Path)
    inputs.set_defaults(processed_dir=None)
    commands.add_parser("process", parents=[inputs])
    extraction = commands.add_parser("extract", parents=[inputs])
    extraction.add_argument(
        "--processed-dir", type=Path, help="Also save page JSON during extract"
    )
    evaluation = commands.add_parser(
        "eval", parents=[shared], help="Evaluate IE, retrieval and QA"
    )
    evaluation.add_argument(
        "--task",
        choices=["all", "ie", "rag", "judge", "validate"],
        help="Default: all if QA labels exist, else IE. all/rag/judge call Gemini. validate runs offline.",
    )
    evaluation.add_argument("--jd", type=Path, default=ROOT / "job_description.md")
    evaluation.add_argument(
        "--labels",
        required=True,
        type=Path,
        help="Directory containing ie_gold.json or qa_gold.jsonl",
    )
    source = evaluation.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Raw CVs for a fresh IE run")
    source.add_argument(
        "--predictions",
        type=Path,
        help="IE prediction directory or saved RAG metrics for judge/validate",
    )
    evaluation.add_argument(
        "--answers", type=Path, help="Also export assignment-format answers.jsonl"
    )
    evaluation.add_argument(
        "--reviews",
        type=Path,
        help="Human scores JSONL (defaults to labels/judge_validation.jsonl)",
    )
    args = parser.parse_args()
    if (
        args.command == "extract"
        and args.processed_dir
        and args.processed_dir.resolve() == args.output.resolve()
    ):
        parser.error("--processed-dir requires extract and a separate path")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if getattr(args, "device", None):
        config["device"] = args.device
    if config.get("device", "auto") not in DEVICES:
        parser.error("device must be auto, gpu:0 or cpu")
    if args.command in {"index", "ask"}:
        try:
            if args.command == "index":
                from src.indexing.vector_store import build

                build(args.input, config)
            else:
                from src.chatbot.generator import ask_cli

                ask_cli(args, config)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "eval":
        if args.task is None:
            args.task = (
                "all"
                if (args.labels / "qa_gold.jsonl").exists() and args.predictions is None
                else "ie"
            )
        if args.task == "ie":
            if args.answers or args.reviews:
                parser.error("IE does not produce QA outputs")
            args.input = args.input or ROOT / "data/raw"
            from src.evaluation.ie_metrics import evaluate_cli
        else:
            if args.task == "all":
                args.input = args.input or ROOT / "data/raw"
            if args.task in {"judge", "validate"} and not args.predictions:
                parser.error("judge/validate require --predictions <saved report.json>")
            if args.task in {"all", "rag"} and args.predictions:
                parser.error("--predictions requires ie, judge or validate")
            if args.task != "all" and args.input:
                parser.error("Use --input only with ie or all")
            if args.task in {"judge", "validate"} and args.device:
                parser.error("No local inference for judge or validate")
            from src.evaluation.evaluator import evaluate_cli

        try:
            evaluate_cli(args, config)
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(str(exc))
        return 0
    if args.command == "extract":
        from src.extraction.extractor import extract
        from src.extraction.validator import validate
        from src.indexing.sources import (
            processing_signature,
            save_source,
            sidecar,
            write_json,
        )

    ocr = OCR(config)
    try:
        groups = discover(args.input)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    failed = 0
    if args.command == "extract":
        manifest = sidecar(args.output) / "manifest.json"
        records = {}
        write_json(manifest, {"complete": False})
    for i, (key, paths) in enumerate(groups.items(), 1):
        print(f"[{i}/{len(groups)}] {key}", flush=True)
        try:
            doc = process(key, paths, ocr, config["pdf_dpi"])
            if args.processed_dir:
                save(args.processed_dir, key, doc)
            record = doc if args.command == "process" else validate(extract(doc))
            save(args.output, key, record)
            if args.command == "extract":
                records[key] = save_source(args.output, key, paths, doc)
        except Exception as exc:  # noqa: BLE001 - isolate failures to one CV and return nonzero
            failed += 1
            print(f"{key}: {type(exc).__name__}: {exc}", file=sys.stderr)
    if args.command == "extract":
        write_json(
            manifest,
            {
                "complete": failed == 0,
                "processing": processing_signature(config),
                "records": records,
            },
        )
    print(f"{len(groups) - failed} succeeded, {failed} failed")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
