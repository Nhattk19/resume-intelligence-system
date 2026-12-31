"""Run the Qwen experiment from the project root and compare with metrics.json."""

import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def prepare(baseline, config):
    """Use only the matching baseline index, or rebuild from raw CVs on a fresh machine."""
    original = baseline["ie"]["source"]["config"]
    rag = config["rag"]
    for name, value in original["rag"].items():
        if name not in {"model", "requests_per_minute"} and rag[name] != value:
            raise ValueError(f"Changed retrieval setting: {name}")
    for name, value in original.items():
        if name not in {"rag", "device"} and config[name] != value:
            raise ValueError(f"Changed extraction setting: {name}")
    if config["evaluation"]["judge_model"] != baseline["judge"]["model"]:
        raise ValueError("The judge model must be identical")
    if (
        fingerprint(
            (ROOT / "prompts/evaluation/qa_judge.txt").read_text(encoding="utf-8")
        )
        != baseline["judge"]["prompt_sha256"]
    ):
        raise ValueError("The judge prompt must be identical")
    store = ROOT / rag["index_dir"]
    for path in [
        store / "catalog.json",
        *(store / "evaluation").glob("*/catalog.json"),
    ]:
        if not path.is_file():
            continue
        catalog = read(path)
        if catalog["collection"] == baseline["collection"]:
            predictions = {k: v["ie"] for k, v in catalog["resumes"].items()}
            if (
                fingerprint(predictions)
                != baseline["ie"]["source"]["predictions_sha256"]
            ):
                raise ValueError("Baseline index contains different predictions")
            rag["index_dir"] = path.parent.relative_to(ROOT).as_posix()
            print("Using baseline collection", catalog["collection"], flush=True)
            return "rag"
    print("Rebuilding evaluation index from data/raw", flush=True)
    return "all"


def summarize(report):
    times = sorted(r["seconds"] for r in report["results"])
    usage = report["usage"]["rag"]
    return {
        "model": report["model"],
        "retrieval_questions": report["retrieval"]["questions"],
        "recall@3": report["retrieval"]["recall@3"],
        "mrr": report["retrieval"]["mrr"],
        "rag_questions": len(times),
        **report["qa"],
        "mean_seconds": report["latency"]["rag_mean_seconds"],
        "p95_seconds": times[math.ceil(0.95 * len(times)) - 1],
        "rag_calls": usage["calls"],
        "rag_external_calls": usage.get("external_calls", usage["calls"]),
        "invalid_json": usage.get("invalid_json"),
        "validation_failures": sum("validation_error" in r for r in report["results"]),
        "false_refusals": sum(
            "retrieval" in r["scores"] and not r["prediction"]["answerable"]
            for r in report["results"]
        ),
        "rag_total_seconds": round(sum(times), 3),
        "rag_estimated_usd": usage["estimated_usd"],
        "judge_calls": report["usage"]["judge"]["calls"],
        "judge_estimated_usd": report["usage"]["judge"]["estimated_usd"],
        "total_estimated_usd": report["usage"]["combined_estimated_usd"],
    }


def run():
    baseline = read(ROOT / "metrics.json")
    config = yaml.safe_load(
        (ROOT / "configs/experiment_qwen.yaml").read_text(encoding="utf8")
    )
    task = prepare(baseline, config)
    temp = ROOT / "outputs/qwen"
    temp.mkdir(exist_ok=True, parents=True)
    runtime = temp / "runtime.yaml"
    runtime.write_text(yaml.safe_dump(config), encoding="utf8")
    metrics = OUTPUT / "metrics.json"
    cmd = [
        sys.executable,
        "-B",
        "run.py",
        "eval",
        "--task",
        task,
        "--config",
        str(runtime),
        "--labels",
        "labels/",
        "--output",
        str(metrics),
        "--answers",
        str(OUTPUT / "answers.jsonl"),
        "--reviews",
        str(temp / "reviews.jsonl"),
    ]
    samples = []
    smi = shutil.which("nvidia-smi")
    start = time.monotonic()
    with subprocess.Popen(cmd, cwd=ROOT) as process:
        try:
            while process.poll() is None:
                if smi:
                    value = subprocess.run(
                        [
                            smi,
                            "-i",
                            "0",
                            "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits",
                        ],
                        capture_output=True,
                        check=False,
                        text=True,
                    ).stdout.strip()
                    if value.isdigit():
                        samples.append(int(value))
                time.sleep(1)
        except BaseException:
            process.terminate()
            raise
        if process.returncode:
            raise SystemExit(process.returncode)
    experiment = read(metrics)
    if experiment["labels_sha256"] != baseline["labels_sha256"]:
        raise ValueError("Inconsistent QA labels")
    if task == "rag" and experiment["collection"] != baseline["collection"]:
        raise ValueError("Index changed during evaluation")
    if experiment["model"] != config["rag"]["model"]:
        raise ValueError("Unexpected chatbot model")
    result = {
        "baseline": summarize(baseline),
        "experiment": summarize(experiment),
        "same_collection": experiment["collection"] == baseline["collection"],
        "same_judge_prompt": experiment["judge"]["prompt_sha256"]
        == baseline["judge"]["prompt_sha256"],
        "settings": config["rag"]["llama_cpp"],
        "llama_cpp_runtime": experiment["usage"]["rag"]["runtime"],
        "weights_sha256": experiment["usage"]["rag"]["weights_sha256"],
        "gpu_device_peak_mib_sampled": max(samples, default=None),
        "gpu_samples": len(samples),
        "wall_seconds": round(time.monotonic() - start, 3),
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    (OUTPUT / "benchmark.json").write_text(text + "\n", encoding="utf8")
    print(text)


if __name__ == "__main__":
    run()
