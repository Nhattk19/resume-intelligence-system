"""Blind sampling and offline comparison with independent human scores."""

import json
import random
from statistics import StatisticsError, correlation, mean

from .ie_metrics import fingerprint

TARGETS = {
    "single_candidate": 4,
    "multi_candidate": 2,
    "comparison": 4,
    "job_matching": 2,
}
SEED = 42


def select(rows, results):
    eligible = [(r, p) for r, p in zip(rows, results, strict=True) if r["answerable"]]
    rng = random.Random(SEED)
    rng.shuffle(eligible)
    chosen = []
    for intent, count in TARGETS.items():
        chosen.extend(
            [pair for pair in eligible if pair[1].get("intent") == intent][:count]
        )
    return (chosen + [x for x in eligible if x not in chosen])[:12]


def review_item(label, result):
    return {
        "id": label["id"],
        "human_score": None,
        "human_comment": "",
        "question": label["question"],
        "reference_answer": label["answer"],
        "reference_citations": label["citations"],
        "prediction": result["prediction"],
    }


def prepare(path, rows, results):
    if path.exists():
        return
    sample = select(rows, results)
    if sample:
        with path.open("x", encoding="utf-8") as f:
            for row, result in sample:
                f.write(json.dumps(review_item(row, result), ensure_ascii=False) + "\n")


def ranks(values):
    positions = {}
    for rank, value in enumerate(sorted(values), 1):
        positions.setdefault(value, []).append(rank)
    return [mean(positions[v]) for v in values]


def compare(human, machine):
    errors = [abs(x - y) for x, y in zip(human, machine, strict=True)]
    try:
        spearman = correlation(ranks(human), ranks(machine))
    except StatisticsError:
        spearman = None
    return {
        "mae": mean(errors),
        "agreement_at_5": mean(int(e <= 5) for e in errors),
        "agreement_at_10": mean(int(e <= 10) for e in errors),
        "spearman_correlation": spearman,
    }


def validate(path, rows, results):
    current = {
        r["id"]: (r, p) for r, p in zip(rows, results, strict=True) if r["answerable"]
    }
    seen = set()
    human = []
    machine = []
    stale = []
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            sample = json.loads(line)
            key = sample["id"]
            value = sample["human_score"]
            if key in seen:
                raise ValueError("Duplicate human validation ID")
            seen.add(key)
            if value is not None and (type(value) != int or not 0 <= value <= 100):
                raise ValueError(
                    "Expected human_score to be an integer from 0 to 100 or null"
                )
            if key not in current:
                stale.append(key)
                continue
            row, result = current[key]
            expected = review_item(row, result)
            actual = {**sample, "human_comment": "", "human_score": None}
            if fingerprint(actual) != fingerprint(expected):
                stale.append(key)
                continue
            if value is None:
                continue
            human.append(value)
            machine.append(result["judge"]["answer_correctness"])
    stats = {
        "status": "complete" if len(human) >= 10 else "pending",
        "sample_size": len(seen),
        "rated": len(human),
        "minimum": 10,
        "stale_ids": stale,
        "seed": SEED,
        "mae": None,
        "agreement_at_5": None,
        "agreement_at_10": None,
        "spearman_correlation": None,
    }
    if human:
        stats.update(compare(human, machine))
    return stats
