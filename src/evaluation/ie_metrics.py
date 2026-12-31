"""Deterministic, per-resume IE scoring. Gold records never enter extraction."""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from statistics import mean

from jsonschema.exceptions import ValidationError

from src.extraction.validator import schema, validate
from src.indexing.sources import fingerprint

FIELDS = tuple(schema["required"])


def normalize(value):
    if isinstance(value, str):
        return " ".join(unicodedata.normalize("NFC", value).casefold().split())
    if isinstance(value, list):
        return tuple(sorted(normalize(item) for item in value))
    return value


def item_key(field, item):
    if field == "phone":
        return re.sub(r"[\s().-]", "", normalize(item))
    if isinstance(item, dict):
        # Only schema properties are scored. Absent optional values equal null.
        properties = schema["properties"][field]["items"]["properties"]
        return tuple(normalize(item.get(k)) for k in properties)
    return normalize(item)


def units(field, value):
    if value is None:
        return []
    items = value if isinstance(value, list) else [value]
    return [item_key(field, item) for item in items]


def compare(field, gold, prediction):
    """Match within one resume, keeping duplicates and original list positions."""
    expected = units(field, gold)
    actual = units(field, prediction)
    remaining = defaultdict(list)
    for i in reversed(range(len(expected))):
        remaining[expected[i]].append(i)
    extra = []
    for j, item in enumerate(actual):
        if remaining[item]:
            remaining[item].pop()
        else:
            extra.append(j)
    missing = sorted(i for indices in remaining.values() for i in indices)
    counts = Counter(tp=len(actual) - len(extra), fp=len(extra), fn=len(missing))
    return counts, {"gold_indices": missing, "prediction_indices": extra}


def rates(counts):
    tp, fp, fn = (counts[k] for k in ("tp", "fp", "fn"))
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
    }


def checked(record, label):
    try:
        return validate(record)
    except (ValueError, ValidationError) as exc:
        raise ValueError(f"Invalid IE record {label}: {exc}") from exc


def summarize(rows):
    counts = {field: Counter() for field in FIELDS}
    exact = Counter()
    total = Counter()
    for row in rows:
        for field, values in row["counts"].items():
            counts[field].update(values)
            total.update(values)
        exact.update(row["exact"])
    fields = {
        field: {
            **rates(values),
            "exact_count": exact[field],
            "exact_match": exact[field] / len(rows),
        }
        for field, values in counts.items()
    }
    active = [m for m in fields.values() if m["tp"] + m["fp"] + m["fn"]]
    full = sum(len(row["exact"]) == len(FIELDS) for row in rows)
    return {
        "resumes": len(rows),
        "exact_count": full,
        "exact_match": full / len(rows),
        "fields": fields,
        "micro": rates(total),
        "macro": {
            metric: mean(m[metric] for m in active) if active else 0.0
            for metric in ("precision", "recall", "f1")
        },
    }


def evaluate(gold, predictions, metadata=None):
    if not isinstance(gold, dict) or not gold:
        raise ValueError(
            "ie_gold.json must map resume IDs to records and cannot be empty"
        )
    missing = sorted(gold.keys() - predictions.keys())
    if missing:
        raise ValueError(f"Missing predictions for {', '.join(missing)}")
    rows, errors = {}, {}
    for key in sorted(gold):
        expected = checked(gold[key], f"gold/{key}")
        actual = checked(predictions[key], f"prediction/{key}")
        counts, exact, differences = {}, [], {}
        for field in FIELDS:
            counts[field], mismatch = compare(field, expected[field], actual[field])
            if expected[field] == actual[field]:
                exact.append(field)
            else:
                differences[field] = mismatch
        rows[key] = {"counts": counts, "exact": exact}
        if differences:
            errors[key] = differences
    result = summarize(list(rows.values()))
    result["unlabeled_ids"] = sorted(predictions.keys() - gold.keys())
    result["errors"] = errors
    if metadata:
        for dimension in ("format", "pages"):
            groups = defaultdict(list)
            for key, row in rows.items():
                groups[str(metadata[key][dimension])].append(row)
            result[f"by_{dimension}"] = {
                group: summarize(items) for group, items in sorted(groups.items())
            }
    return result


def source_metadata(path, methods, pages):
    fmt = path.suffix.lower().lstrip(".")
    if fmt == "pdf":
        fmt = (
            "text_pdf"
            if methods == {"native"}
            else "ocr_pdf"
            if methods == {"ocr"}
            else "mixed_pdf"
        )
    return {"format": fmt, "pages": pages}


def fresh_predictions(folder, config):
    from src.document_processing.ocr import OCR
    from src.document_processing.pipeline import discover, process
    from src.extraction.extractor import extract

    predictions, metadata = {}, {}
    groups = discover(folder)
    ocr = OCR(config)
    for n, (key, paths) in enumerate(groups.items(), 1):
        print(f"[{n}/{len(groups)}] {key}", flush=True)
        doc = process(key, paths, ocr, config["pdf_dpi"])
        predictions[key] = extract(doc)
        methods = {p["extraction_method"] for p in doc["pages"]}
        metadata[key] = source_metadata(paths[0], methods, doc["total_pages"])
    return predictions, metadata


def evaluate_cli(args, config):
    labels = args.labels / "ie_gold.json"
    gold = json.loads(labels.read_text(encoding="utf-8"))
    output = args.output.resolve()
    if output == labels.resolve() or output == args.config.resolve():
        raise ValueError("Use a separate path for metrics")
    if args.predictions is None:
        predictions, metadata = fresh_predictions(args.input, config)
        source = {"mode": "fresh", "config": config}
    else:
        if output.parent == args.predictions.resolve():
            raise ValueError("Save metrics outside the prediction directory")
        predictions = {
            path.stem: json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(args.predictions.glob("*.json"))
        }
        metadata = None
        source = {"mode": "saved"}
    result = report(gold, predictions, metadata, source)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"ie": result}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"IE on {result['resumes']} resumes. Micro F1 {result['micro']['f1']:.4f}, macro F1 {result['macro']['f1']:.4f}"
    )


def report(gold, predictions, metadata, source):
    result = evaluate(gold, predictions, metadata)
    source["gold_sha256"] = fingerprint(gold)
    source["predictions_sha256"] = fingerprint(predictions)
    result["source"] = source
    result["method"] = {
        "units": "One scalar, skill, or complete schema record. Match duplicates one-to-one within each resume. Ignore list order, including highlights.",
        "normalization": "Unicode NFC, casefold and collapse whitespace. Remove phone separators, keep country code. Optional absent attributes equal null.",
        "empty": "Null scalar or empty list contributes no items. Undefined ratios are zero. Macro excludes fields empty on both sides across the group.",
        "averaging": "Micro pools item counts. Macro averages each metric over active fields.",
        "exact_match": "Strict JSON value equality including case, whitespace and array order. Both empty is an exact match.",
        "errors": "Strict mismatches. Indices are zero-based unmatched items after normalization. Scalars use index 0. Two empty index lists indicate normalized agreement.",
    }
    return result
