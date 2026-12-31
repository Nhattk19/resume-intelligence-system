"""Keep page evidence separate from the required one-JSON-per-resume output."""

import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from src.device import cuda_available
from src.document_processing.ocr import OCR
from src.document_processing.pipeline import IMAGE_TYPES, discover, process
from src.extraction.extractor import extract
from src.extraction.validator import validate

ROOT = Path(__file__).resolve().parents[2]


def fingerprint(records):
    data = json.dumps(
        records, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def processing_signature(config):
    """Only inputs that affect page text and IE, independent of labels and prompts."""
    settings = {k: v for k, v in config.items() if k != "rag"}
    files = [ROOT / "resume.schema.json", ROOT / "src/device.py"]
    for folder in ("document_processing", "extraction"):
        files.extend(sorted((ROOT / "src" / folder).glob("*.py")))
    if "model_dir" in config:
        files.append((ROOT / config["model_dir"]).parent / "checksums.json")
    packages = {}
    for name in (
        "PyMuPDF",
        "paddleocr",
        "paddlepaddle",
        "paddlepaddle-gpu",
        "opencv-contrib-python",
        "Pillow",
    ):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            pass
    cuda = config.get("device") != "cpu" and cuda_available()
    return fingerprint([settings, cuda, packages, [digest(p) for p in files]])


def raw_signature(folder, config):
    files = {
        key: [(p.name, digest(p)) for p in paths]
        for key, paths in discover(folder).items()
    }
    return fingerprint([processing_signature(config), files])


def export_signature(folder):
    path = sidecar(folder) / "manifest.json"
    if not path.is_file():
        return None
    info = read_json(path)
    if not info.get("complete") or not info.get("processing"):
        return None
    files = {
        key: [(item["name"], item["sha256"]) for item in record["files"]]
        for key, record in info["records"].items()
    }
    return fingerprint([info["processing"], files])


def sidecar(folder):
    folder = folder.resolve()
    return folder.parent / f".{folder.name}.sources"


def write_json(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def save_source(folder, key, paths, doc):
    base = sidecar(folder)
    path = base / "pages" / f"{key}.json"
    write_json(path, doc)
    return {
        "files": [
            {"path": str(p.resolve()), "name": p.name, "sha256": digest(p)}
            for p in paths
        ],
        "pages": digest(path),
        "prediction": digest(folder / f"{key}.json"),
    }


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def has_raw(folder):
    return any(
        p.is_file() and p.suffix.lower() in IMAGE_TYPES | {".pdf"}
        for p in folder.iterdir()
    )


def documents(folder: Path, config):
    """Index either raw inputs or the complete export of a previous extract."""
    ocr = OCR(config)
    if has_raw(folder):
        for key, paths in discover(folder).items():
            doc = process(key, paths, ocr, config["pdf_dpi"])
            yield doc, validate(extract(doc))
        return

    records = {p.stem: p for p in folder.glob("*.json")}
    base = sidecar(folder)
    manifest = base / "manifest.json"
    if not records:
        raise ValueError("Expected raw resumes or extracted JSON files")
    if manifest.exists():
        info = read_json(manifest)
        if not info["complete"] or set(info["records"]) != set(records):
            raise ValueError(
                "Incomplete or stale export. Run extract again into an empty directory."
            )
    else:
        info = None

    for key, path in sorted(records.items()):
        record = validate(read_json(path))
        verified_export = False
        if info is None:
            # Older exports may already have an explicitly saved processed sibling.
            candidate = folder.parent / "processed" / path.name
            if not candidate.is_file():
                raise ValueError(
                    f"No source pages for {key}. Re-run extract or index the raw folder."
                )
            doc = read_json(candidate)
        else:
            entry = info["records"][key]
            candidate = base / "pages" / path.name
            if digest(path) != entry["prediction"]:
                raise ValueError(f"Changed IE result for {key}. Re-run extract.")
            paths = [Path(f["path"]) for f in entry["files"]]
            for source, item in zip(paths, entry["files"], strict=True):
                if source.is_file() and digest(source) != item["sha256"]:
                    raise ValueError(f"Changed source for {key}. Re-run extract.")
            if candidate.is_file():
                if digest(candidate) != entry["pages"]:
                    raise ValueError(f"Corrupt page cache for {key}. Re-run extract.")
                doc = read_json(candidate)
                verified_export = bool(info.get("processing"))
            else:
                if not all(p.is_file() for p in paths):
                    raise ValueError(f"Missing source for {key}. Re-run extract.")
                doc = process(key, paths, ocr, config["pdf_dpi"])
        if (
            doc.get("resume_id") != key
            or not doc.get("pages")
            or (not verified_export and extract(doc) != record)
        ):
            raise ValueError(
                f"Inconsistent pages and extraction for {key}. Re-run extract."
            )
        yield doc, record
