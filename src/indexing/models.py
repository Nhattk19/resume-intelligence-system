"""Pinned quantized ONNX exports of BGE-M3 and BGE reranker v2 M3."""

import hashlib
import shutil
import tempfile
import time
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "embedding": (
        "Xenova/bge-m3",
        "4de13258303883538bd53b696b452bf8099f0858",
        {
            "tokenizer.json": "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790",
            "onnx/model_quantized.onnx": "0826f8c1ab9edf1801db86c61919d4d108e8bfc0b809ec823ad366882ff0b77d",
        },
    ),
    "reranker": (
        "onnx-community/bge-reranker-v2-m3-ONNX",
        "6f5ff65298512715a1e669753bc754d2bc8f367b",
        {
            "tokenizer.json": "8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3",
            "onnx/model_quantized.onnx": "912fc1215c2dbff6499700534bd8d31253af01573861abbfc43afd1fab6cce5d",
        },
    ),
}


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Invalid model checksum: {path}")


def download_file(url, path, sha):
    """Resume interrupted downloads when the server supports byte ranges."""
    for attempt in range(4):
        offset = path.stat().st_size if path.exists() else 0
        request = Request(url, headers={"Range": f"bytes={offset}-"} if offset else {})
        try:
            with urlopen(request, timeout=120) as response:
                append = offset and response.status == 206
                with path.open("ab" if append else "wb") as out:
                    shutil.copyfileobj(response, out)
            verify(path, sha)
            return
        except (HTTPException, OSError, ValueError):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def ensure_model(role):
    repo, revision, files = MODELS[role]
    folder = ROOT / "models/rag" / repo.split("/")[-1]
    folder.mkdir(parents=True, exist_ok=True)
    for filename, sha in files.items():
        path = folder / Path(filename).name
        if path.is_file():
            verify(path, sha)
            continue
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
        with tempfile.TemporaryDirectory(dir=folder) as temp:
            download = Path(temp) / path.name
            download_file(url, download, sha)
            download.replace(path)
    return folder


if __name__ == "__main__":
    for role in MODELS:
        print(ensure_model(role))
