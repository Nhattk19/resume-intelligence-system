"""Fetch the pinned Qwen3.5 Q6_K weights only for local inference."""

import tempfile
from pathlib import Path

from src.indexing.models import ROOT, download_file, verify

MODEL = "Qwen3.5-4B-Q6_K"
REVISION = "e87f176479d0855a907a41277aca2f8ee7a09523"
SHA256 = "fdedd781c9ce676ab66b018ca247ff78e8a33c98098a822c1e2d5075e7718f66"
URL = f"https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/{REVISION}/{MODEL}.gguf"


def ensure_weights():
    path = ROOT / "models/llm" / f"{MODEL}.gguf"
    if path.is_file():
        verify(path, SHA256)
    else:
        path.parent.mkdir(exist_ok=True, parents=True)
        print(f"Downloading {path.name} (3.53 GB)", flush=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            download = Path(tmp) / path.name
            download_file(URL, download, SHA256)
            download.replace(path)
    return path


if __name__ == "__main__":
    print(ensure_weights())
