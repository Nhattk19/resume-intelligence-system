"""Install the pinned llama.cpp Windows CUDA runtime for Qwen3.5."""

import sys
import tempfile
import zipfile
from pathlib import Path

from src.indexing.models import ROOT, download_file

BUILD = "b9500"
RUNTIME = ROOT / ".llama" / BUILD
PACKAGES = {
    f"llama-{BUILD}-bin-win-cuda-12.4-x64.zip": "b2b1a00f7470259b594cdd4cfc100c8fb53dc2070b83e6d2b715632e578136e7",
    "cudart-llama-bin-win-cuda-12.4-x64.zip": "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
}


def install():
    if sys.platform != "win32":
        raise SystemExit("Install llama-server on PATH for this platform.")
    RUNTIME.parent.mkdir(exist_ok=True)
    if RUNTIME.exists():
        raise SystemExit(f"Runtime directory already exists: {RUNTIME}")
    with tempfile.TemporaryDirectory(dir=RUNTIME.parent) as folder:
        target = Path(folder) / "runtime"
        target.mkdir()
        for name, checksum in PACKAGES.items():
            print(f"Downloading {name}", flush=True)
            dest = Path(folder) / name
            url = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/{name}"
            download_file(url, dest, checksum)
            with zipfile.ZipFile(dest) as archive:
                for item in archive.namelist():
                    file = Path(item).name
                    if file == "llama-server.exe" or file.lower().endswith(".dll"):
                        (target / file).write_bytes(archive.read(item))
        if not (target / "llama-server.exe").is_file():
            raise RuntimeError("Missing llama-server.exe")
        target.rename(RUNTIME)
    print(RUNTIME)


if __name__ == "__main__":
    install()
