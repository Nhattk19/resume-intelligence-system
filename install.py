"""One-command installation into a Python 3.11 virtual environment."""

import argparse
import importlib.metadata
import importlib.util
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from src.device import cuda_available

ROOT = Path(__file__).resolve().parent


def choose_runtime(requested="auto"):
    installed = {pkg.name.lower() for pkg in importlib.metadata.distributions()}
    cpu = bool(installed & {"paddlepaddle", "onnxruntime"})
    gpu = bool(installed & {"paddlepaddle-gpu", "onnxruntime-gpu"})
    if cpu and gpu:
        raise SystemExit(
            "Mixed CPU/GPU packages. Run install.py in a clean virtual environment."
        )
    if cpu or gpu:
        existing = "gpu" if gpu else "cpu"
        if requested not in ("auto", existing):
            raise SystemExit(
                f"Already using {existing}. Switch in a clean environment."
            )
        return existing
    supported = (
        sys.version_info[:2] == (3, 11)
        and sys.platform in ("win32", "linux")
        and platform.machine().lower() in ("x86_64", "amd64")
    )
    if requested == "gpu" and not supported:
        raise SystemExit("GPU wheels require CPython 3.11 x64 on Windows or Linux.")
    if requested != "auto":
        return requested
    return "gpu" if supported and cuda_available() else "cpu"


def runtime_packages(runtime):
    if runtime == "cpu":
        return ["onnxruntime==1.32.0", "paddlepaddle==3.3.1"]
    tag = "win_amd64" if sys.platform == "win32" else "linux_x86_64"
    paddle = (
        "paddlepaddle-gpu @ https://paddle-whl.bj.bcebos.com/stable/cu126/"
        f"paddlepaddle-gpu/paddlepaddle_gpu-3.3.1-cp311-cp311-{tag}.whl"
    )
    # A matching wheel may already be installed from a local file.
    if any(
        dist.name.lower() == "paddlepaddle-gpu" and dist.version == "3.3.1"
        for dist in importlib.metadata.distributions()
    ):
        paddle = "paddlepaddle-gpu==3.3.1"
    return ["onnxruntime-gpu==1.23.2", paddle]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", choices=("auto", "gpu", "cpu"), default="auto")
    runtime = choose_runtime(parser.parse_args().runtime)
    print(f"Installing requirements.txt + {runtime} in {sys.prefix}", flush=True)
    if importlib.util.find_spec("pip"):
        cmd = [sys.executable, "-m", "pip", "install"]
    elif shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable]
    else:
        raise SystemExit("Missing installer. Run python -m ensurepip first.")
    return subprocess.call(
        [*cmd, "-r", "requirements.txt", *runtime_packages(runtime)], cwd=ROOT
    )


if __name__ == "__main__":
    sys.exit(main())
