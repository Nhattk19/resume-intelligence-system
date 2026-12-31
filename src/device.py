"""Local device policy. Components fall back independently, never to an API."""

import ctypes
import os
import sys

DEVICES = ("auto", "gpu:0", "cpu")


def cuda_available():
    """Probe the driver, even when the CUDA toolkit or nvidia-smi is absent."""
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in {"-1", ""}:
        return False
    try:
        driver = ctypes.CDLL(
            "nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1"
        )
        count = ctypes.c_int()
        return (
            driver.cuInit(0) == 0
            and driver.cuDeviceGetCount(ctypes.byref(count)) == 0
            and count.value > 0
        )
    except (AttributeError, OSError):
        return False


def log_device(component, device, reason=""):
    detail = f" ({reason})" if reason else ""
    print(f"[device] {component} -> {device}{detail}", file=sys.stderr, flush=True)


def prefer_gpu(component, requested, supported=True):
    if requested not in DEVICES:
        raise ValueError(f"Unknown device: {requested}")
    if requested == "cpu":
        log_device(component, "cpu", "requested")
    elif not supported:
        log_device(component, "cpu", "CUDA backend not installed")
    elif not cuda_available():
        log_device(component, "cpu", "CUDA device unavailable")
    else:
        return True
    return False
