"""Exercise local device selection without loading CUDA or calling external services."""

import sys
from types import SimpleNamespace

import httpx
import pytest

import install
from src import device
from src.chatbot.query_processor import Plan
from src.chatbot.qwen import Qwen
from src.document_processing.ocr import OCR
from src.indexing import embedding


def test_auto_setup(monkeypatch):
    monkeypatch.setattr(install.importlib.metadata, "distributions", list)
    monkeypatch.setattr(install.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(sys, "version_info", (3, 11, 0))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(install, "cuda_available", lambda: True)
    assert install.choose_runtime() == "gpu"
    assert install.choose_runtime("cpu") == "cpu"
    assert "linux_x86_64" in install.runtime_packages("gpu")[1]
    monkeypatch.setattr(install, "cuda_available", lambda: False)
    assert install.choose_runtime() == "cpu"
    assert install.choose_runtime("gpu") == "gpu"
    assert "paddlepaddle==" in install.runtime_packages("cpu")[1]


def test_reuse_existing_gpu_install(monkeypatch):
    installed = [SimpleNamespace(name="paddlepaddle-gpu", version="3.3.1")]
    monkeypatch.setattr(install.importlib.metadata, "distributions", lambda: installed)
    assert install.choose_runtime() == "gpu"
    assert "paddlepaddle-gpu==3.3.1" in install.runtime_packages("gpu")
    with pytest.raises(SystemExit, match="clean environment"):
        install.choose_runtime("cpu")
    installed.append(SimpleNamespace(name="onnxruntime", version="1.32.0"))
    with pytest.raises(SystemExit, match="Mixed"):
        install.choose_runtime()


def test_device_policy(monkeypatch):
    monkeypatch.setattr(device, "cuda_available", lambda: True)
    assert device.prefer_gpu("demo", "auto")
    assert not device.prefer_gpu("demo", "auto", supported=False)
    assert not device.prefer_gpu("demo", "cpu")
    monkeypatch.setattr(device, "cuda_available", lambda: False)
    assert not device.prefer_gpu("demo", "gpu:0")
    with pytest.raises(ValueError):
        device.prefer_gpu("demo", "unknown")


@pytest.mark.parametrize("stage", ["load", "predict"])
def test_ocr_cpu_retry_is_sticky(monkeypatch, stage):
    ocr = OCR({})
    ocr.device = "gpu:0"
    calls = []

    def load(selected):
        calls.append(selected)
        if selected == "gpu:0" and stage == "load":
            raise RuntimeError("no CUDA")

        def predict(image):
            if selected == "gpu:0":
                raise MemoryError
            yield image

        return SimpleNamespace(predict=predict)

    monkeypatch.setattr(ocr, "_load", load)
    for page in ["first", "second"]:
        assert ocr._predict_with_fallback(page) == page
    assert calls == ["gpu:0", "cpu"]


@pytest.mark.parametrize("stage", ["load", "run", "implicit"])
def test_onnx_cpu_retry(monkeypatch, stage):
    enc = embedding.Encoder.__new__(embedding.Encoder)
    enc.role, enc.model_path, enc.options = "embedding", "dummy", SimpleNamespace()
    calls = []

    def session(path, opts, providers):
        gpu = "CUDAExecutionProvider" in providers
        calls.append(gpu)
        if gpu and stage == "load":
            raise OSError("Missing CUDA library")

        def run(_, data):
            if gpu and stage == "run":
                raise RuntimeError("CUDA allocation failed")
            return [data]

        return SimpleNamespace(
            run=run,
            disable_fallback=lambda: None,
            get_providers=lambda: (
                ["CPUExecutionProvider"] if stage == "implicit" else providers
            ),
        )

    monkeypatch.setattr(device, "cuda_available", lambda: True)
    monkeypatch.setattr(
        embedding.ort,
        "get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    monkeypatch.setattr(
        embedding.ort, "preload_dlls", lambda **kwargs: None, raising=False
    )
    monkeypatch.setattr(embedding.ort, "InferenceSession", session)
    enc.session = enc._load("auto")
    assert enc._infer("first") == "first"
    assert enc._infer("second") == "second"
    assert not enc.gpu and calls == ([True] if stage == "implicit" else [True, False])


def test_cpu_error_visible():
    engine = OCR({})
    engine.device = "cpu"

    def failed(image):
        raise ValueError("CPU prediction failed")

    engine.engine = SimpleNamespace(predict=failed)
    with pytest.raises(ValueError, match="CPU prediction failed"):
        engine._predict_with_fallback(None)


def test_qwen_retries_local_cpu_without_changing_model(monkeypatch):
    model = Qwen.__new__(Qwen)
    model.gpu = True
    model.model = "local"
    model.settings = {"temperature": 0, "seed": 42}
    model.calls = model.in_tokens = model.out_tokens = model.invalid_json = 0
    calls = []

    def post(url, json):
        calls.append((model.gpu, json["model"]))
        if model.gpu:
            return httpx.Response(500)
        plan = Plan(intent="out_of_domain", mentions=[], language="en")
        return httpx.Response(
            200,
            json={
                "usage": {"prompt_tokens": 4, "completion_tokens": 2},
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": plan.model_dump_json()},
                    }
                ],
            },
        )

    model.client = SimpleNamespace(post=post)
    monkeypatch.setattr(model, "close", lambda: None)
    monkeypatch.setattr(model, "_start", lambda: None)
    assert model.generate("system", {}, Plan).intent == "out_of_domain"
    assert calls == [(True, "local"), (False, "local")]
