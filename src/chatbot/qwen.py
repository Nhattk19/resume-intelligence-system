"""One loopback-only llama.cpp process per CLI run. No external fallback."""

import json
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack

import httpx
from pydantic import ValidationError

from src.device import log_device, prefer_gpu

from .gemini import InvalidResponse
from .qwen_model import MODEL, SHA256, ensure_weights
from .setup_llama import BUILD, RUNTIME


class Qwen:
    refuse_invalid_output = True

    def __init__(self, model, settings, device="auto"):
        if model != MODEL:
            raise ValueError(f"Expected {MODEL}")
        self.model = model
        self.settings = settings
        self.calls = self.invalid_json = self.in_tokens = self.out_tokens = 0
        bundled = RUNTIME / "llama-server.exe"
        self.runtime = BUILD if bundled.is_file() else "PATH"
        exe = str(bundled) if bundled.is_file() else shutil.which("llama-server")
        if not exe:
            raise RuntimeError(
                "Install llama-server on PATH or run python -m src.chatbot.setup_llama on Windows."
            )
        self.exe = exe
        self.weights = ensure_weights()
        self.gpu = prefer_gpu("Qwen", device, settings["gpu_layers"] != 0)
        try:
            self._start()
        except (RuntimeError, OSError) as exc:
            if not self.gpu:
                raise
            self._fallback(exc)

    def _fallback(self, exc):
        log_device("Qwen", "cpu", f"GPU server failed: {type(exc).__name__}")
        self.gpu = False
        self._start()

    def _start(self):
        settings = self.settings
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        key = secrets.token_hex(24)
        self.resources = ExitStack()
        self.process = None
        try:
            self.client = self.resources.enter_context(
                httpx.Client(
                    base_url=f"http://127.0.0.1:{port}",
                    headers={"Authorization": "Bearer " + key},
                    trust_env=False,
                    timeout=300,
                )
            )
            self.log = self.resources.enter_context(tempfile.TemporaryFile())  # noqa: SIM115 - managed by ExitStack
            self.process = subprocess.Popen(
                [
                    self.exe,
                    "-m",
                    str(self.weights),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                    "--api-key",
                    key,
                    "--parallel",
                    "1",
                    "-c",
                    str(settings["context_size"]),
                    "-ngl",
                    str(settings["gpu_layers"] if self.gpu else 0),
                    "--device",
                    "CUDA0" if self.gpu else "none",
                    "--no-context-shift",
                    "--jinja",
                    "--reasoning",
                    "on" if settings.get("enable_thinking", False) else "off",
                    "-fa",
                    "on",
                    "-ctk",
                    settings["kv_cache"],
                    "-ctv",
                    settings["kv_cache"],
                ],
                stdout=self.log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self.wait_until_ready()
            if self.gpu:
                log_device("Qwen", "gpu:0", "llama.cpp CUDA0")
        except BaseException:
            self.close()
            raise

    def wait_until_ready(self):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                self.log.seek(0)
                tail = self.log.read().decode(errors="replace")[-1000:]
                raise RuntimeError(f"llama-server failed to start: {tail}")
            try:
                if self.client.get("/health", timeout=2).is_success:
                    print(f"Local model ready: {self.model}", file=sys.stderr)
                    return
            except httpx.TransportError:
                pass
            time.sleep(0.25)
        raise RuntimeError("Timed out starting llama-server")

    def close(self):
        try:
            if self.process is not None and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        finally:
            self.resources.close()

    def usage(self):
        return {
            "calls": self.calls,
            "external_calls": 0,
            "invalid_json": self.invalid_json,
            "input_tokens": self.in_tokens,
            "output_tokens": self.out_tokens,
            "estimated_usd": 0.0,
            "runtime": self.runtime,
            "weights_sha256": SHA256,
            "enable_thinking": self.settings.get("enable_thinking", False),
        }

    def generate(self, system, data, schema, *, routing=False):
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
            ],
            "temperature": self.settings["temperature"],
            "seed": self.settings["seed"],
            "chat_template_kwargs": {
                "enable_thinking": self.settings.get("enable_thinking", False)
            },
            "max_tokens": 512 if routing else 4096,
            "response_format": {
                "type": "json_object",
                "schema": schema.model_json_schema(),
            },
        }
        start = time.monotonic()
        try:
            response = self._request(body)
        except RuntimeError as exc:
            if not getattr(self, "gpu", False):
                raise
            self.close()
            self._fallback(exc)
            response = self._request(body)
        if not response.is_success:
            raise RuntimeError(
                f"llama-server HTTP {response.status_code}. Check context_size and runtime."
            )
        self.calls += 1
        stage = "routing" if routing else "answer"
        print(f"{stage} {time.monotonic() - start:.2f}s (local)", file=sys.stderr)
        try:
            result = response.json()
            self.in_tokens += result["usage"]["prompt_tokens"]
            self.out_tokens += result["usage"]["completion_tokens"]
            choice = result["choices"][0]
            if choice["finish_reason"] == "length":
                raise RuntimeError(
                    "Generation truncated. Check context and output token limits."
                )
            return schema.model_validate_json(choice["message"]["content"], strict=True)
        except (ValidationError, KeyError, TypeError, IndexError, json.JSONDecodeError):
            self.invalid_json += 1
            raise InvalidResponse("Qwen returned invalid structured output") from None

    def _request(self, body):
        try:
            response = self.client.post("/v1/chat/completions", json=body)
        except httpx.TransportError as exc:
            raise RuntimeError("Local llama-server unavailable") from exc
        if response.status_code >= 500:
            raise RuntimeError(f"Local llama-server HTTP {response.status_code}")
        return response
