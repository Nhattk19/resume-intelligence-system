"""Local BGE models with separate tokenizers for text slicing and inference."""

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from src.device import log_device, prefer_gpu

from .models import ensure_model


class Encoder:
    def __init__(self, role, threads, device="auto"):
        folder = ensure_model(role)
        self.role = role
        self.model_path = str(folder / "model_quantized.onnx")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.options = opts
        self.session = self._load(device)
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.batch_tokenizer = Tokenizer.from_str(self.tokenizer.to_str())
        self.batch_tokenizer.enable_truncation(max_length=512)
        self.batch_tokenizer.enable_padding(
            pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>"
        )

    def _cpu(self):
        return ort.InferenceSession(
            self.model_path, self.options, providers=["CPUExecutionProvider"]
        )

    def _load(self, device):
        self.gpu = False
        if prefer_gpu(
            self.role, device, "CUDAExecutionProvider" in ort.get_available_providers()
        ):
            try:
                if hasattr(ort, "preload_dlls"):
                    ort.preload_dlls(directory="")
                # Quantized BGE graphs include CPU-only kernels.
                self.options.log_severity_level = 3
                session = ort.InferenceSession(
                    self.model_path,
                    self.options,
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                )
                self.gpu = "CUDAExecutionProvider" in session.get_providers()
                if self.gpu:
                    session.disable_fallback()  # Retry the batch explicitly and log the switch.
                    log_device(self.role, "gpu:0 + cpu", "CUDAExecutionProvider")
                else:
                    log_device(self.role, "cpu", "ONNX Runtime could not activate CUDA")
                return session
            except Exception as exc:  # noqa: BLE001 - retry native provider failures once on CPU
                self.gpu = False
                log_device(self.role, "cpu", f"CUDA init failed: {type(exc).__name__}")
        return self._cpu()

    def _infer(self, data):
        try:
            return self.session.run(None, data)[0]
        except Exception as exc:
            if not self.gpu:
                raise
            log_device(
                self.role, "cpu", f"GPU failed: {type(exc).__name__}, retrying batch"
            )
            self.gpu = False
        self.session = self._cpu()
        return self.session.run(None, data)[0]

    def batches(self, inputs, batch_size=4):
        for i in range(0, len(inputs), batch_size):
            tokens = self.batch_tokenizer.encode_batch(inputs[i : i + batch_size])
            data = {
                "input_ids": np.asarray([t.ids for t in tokens], dtype=np.int64),
                "attention_mask": np.asarray(
                    [t.attention_mask for t in tokens], dtype=np.int64
                ),
            }
            yield self._infer(data)


class Embedding(Encoder):
    def __init__(self, threads, device="auto"):
        super().__init__("embedding", threads, device)

    def encode(self, texts):
        vectors = np.concatenate([batch[:, 0, :] for batch in self.batches(texts)])
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-12)
