"""Load PaddleOCR only on the first page requiring OCR."""

import hashlib
import json
import os
from pathlib import Path

from src.device import log_device, prefer_gpu

from .preprocessor import clean, prepare

ROOT = Path(__file__).resolve().parents[2]


def verify_models(config):
    """Resolve both model directories before allowing Paddle to initialize."""
    base = ROOT / config["model_dir"]
    manifest = base.parent / "checksums.json"
    checksums = json.loads(manifest.read_text(encoding="utf-8"))
    directories = []
    for key in ("detection_model", "recognition_model"):
        directory = base / config[key]
        for name in ("inference.json", "inference.yml", "inference.pdiparams"):
            path = directory / name
            relative = path.relative_to(manifest.parent).as_posix()
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing OCR file: {path}. Restore models/ from the repository."
                )
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != checksums.get(relative):
                raise ValueError(
                    f"OCR checksum mismatch: {path}. Restore models/ from the repository."
                )
        directories.append(str(directory))
    return directories


class OCR:
    def __init__(self, config):
        self.config = config
        self.engine = None
        self.device = None

    def _load(self, device):
        from paddleocr import PaddleOCR

        detection_dir, recognition_dir = self.directories
        return PaddleOCR(
            device=device,
            text_detection_model_name=self.config["detection_model"],
            text_detection_model_dir=detection_dir,
            text_recognition_model_name=self.config["recognition_model"],
            text_recognition_model_dir=recognition_dir,
            text_det_limit_side_len=1920,
            text_det_limit_type="max",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,
            cpu_threads=self.config["cpu_threads"],
        )

    def _predict(self, image):
        if self.engine is None:
            self.engine = self._load(self.device)
            if self.device == "gpu:0":
                log_device("PaddleOCR", self.device)
        return next(iter(self.engine.predict(image)))

    def _predict_with_fallback(self, image):
        try:
            return self._predict(image)
        except Exception as exc:
            # Paddle's native CUDA and memory errors vary across releases.
            if self.device != "gpu:0":
                raise
            log_device(
                "PaddleOCR", "cpu", f"GPU failed: {type(exc).__name__}, retrying page"
            )
            self.engine = None
            self.device = "cpu"
        return self._predict(image)

    def read(self, image, width, height):
        if self.device is None:
            self.directories = verify_models(self.config)
            os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
            import paddle

            gpu = prefer_gpu(
                "PaddleOCR",
                self.config.get("device", "auto"),
                paddle.is_compiled_with_cuda(),
            )
            self.device = "gpu:0" if gpu else "cpu"
        image = prepare(image, self.config["max_side"])
        result = self._predict_with_fallback(image)
        sx, sy = width / image.shape[1], height / image.shape[0]
        blocks = []
        for raw, box, score in zip(
            result["rec_texts"], result["rec_boxes"], result["rec_scores"], strict=True
        ):
            text = clean(raw)
            if text:
                x0, y0, x1, y1 = map(float, box)
                bbox = [x0 * sx, y0 * sy, x1 * sx, y1 * sy]
                blocks.append(
                    {
                        "text": text,
                        "bbox": [round(v, 2) for v in bbox],
                        "confidence": round(float(score), 4),
                    }
                )
        return blocks
