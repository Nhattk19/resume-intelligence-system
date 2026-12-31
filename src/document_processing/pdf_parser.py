import cv2
import numpy as np
import pymupdf

from .preprocessor import clean


def native_lines(page):
    result = []
    for block in page.get_text(
        "dict", flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    )["blocks"]:
        for line in block.get("lines", []):
            text = clean("".join(s["text"] for s in line["spans"]))
            box = pymupdf.Rect(line["bbox"]) * page.rotation_matrix
            if text:
                result.append({"text": text, "bbox": [round(v, 2) for v in box]})
    return result


def read_pdf(path, ocr, dpi):
    with pymupdf.open(path) as doc:
        for page in doc:
            width, height = page.rect.width, page.rect.height
            blocks = native_lines(page)
            text = "".join(b["text"] for b in blocks)
            # A page number alone over a scan is not a usable text layer.
            sparse_scan = len(text) < 80 and any(
                pymupdf.Rect(img["bbox"]).get_area() > width * height * 0.45
                for img in page.get_image_info()
            )
            method = "native"
            if not text or sparse_scan or text.count("\ufffd") > 0.05 * len(text):
                pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csRGB, alpha=False)
                rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, 3
                )
                detected = ocr.read(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), width, height)
                if detected or not blocks:
                    method, blocks = "ocr", detected
            yield page.number + 1, width, height, method, blocks
