"""Convert inputs to BGR, then preserve line boxes in reading order."""

import re
import unicodedata

import cv2
import numpy as np
from PIL import Image, ImageOps


def read_image(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGBA")
        canvas = Image.new("RGB", image.size, "white")
        canvas.paste(image, mask=image.getchannel("A"))
        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def prepare(image, max_side):
    height, width = image.shape[:2]
    scale = min(max_side / max(height, width), max(1, 1200 / max(height, width)))
    if scale != 1:
        mode = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=mode)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(gray, [1, 99])
    if 20 < hi - lo < 140:
        gray = np.clip((gray.astype(float) - lo) * 255 / (hi - lo), 0, 255).astype(
            "uint8"
        )
        image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    return image


def clean(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def reading_order(blocks, width, height):
    """Look for a persistent gutter below the header. Keep spanning lines in place."""
    blocks = sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))
    top, bottom = 0.12 * height, 0.94 * height
    body = [b["bbox"] for b in blocks if top < b["bbox"][1] < bottom]
    best, split = 0, None
    for percent in range(20, 81):
        x = width * percent / 100
        left = [b for b in body if b[2] < x]
        right = [b for b in body if b[0] > x]
        crossing = len(body) - len(left) - len(right)
        if min(len(left), len(right)) < 3 or crossing > len(body) * 0.12:
            continue
        overlap = min(left[-1][1], right[-1][1]) - max(left[0][1], right[0][1])
        if overlap < height * 0.12:
            continue
        gap = min(b[0] for b in right) - max(b[2] for b in left)
        score = min(len(left), len(right)) - 4 * crossing + gap / width
        if score > best:
            best, split = score, x

    if split is None:
        return blocks
    # Keep the same margins for detection and ordering. A short footer
    # aligned with column one must follow the entire two-column body.
    ordered, left, right, footer = [], [], [], []
    for block in blocks:
        x0, y0, x1, _ = block["bbox"]
        if y0 <= top:
            ordered.append(block)
        elif y0 >= bottom:
            footer.append(block)
        elif x1 < split:
            left.append(block)
        elif x0 > split:
            right.append(block)
        else:
            ordered.extend(left + right + [block])
            left, right = [], []
    return ordered + left + right + footer
