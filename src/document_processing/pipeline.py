import re
from collections import defaultdict

from .pdf_parser import read_pdf
from .preprocessor import read_image, reading_order

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


def discover(folder):
    groups = defaultdict(dict)
    single = set()
    for path in sorted(folder.iterdir()):
        ext = path.suffix.lower()
        if not path.is_file() or ext not in IMAGE_TYPES | {".pdf"}:
            continue
        match = (
            re.fullmatch(r"(.+)_p(\d+)", path.stem, re.IGNORECASE)
            if ext in IMAGE_TYPES
            else None
        )
        key, number = (match[1], int(match[2])) if match else (path.stem, 1)
        if number in groups[key] or key in single or (not match and groups[key]):
            raise ValueError(f"Ambiguous files for {key}: {path}")
        if not match:
            single.add(key)
        groups[key][number] = path
    if not groups:
        raise ValueError(f"No PDF or image files in {folder}")
    for key, pages in groups.items():
        if sorted(pages) != list(range(1, len(pages) + 1)):
            raise ValueError(f"Missing or invalid page number for {key}")
    return {key: [pages[n] for n in sorted(pages)] for key, pages in groups.items()}


def make_page(path, number, width, height, method, blocks):
    lines = reading_order(blocks, width, height)
    for order, line in enumerate(lines):
        line["order"] = order
    return {
        "page": number,
        "source_file": path.name,
        "extraction_method": method,
        "width": width,
        "height": height,
        "unit": "pt" if path.suffix.lower() == ".pdf" else "px",
        "text": "\n".join(line["text"] for line in lines),
        "blocks": lines,
    }


def process(key, paths, ocr, dpi):
    if paths[0].suffix.lower() == ".pdf":
        pages = [make_page(paths[0], *parts) for parts in read_pdf(paths[0], ocr, dpi)]
    else:
        pages = []
        for n, path in enumerate(paths, 1):
            image = read_image(path)
            h, w = image.shape[:2]
            pages.append(make_page(path, n, w, h, "ocr", ocr.read(image, w, h)))
    if not any(page["text"] for page in pages):
        raise ValueError("No readable text found")
    return {"resume_id": key, "total_pages": len(pages), "pages": pages}
