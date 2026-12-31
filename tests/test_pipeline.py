import json
import subprocess
import sys
from pathlib import Path

import pymupdf
import pytest
from PIL import Image

from src.document_processing.pipeline import discover, process
from src.document_processing.preprocessor import reading_order


class FakeOCR:
    def read(self, image, width, height):
        assert image.shape[2] == 3
        return [{"text": "scanned line", "bbox": [0, 0, 10, 10]}]


def test_mixed_pdf(tmp_path):
    path = tmp_path / "candidate.pdf"
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((20, 30), "First page")
        page = pdf.new_page()
        page.insert_text((20, 30), "2")
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
        pix.clear_with(255)
        page.insert_image(page.rect, pixmap=pix, keep_proportion=False)
        pdf.save(path)
    pages = process("candidate", [path], FakeOCR(), 120)["pages"]
    assert [p["extraction_method"] for p in pages] == ["native", "ocr"]
    assert [p["page"] for p in pages] == [1, 2]
    assert pages[1]["unit"] == "pt"


def test_images(tmp_path):
    for i in reversed(range(1, 11)):
        Image.new("RGB", (40, 30)).save(tmp_path / f"test_p{i}.JPG")
    paths = discover(tmp_path)["test"]
    doc = process("test", paths, FakeOCR(), 120)
    assert doc["total_pages"] == 10
    assert doc["pages"][1]["source_file"] == "test_p2.JPG"
    assert doc["pages"][-1]["page"] == 10


@pytest.mark.parametrize(
    "names", [["a_p2.jpg"], ["a.png", "a.pdf"], ["a_p1.jpg", "a_p1.png"]]
)
def test_ambiguous_input(tmp_path, names):
    for name in names:
        (tmp_path / name).touch()
    with pytest.raises(ValueError):
        discover(tmp_path)


def test_gutter():
    lines = [{"bbox": [x, y, x + 30, y + 5]} for y in (20, 40, 60) for x in (5, 60)]
    lines.append({"bbox": [5, 96, 30, 99]})
    ordered = reading_order(lines, 100, 100)
    assert [line["bbox"][0] for line in ordered] == [5] * 3 + [60] * 3 + [5]


def test_column_margins_keep_header_and_footer_in_page_order():
    body = [{"bbox": [x, y, x + 30, y + 5]} for y in (20, 40, 60) for x in (5, 60)]
    head = {"bbox": [60, 5, 88, 9]}
    end = {"bbox": [4, 94, 21, 97]}
    ordered = reading_order([end, *body, head], 100, 100)
    assert ordered == [head, *body[::2], *body[1::2], end]


def test_cli_without_labels(tmp_path):
    folder = tmp_path / "raw"
    folder.mkdir()
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text(
            (20, 40),
            "Jane Doe\nSkills: C++, Java\nEducation\nBSc in Physics\nTest College, 2021",
        )
        pdf.save(folder / "Wrong_Name.pdf")
    run = Path(__file__).resolve().parents[1] / "run.py"
    subprocess.run(
        [
            sys.executable,
            run,
            "extract",
            "--input",
            "raw",
            "--output",
            "out",
            "--processed-dir",
            "pages",
        ],
        cwd=tmp_path,
        check=True,
    )
    result = json.loads((tmp_path / "out/Wrong_Name.json").read_text())
    assert result["name"] == "Jane Doe"
    assert result["skills"] == ["C++", "Java"]
    assert result["education"][0]["field"] == "Physics"
    assert result["phone"] is None and result["projects"] == []
    assert (tmp_path / "pages/Wrong_Name.json").is_file()
