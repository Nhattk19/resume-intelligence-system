"""Page-local heading boundaries with the same token windows inside each section."""

from src.extraction.extractor import section

from .chunker import chunks


def sections(text):
    start = pos = 0
    current = None
    for line in text.splitlines(keepends=True):
        label, _ = section(line.strip().strip("•▪·").strip())
        if label:
            if text[start:pos].strip():
                yield start, pos, current or "header"
            start, current = pos, label
        pos += len(line)
    if text[start:].strip():
        yield start, len(text), current or "unknown"


def section_chunks(doc, tokenizer, size=256, overlap=48):
    yield from chunks(doc, tokenizer, size, overlap, split_page=sections)
