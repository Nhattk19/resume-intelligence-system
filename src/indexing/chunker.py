"""Bounded token windows. Offsets always refer to the unmodified page text."""

import re


def token_windows(text, tokenizer, size, overlap):
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    start = 0
    while start < len(offsets):
        stop = min(start + size, len(offsets))
        if stop < len(offsets):
            # Prefer complete sentences near the end, avoiding tiny windows.
            lower = start + max(overlap + 1, int(size * 0.75))
            for i in range(stop, lower - 1, -1):
                end = offsets[i - 1][1]
                if re.match(r"[.!?]\s|\s*\n", text[end - 1 : end + 2]):
                    stop = i
                    break
        lo, hi = offsets[start][0], offsets[stop - 1][1]
        if text[lo:hi].strip():
            yield lo, hi
        if stop == len(offsets):
            break
        start = stop - overlap


def chunks(doc, tokenizer, size=256, overlap=48, *, split_page=None):
    """Tokenize each contiguous span separately, retaining original page offsets."""
    if not 0 <= overlap < size <= 480:
        raise ValueError("Expected 0 <= overlap < chunk_size <= 480")
    for n, page in enumerate(doc["pages"], 1):
        if page["page"] != n:
            raise ValueError("Pages must be consecutive and one-based")
        text = page["text"]
        ranges = []
        pos = 0
        for block in page.get("blocks", []):
            end = pos + len(block["text"])
            ranges.append((pos, end, block["order"]))
            pos = end + 1
        spans = split_page(text) if split_page else [(0, len(text), None)]
        for start, stop, label in spans:
            for a, b in token_windows(text[start:stop], tokenizer, size, overlap):
                lo, hi = start + a, start + b
                hit = {
                    "resume_id": doc["resume_id"],
                    "page": n,
                    "source_file": page["source_file"],
                    "chunk_id": f"{doc['resume_id']}:p{n}:{lo}-{hi}",
                    "block_orders": [
                        order for x, y, order in ranges if x < hi and y > lo
                    ],
                    "start": lo,
                    "end": hi,
                    "text": text[lo:hi],
                }
                if label:
                    hit.update(section=label, strategy="section")
                yield hit
