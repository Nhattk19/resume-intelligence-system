"""Turn local passages into references to exact page intervals."""

import re

from .gemini import InvalidResponse


def quote(catalog, span):
    key, number, start, end = span
    pages = catalog[key]["pages"]
    if not 1 <= number <= len(pages) or not 0 <= start < end <= len(pages[number - 1]):
        raise ValueError("Invalid page or offset. Rebuild the index.")
    return {"resume_id": key, "page": number, "quote": pages[number - 1][start:end]}


def evidence(catalog, passages):
    refs = {}
    seen = set()
    items = []
    for p in passages:
        key, number = p["resume_id"], p["page"]
        start, end = p["start"], p["end"]
        if quote(catalog, (key, number, start, end))["quote"] != p["text"]:
            raise ValueError("Index does not match source text. Rebuild the index.")
        # Keep adjacent short lines together so headings retain their context.
        lines = list(re.finditer(r"[^\r\n]+", p["text"]))
        i = 0
        while i < len(lines):
            lo = lines[i].start()
            i += 1
            while i < len(lines) and lines[i].end() - lo <= 240:
                i += 1
            hi = lines[i - 1].end()
            span = (key, number, start + lo, start + hi)
            if span in seen or not p["text"][lo:hi].strip():
                continue
            seen.add(span)
            ref = f"E{len(refs) + 1}"
            refs[ref] = span
            items.append(
                {"id": ref, "candidate": catalog[key]["name"], "text": p["text"][lo:hi]}
            )
    return items, refs


def assemble(draft, catalog, refs, required, *, trace=None):
    if not draft.answerable:
        if draft.claims:
            raise InvalidResponse("Refusal contains claims")
        return None
    if not draft.claims:
        raise InvalidResponse("Empty answer")
    citations = []
    claims = []
    for claim in draft.claims:
        ids = []
        if not claim.text.strip() or not claim.evidence_ids:
            raise InvalidResponse("Unsupported claim")
        for ref in claim.evidence_ids:
            if ref not in refs:
                raise InvalidResponse("Unknown evidence ID")
            citation = quote(catalog, refs[ref])
            if citation not in citations:
                citations.append(citation)
            ids.append(f"C{citations.index(citation) + 1}")
        claims.append(
            {"text": claim.text.strip(), "citation_ids": list(dict.fromkeys(ids))}
        )
    if not set(required).issubset({c["resume_id"] for c in citations}):
        raise InvalidResponse("Missing comparison evidence")
    if trace is not None:
        trace["claims"] = claims
    return {
        "answer": " ".join(c.text.strip() for c in draft.claims),
        "answerable": True,
        "citations": citations,
    }
