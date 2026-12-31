"""Resolve names locally, retrieve within each CV and rerank all selected passages."""

import re
import time
import unicodedata

from src.indexing.embedding import Embedding
from src.indexing.vector_store import Store

from .reranker import Reranker


def normalize(s):
    s = unicodedata.normalize("NFKD", s.casefold().replace("đ", "d"))
    return " ".join(
        re.findall(r"\w+", "".join(c for c in s if not unicodedata.combining(c)))
    )


def contains(text, mention):
    return f" {mention} " in f" {normalize(text)} "


def criteria(jd):
    """Prefer requirements over benefits and other long sections of a Markdown JD."""
    sections = re.split(r"(?m)^#+\s+", jd)
    selected = []
    for section in sections:
        heading, _, body = section.partition("\n")
        if re.search(
            r"\b(requirements?|qualifications?|skills?|preferred|must have|nice to have|yeu cau|uu tien|ky nang)\b",
            normalize(heading),
        ):
            selected.append(body.strip())
    text = "\n".join(filter(None, selected)) or jd
    return [
        part.strip() for part in re.split(r"(?m)^\s*[-*+]\s+", text) if part.strip()
    ]


def resolve(catalog, plan):
    """Never use filenames as a source of candidate names."""
    selected = []
    for mention in plan.mentions:
        term = normalize(mention)
        if not term:
            return []
        exact = [k for k, d in catalog.items() if normalize(d["name"] or "") == term]
        partial = [k for k, d in catalog.items() if contains(d["name"] or "", term)]
        matches = (
            exact
            or partial
            or [
                k
                for k, d in catalog.items()
                if any(contains(page, term) for page in d["pages"])
            ]
        )
        if len(matches) != 1:
            return []
        key = matches[0]
        if not any(contains(page, term) for page in catalog[key]["pages"]):
            return []
        if key not in selected:
            selected.append(key)
    if plan.intent == "single_candidate" and len(selected) != 1:
        return []
    if plan.intent == "comparison" and selected and len(selected) < 2:
        return []
    return selected or list(catalog)


class Retriever:
    def __init__(self, config):
        self.rag = config["rag"]
        device = config.get("device", "auto")
        self.encoder = Embedding(config["cpu_threads"], device)
        self.reranker = Reranker(config["cpu_threads"], device)
        self.store = Store(self.rag)

    def close(self):
        self.store.close()

    def retrieve(self, question, keys, jd, *, ranking=None):
        started = time.perf_counter()
        requirements = criteria(jd) if jd else []
        query = "\n".join([question, *requirements])
        vectors = self.encoder.encode(requirements or [question])
        hits = []
        for key in keys:
            # Interleave criterion-specific lists, then rerank unique chunks only once.
            limit = self.rag["retrieve_k"]
            lists = [self.store.search(v, key, limit) for v in vectors]
            unique = {}
            for row in zip(*lists, strict=True):
                for p in row:
                    unique.setdefault(p["chunk_id"], p)
                if len(unique) >= limit:
                    break
            hits.extend(list(unique.values())[:limit])
        retrieved = time.perf_counter()
        ranked = self.reranker.rank(query, hits)
        self.last_timings = {
            "retrieval_seconds": round(retrieved - started, 6),
            "rerank_seconds": round(time.perf_counter() - retrieved, 6),
            "rerank_candidates": len(hits),
        }
        # Record the global order before grouping evidence by candidate.
        if ranking is not None:
            ranking.extend(dict.fromkeys((p["resume_id"], p["page"]) for p in ranked))
        limit = self.rag["rerank_k"] if len(keys) <= 2 else self.rag["per_candidate"]
        groups = {k: [] for k in keys}
        for hit in ranked:
            group = groups[hit["resume_id"]]
            if len(group) < limit:
                group.append(hit)
        self.last_timings["chunk_limit_per_resume"] = limit
        self.last_timings["kept_counts"] = [len(group) for group in groups.values()]
        return [hit for group in groups.values() for hit in group]
