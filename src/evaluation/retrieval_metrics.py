"""Page-level retrieval metrics after cross-encoder reranking."""

from statistics import mean


def page_key(citation):
    return citation["resume_id"], citation["page"]


def score_ranking(citations, ranking):
    relevant = {page_key(c) for c in citations}
    if not relevant:
        raise ValueError("Answerable questions require source pages")
    pages = list(dict.fromkeys(ranking))
    return {
        "recall@3": len(relevant.intersection(pages[:3])) / len(relevant),
        "mrr": next((1 / i for i, p in enumerate(pages, 1) if p in relevant), 0.0),
    }


def summarize(rows):
    return {
        "questions": len(rows),
        **({k: mean(r[k] for r in rows) for k in rows[0]} if rows else {}),
    }
