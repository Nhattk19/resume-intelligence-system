"""Score each question and passage together, independently of cosine similarity."""

import numpy as np

from src.indexing.embedding import Encoder


class Reranker(Encoder):
    def __init__(self, threads, device="auto"):
        super().__init__("reranker", threads, device)

    def rank(self, query, passages):
        if not passages:
            return []
        pairs = [(query, p["text"]) for p in passages]
        scores = np.concatenate(list(self.batches(pairs))).ravel()
        return [passages[i] for i in np.argsort(-scores, kind="stable")]
