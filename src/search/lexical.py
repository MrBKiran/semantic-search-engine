"""Keyword ranking with BM25."""
import re

import numpy as np
from rank_bm25 import BM25Okapi


def tokenize(text):
    """Lower-case letters and digits. Hyphens split, so "IL-6" matches "IL 6"."""
    return re.findall(r"[^\W_]+", text.lower())


class Lexical:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.tokens = [tokenize(t) for t in texts]
        self.set_parameters(k1, b)

    def set_parameters(self, k1, b):
        self.index = BM25Okapi(self.tokens, k1=k1, b=b)

    def rank(self, query, n=50):
        """Row numbers, best first. Documents sharing no word with the query are left out."""
        words = [w for w in tokenize(query) if w in self.index.idf]
        if not words:
            return []
        scores = self.index.get_scores(words)
        order = np.argsort(-scores, kind="stable")[:n]
        return [int(i) for i in order if scores[i] > 0]
