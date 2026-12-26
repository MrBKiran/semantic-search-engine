"""One index, three ways to search it."""
from . import dense
from .fusion import fuse
from .lexical import Lexical

METHODS = ["keyword", "semantic", "hybrid"]


class Engine:
    def __init__(self, docs, vectors, k1=1.5, b=0.75, k=60):
        self.docs, self.vectors, self.k = docs, vectors, k
        self.lexical = Lexical(docs["text"], k1, b)

    def rankings(self, query, query_vector=None):
        """{method: row numbers, best first}. An empty query finds nothing."""
        if not query.strip():
            return {m: [] for m in METHODS}
        vector = dense.encode([query])[0] if query_vector is None else query_vector
        words, meaning = self.lexical.rank(query), dense.rank(self.vectors, vector)
        return dict(zip(METHODS, (words, meaning, fuse(words, meaning, k=self.k))))

    def search(self, query, method="hybrid", n=10):
        """Top hits with the rank each method gave them."""
        found = self.rankings(query)
        place = {m: {doc: i for i, doc in enumerate(r, 1)} for m, r in found.items()}
        return [{"id": self.docs["id"][d], "title": self.docs["title"][d], "excerpt": self.docs["body"][d][:300],
                 **{f"{m} rank": place[m].get(d) for m in METHODS}} for d in found[method][:n]]
