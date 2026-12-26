"""Export a compact index for the web page in docs/. Titles and word counts only, no abstracts."""
import json
from pathlib import Path

import numpy as np

from . import corpus, dense
from .engine import Engine

EXAMPLES = 8


def compact(vectors):
    """Whole numbers from -127 to 127, a quarter of the size."""
    return np.round(np.asarray(vectors) * 127).astype(np.int8)


def site_data(engine, examples, report):
    """`engine` must already hold the tuned settings. `examples` is a list of query texts."""
    bm25 = engine.lexical.index
    postings = {}
    for doc, counts in enumerate(bm25.doc_freqs):
        for word, n in counts.items():
            postings.setdefault(word, []).extend((doc, n))
    return {"ids": engine.docs["id"].tolist(), "titles": engine.docs["title"].tolist(), "lengths": bm25.doc_len,
            "average": bm25.avgdl, "k1": bm25.k1, "b": bm25.b, "k": engine.k, "model": dense.MODEL,
            "words": {w: [bm25.idf[w], p] for w, p in postings.items()},
            "examples": [{"text": q, "vector": v.astype(float).round(6).tolist()}
                         for q, v in zip(examples, dense.encode(examples))],
            "test": report["test"]["methods"]}


if __name__ == "__main__":
    docs, queries, qrels, _ = corpus.load("data/raw")
    report = json.loads(Path("reports/metrics.json").read_text())
    vectors = dense.cached_vectors(docs["text"].tolist(), "artifacts")
    engine = Engine(docs, vectors, **report["tuning"]["chosen"])
    data = site_data(engine, [queries[q] for q in list(qrels["test"])[:EXAMPLES]], report)
    Path("docs/data.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    Path("docs/vectors.bin").write_bytes(compact(vectors).tobytes())
    print("wrote docs/data.json and docs/vectors.bin")
