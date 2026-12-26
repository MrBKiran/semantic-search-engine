"""Tune on training queries, then score the three methods once on test queries."""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from . import corpus, dense
from .engine import METHODS, Engine
from .fusion import fuse


def ndcg(ranked, relevant, n=10):
    gain = sum(1 / np.log2(i + 1) for i, d in enumerate(ranked[:n], 1) if d in relevant)
    return gain / sum(1 / np.log2(i + 1) for i in range(1, min(len(relevant), n) + 1))


def recall(ranked, relevant, n=10):
    return len(set(ranked[:n]) & relevant) / len(relevant)


def tune(engine, queries, relevant, vectors):
    """Pick BM25 settings, then the fusion constant, by mean nDCG@10 on training queries."""
    tried = []
    for k1, b in ((0.9, 0.4), (1.2, 0.75), (1.5, 0.75), (2.0, 0.9)):
        engine.lexical.set_parameters(k1, b)
        words = {q: engine.lexical.rank(queries[q]) for q in relevant}
        tried.append((np.mean([ndcg(words[q], r) for q, r in relevant.items()]), k1, b, words))
    best = max(tried, key=lambda t: t[0])
    engine.lexical.set_parameters(best[1], best[2])
    meaning = {q: dense.rank(engine.vectors, vectors[q]) for q in relevant}
    fusion = {k: float(np.mean([ndcg(fuse(best[3][q], meaning[q], k=k), r) for q, r in relevant.items()]))
              for k in (10, 30, 60, 100)}
    engine.k = max(fusion, key=fusion.get)
    return {"bm25": [{"k1": k1, "b": b, "ndcg@10": float(s)} for s, k1, b, _ in tried],
            "fusion": [{"k": k, "ndcg@10": s} for k, s in fusion.items()],
            "chosen": {"k1": best[1], "b": best[2], "k": engine.k}}


def score(engine, queries, relevant):
    """Quality per method, plus the time to answer one query from raw text."""
    engine.rankings("warm up")
    per_query, seconds = {}, []
    for q, rel in relevant.items():
        start = time.perf_counter()
        found = engine.rankings(queries[q])
        seconds.append(time.perf_counter() - start)
        per_query[q] = {m: (ndcg(found[m], rel), recall(found[m], rel)) for m in METHODS}
    summary = {m: {"ndcg@10": float(np.mean([v[m][0] for v in per_query.values()])),
                   "recall@10": float(np.mean([v[m][1] for v in per_query.values()]))} for m in METHODS}
    gap = sorted(per_query, key=lambda q: per_query[q]["keyword"][0] - per_query[q]["semantic"][0])
    examples = {"semantic wins": gap[:2], "keyword wins": gap[::-1][:2]}
    return {"methods": summary, "p95_latency_ms_all_three": float(np.percentile(seconds, 95) * 1000),
            "example_query_ids": examples}


def run(docs, queries, qrels, cache, report=None):
    rows = {doc: i for i, doc in enumerate(docs["id"])}
    relevant = {s: {q: {rows[d] for d in ds} for q, ds in r.items()} for s, r in qrels.items()}
    start = time.perf_counter()
    vectors = dense.cached_vectors(docs["text"].tolist(), cache)
    embed_seconds = time.perf_counter() - start
    start = time.perf_counter()
    engine = Engine(docs, vectors)
    bm25_seconds = time.perf_counter() - start
    names = list(relevant["train"])
    tuning = tune(engine, queries, relevant["train"], dict(zip(names, dense.encode([queries[q] for q in names]))))
    out = {"documents": len(docs), "queries": {s: len(r) for s, r in relevant.items()}, "tuning": tuning,
           "test": score(engine, queries, relevant["test"]),
           "seconds": {"embeddings_or_cache_load": embed_seconds, "bm25_index": bm25_seconds},
           "model": f"{dense.MODEL}@{dense.REVISION}", "device": f"CPU, Python {platform.python_version()}"}
    if report:
        Path(report).parent.mkdir(parents=True, exist_ok=True)
        Path(report).write_text(json.dumps(out, indent=2))
    return engine, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw")
    a = ap.parse_args()
    if not (Path(a.data) / "corpus.parquet").exists():
        raise SystemExit(f"No corpus in {a.data}. Download it first (see README, 'Data').")
    docs, queries, qrels, orphans = corpus.load(a.data)
    _, r = run(docs, queries, qrels, "artifacts", "reports/metrics.json")
    r["orphans"] = {s: len(o) for s, o in orphans.items()}
    r["texts_cut_short_by_model"] = dense.truncated(docs["text"])
    Path("reports/metrics.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=1))
