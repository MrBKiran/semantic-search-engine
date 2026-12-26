"""Documents, queries and relevance judgements, all joined on string IDs."""
import re
from pathlib import Path

import pandas as pd


def normalize(text):
    return re.sub(r"\s+", " ", text or "").strip()


def prepare(docs):
    """Return a table with id, title, body and the indexed text, in ID order.

    Sorting by ID means the input row order can never change results.
    """
    ids = docs["_id"].astype(str)
    if ids.duplicated().any():
        raise ValueError(f"Duplicate document IDs: {sorted(ids[ids.duplicated()].unique())[:5]}")
    out = pd.DataFrame({"id": ids, "title": docs["title"].map(normalize), "body": docs["text"].map(normalize)})
    out["text"] = (out["title"] + " " + out["body"]).str.strip()
    return out.sort_values("id").reset_index(drop=True)


def judgements(qrels, doc_ids, query_ids):
    """Return ({query: {relevant doc ids}}, IDs that point at nothing)."""
    q = qrels[qrels["score"] > 0]
    pairs = list(zip(q["query-id"].astype(str), q["corpus-id"].astype(str)))
    docs, queries = set(doc_ids), set(query_ids)
    orphans = sorted({d for _, d in pairs if d not in docs} | {k for k, _ in pairs if k not in queries})
    good = {}
    for k, d in pairs:
        if d in docs and k in queries:
            good.setdefault(k, set()).add(d)
    return good, orphans


def load(folder):
    folder = Path(folder)
    docs = prepare(pd.read_parquet(folder / "corpus.parquet"))
    q = pd.read_parquet(folder / "queries.parquet")
    queries = dict(zip(q["_id"].astype(str), q["text"].map(normalize)))
    qrels, orphans = {}, {}
    for split in ("train", "test"):
        table = pd.read_csv(folder / f"{split}.tsv", sep="\t", dtype={"query-id": str, "corpus-id": str})
        qrels[split], orphans[split] = judgements(table, docs["id"], queries)
    return docs, queries, qrels, orphans
