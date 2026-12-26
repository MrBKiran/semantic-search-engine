"""Meaning-based ranking with MiniLM sentence embeddings."""
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer  # slow import, only needed when encoding
    return SentenceTransformer(MODEL, revision=REVISION, device="cpu")


def encode(texts):
    """Unit-length vectors, so a dot product is the cosine similarity."""
    return _model().encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def truncated(texts):
    """How many texts are longer than the model reads."""
    m = _model()
    lengths = [len(ids) for ids in m.tokenizer(list(texts), truncation=False, verbose=False)["input_ids"]]
    return sum(n > m.max_seq_length for n in lengths)


def cached_vectors(texts, folder):
    """Encode once per model revision and exact text content."""
    digest = hashlib.sha256("\0".join([MODEL, REVISION, *texts]).encode()).hexdigest()[:16]
    path = Path(folder) / f"vectors-{digest}.npy"
    if path.exists():
        return np.load(path)
    vectors = encode(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def rank(vectors, query_vector, n=50):
    return [int(i) for i in np.argsort(-(vectors @ query_vector), kind="stable")[:n]]
