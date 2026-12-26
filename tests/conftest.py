"""Replace the neural encoder with a small offline one, so tests need no download."""
import zlib

import numpy as np
import pytest

from search import dense


def fake_encode(texts):
    out = np.full((len(texts), 64), 1e-3)
    for i, t in enumerate(texts):
        for w in t.lower().split():
            out[i, zlib.crc32(w[:5].encode()) % 64] += 1
    return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.fixture(autouse=True)
def offline_encoder(monkeypatch, tmp_path):
    monkeypatch.setattr(dense, "encode", fake_encode)
    monkeypatch.setattr(dense, "cached_vectors", lambda texts, folder: fake_encode(texts))
