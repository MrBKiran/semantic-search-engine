"""The web page in docs/ must give the same answers as the Python code. Needs Node; skipped without it."""
import json
import shutil
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest

from search import corpus, dense, sample
from search.engine import Engine
from search.export import compact, site_data

ROOT = Path(__file__).parents[1]
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node is not installed")


def js(expression, data):
    code = ("const M=require('./docs/model.js');const d=JSON.parse(require('fs').readFileSync(0,'utf8'));"
            f"console.log(JSON.stringify({expression}))")
    out = subprocess.run(["node", "-e", code], input=json.dumps(data), capture_output=True, text=True,
                         encoding="utf-8", check=True, cwd=ROOT)
    return json.loads(out.stdout)


def distinct_vectors(texts):
    """One repeatable random vector per text, so no two scores tie."""
    v = np.array([np.random.default_rng(zlib.crc32(t.encode())).normal(size=384) for t in texts])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_browser_rankings_match_python(monkeypatch):
    monkeypatch.setattr(dense, "encode", distinct_vectors)
    docs = corpus.prepare(sample.docs())
    vectors = compact(dense.encode(docs["text"].tolist()))
    engine = Engine(docs, vectors.astype(float), k=10)
    queries = [*sample.QUERIES.values(), "bread bread BREAD", "constructor zzz", "re-potting: a cactus?"]
    page = site_data(engine, queries, {"test": {"methods": {}}})
    got = js("d.m.examples.map(e => { const w = M.keyword(d.m, e.text), s = M.semantic(d.m, d.v, e.vector);"
             " return [w, s, M.fuse(d.m.k, w, s)] })", {"m": page, "v": vectors.ravel().tolist()})
    for q, lists, example in zip(queries, got, page["examples"]):
        assert lists == list(engine.rankings(q, example["vector"]).values()), q


def test_browser_splits_words_like_python():
    from search.lexical import tokenize
    texts = ["IL-6 rose 1.2x", "\u03b2-cells and na\u00efve_T", "", "--"]
    assert js("d.map(M.tokenize)", texts) == [tokenize(t) for t in texts]
