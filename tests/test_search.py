import numpy as np
import pandas as pd
import pytest

from search import corpus, dense, evaluate, sample
from search.engine import METHODS, Engine
from search.fusion import fuse
from search.lexical import tokenize

real_cached_vectors = dense.cached_vectors


def engine(docs=None):
    d = corpus.prepare(sample.docs() if docs is None else docs)
    return Engine(d, dense.encode(d["text"].tolist()))


def test_fusion_worked_example():
    first, second, other = 5, 2, 9  # ranked 1st and 4th, against 3rd and 2nd
    assert fuse([first, other, second], [7, second, 8, first])[:2] == [first, second]
    assert 1 / 61 + 1 / 64 > 1 / 63 + 1 / 62
    assert fuse([4, 1], [1, 4]) == [1, 4]  # exact tie: smaller ID first


def test_shuffled_rows_give_the_same_ids():
    a, b = engine(), engine(sample.docs().sample(frac=1, random_state=3))
    for q in sample.QUERIES.values():
        for m in METHODS:
            assert [h["id"] for h in a.search(q, m)] == [h["id"] for h in b.search(q, m)]


def test_no_shared_words_and_empty_query():
    e = engine()
    assert e.rankings("zzz qqq")["keyword"] == [] and len(e.rankings("zzz qqq")["semantic"]) == 12
    assert e.rankings("  ") == {m: [] for m in METHODS}


def test_similar_titles_are_told_apart():
    hits = engine().search("yeast overnight dough", "keyword")
    assert hits[0]["id"] == "n01" and hits[0]["keyword rank"] == 1


def test_duplicate_ids_fail_and_unknown_judgements_are_reported():
    d = sample.docs()
    with pytest.raises(ValueError, match="n00"):
        corpus.prepare(pd.concat([d, d.head(1)]))
    table = pd.DataFrame({"query-id": ["q1", "q1", "q9"], "corpus-id": ["n03", "gone", "n01"], "score": [1, 1, 1]})
    assert corpus.judgements(table, d["_id"], sample.QUERIES) == ({"q1": {"n03"}}, ["gone", "q9"])


def test_tokens_keep_numbers_and_split_hyphens():
    assert tokenize("IL-6 rose 1.2x in \u03b2-cells") == ["il", "6", "rose", "1", "2x", "in", "\u03b2", "cells"]


def test_metrics():
    assert evaluate.ndcg([1, 2, 3], {1}) == 1 and evaluate.ndcg([2, 1], {1}) == pytest.approx(1 / np.log2(3))
    assert evaluate.ndcg([], {1}) == 0 and evaluate.recall([1, 5], {1, 2}) == 0.5


def test_cache_is_rebuilt_when_text_or_model_changes(tmp_path, monkeypatch):
    calls = []
    fake = dense.encode
    monkeypatch.setattr(dense, "encode", lambda t: calls.append(1) or fake(t))
    real_cached_vectors(["a"], tmp_path), real_cached_vectors(["a"], tmp_path)
    assert len(calls) == 1
    real_cached_vectors(["b"], tmp_path)
    monkeypatch.setattr(dense, "REVISION", "other")
    real_cached_vectors(["b"], tmp_path)
    assert len(calls) == 3


def test_full_evaluation_runs(tmp_path):
    _, r = evaluate.run(corpus.prepare(sample.docs()), sample.QUERIES, sample.RELEVANT, tmp_path, tmp_path / "m.json")
    assert set(r["test"]["methods"]) == set(METHODS) and (tmp_path / "m.json").exists()
