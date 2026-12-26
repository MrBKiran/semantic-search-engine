import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from search import corpus, dense, sample  # noqa: E402
from search.engine import METHODS, Engine  # noqa: E402

st.set_page_config(page_title="Search three ways", layout="wide")
st.title("Keyword, semantic and hybrid search, side by side")


@st.cache_resource(show_spinner="Building the index (the first run encodes every document)")
def load():
    folder = ROOT / "data" / "raw"
    if (folder / "corpus.parquet").exists():
        docs, queries, qrels, _ = corpus.load(folder)
        examples, settings = [queries[q] for q in list(qrels["test"])[:8]], {}
        report = ROOT / "reports" / "metrics.json"
        if report.exists():
            settings = json.loads(report.read_text())["tuning"]["chosen"]
        demo = False
    else:
        docs, examples, settings, demo = corpus.prepare(sample.docs()), list(sample.QUERIES.values()), {}, True
    return Engine(docs, dense.cached_vectors(docs["text"].tolist(), ROOT / "artifacts"), **settings), examples, demo


engine, examples, demo = load()
if demo:
    st.warning("Dataset not found: searching twelve short sample notes. See the README for the download.")
else:
    st.caption(f"{len(engine.docs):,} research abstracts from SciFact (BEIR). Results are abstracts to read, "
               "not a verdict on the claim.")

example = st.selectbox("Example", examples)
query = st.text_input("Or type your own", max_chars=500) or example
found = {m: engine.search(query, m) for m in METHODS}
for column, m in zip(st.columns(3), METHODS):
    column.subheader(m.capitalize())
    if not found[m]:
        column.write("Nothing found.")
    for i, hit in enumerate(found[m], 1):
        others = ", ".join(f"{o} {hit[f'{o} rank'] or 'not in top 50'}" for o in METHODS if o != m)
        with column.expander(f"{i}. {hit['title'] or hit['id']}"):
            st.caption(f"Rank elsewhere: {others}")
            st.text(hit["excerpt"])
st.download_button("Download the hybrid results", pd.DataFrame(found["hybrid"]).to_csv(index=False), "results.csv")
