# Semantic Search Engine

**Live page:** https://mrbkiran.github.io/semantic-search-engine/

## What it does

Search about 5,000 research abstracts in three ways and compare the results side by side:

- **Keyword** finds abstracts that share words with your query.
- **Semantic** finds abstracts with a similar meaning, even when the words differ.
- **Hybrid** combines the two lists.

Each result shows its rank under the other two methods, so you can see which abstracts moved up or down.

## Architecture

```mermaid
flowchart TD
    data[("SciFact abstracts,<br/>queries and judgements")] --> corpus["corpus.py<br/>join IDs, reject duplicates"]
    corpus --> lexical["lexical.py<br/>BM25 keyword index"]
    corpus --> dense["dense.py<br/>MiniLM vectors"]
    dense --> cache[("artifacts/<br/>cached vectors")]
    lexical -->|top 50| fusion["fusion.py<br/>reciprocal rank fusion"]
    dense -->|top 50| fusion
    fusion --> engine["engine.py<br/>all three rankings"]
    engine --> app["Streamlit app"]
    engine --> evaluate["evaluate.py<br/>tune, then test"]
    evaluate --> report[("reports/metrics.json")]
    engine --> export["export.py<br/>word counts, titles,<br/>smaller vectors"]
    export --> json[("docs/data.json<br/>docs/vectors.bin")]
    json --> page["Web page<br/>searches in the browser"]
```

| File | What it does |
|---|---|
| `src/search/corpus.py` | Loads documents, queries and relevance judgements, and reports IDs that point at nothing |
| `src/search/lexical.py` | Splits text into words and ranks with BM25 |
| `src/search/dense.py` | Turns text into vectors, caches them, and ranks by cosine similarity |
| `src/search/fusion.py` | Adds `1 / (k + rank)` from each list, with ties going to the smaller ID |
| `src/search/engine.py` | Runs all three searches for one query |
| `src/search/evaluate.py` | Tunes on training queries, then scores once on test queries |
| `src/search/sample.py` | Twelve original notes for the tests and the demo |
| `src/search/export.py` | Writes the keyword index, titles and smaller vectors for the web page |
| `app/streamlit_app.py` | Three result columns and a download |
| `docs/` | The web page: the same three searches in JavaScript |

The cache is tied to the exact model version and text, so changing either one rebuilds it.

## Setup (Windows PowerShell, Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m search.evaluate
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

Tests run offline with a small stand-in for the language model. The first real run downloads [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) (Apache 2.0) and takes several minutes on a CPU.

## Web page

`docs/` is a static page. It searches in the browser, and your search text is not sent anywhere. The example claims work at once. Your first own search downloads a compressed copy of the language model (about 25 MB) from Hugging Face.

To keep the page small, the abstract vectors are rounded to whole numbers. On the test queries hybrid search still scores 0.699 nDCG@10, against 0.696 with the full vectors. The compressed language model was not scored separately, but its vectors for the eight example claims were at least 0.989 similar to the full model's.

```
python -m http.server -d docs
```

Then open http://localhost:8000. To refresh the page's data, run `python -m search.export` with `PYTHONPATH=src` after the steps above. `tests/test_site.py` checks the page against the Python code and needs Node.

## Data

SciFact, as packaged by [BEIR](https://github.com/beir-cellar/beir). Put these four files in `data/raw/`. They are not committed here.

| Save as | Download |
|---|---|
| `corpus.parquet` | [BeIR/scifact corpus](https://huggingface.co/datasets/BeIR/scifact/resolve/main/corpus/corpus-00000-of-00001.parquet) |
| `queries.parquet` | [BeIR/scifact queries](https://huggingface.co/datasets/BeIR/scifact/resolve/main/queries/queries-00000-of-00001.parquet) |
| `train.tsv` | [BeIR/scifact-qrels train](https://huggingface.co/datasets/BeIR/scifact-qrels/resolve/main/train.tsv) |
| `test.tsv` | [BeIR/scifact-qrels test](https://huggingface.co/datasets/BeIR/scifact-qrels/resolve/main/test.tsv) |

The dataset card lists the license as CC BY-SA 4.0. `docs/` holds an index derived from the abstracts (titles, word counts and vectors) under the same license, but not the abstracts themselves.

## Results

5,183 abstracts. Settings were tuned on 809 training queries and scored once on 300 test queries.

| method | nDCG@10 | recall@10 |
|---|---|---|
| keyword | 0.652 | 77.4% |
| semantic | 0.645 | 78.3% |
| **hybrid** | **0.696** | **83.2%** |

- Keyword and semantic search are nearly tied, but they miss different abstracts, so combining them helps.
- Tuning chose a fusion constant of 10 over the usual 60. The gain on training queries was small (0.701 against 0.690).
- Semantic search wins clearly on test queries 514 and 1088, keyword search on 1363 and 1024.
- Running all three methods took at most 116 ms for 95% of queries on a CPU. Building the vectors took 200 seconds, and the keyword index 0.6 seconds.

Full run record: `reports/metrics.json`.

## Limitations

MiniLM reads only the first 256 tokens, so 3,681 of the 5,183 abstracts (71%) are cut short for semantic search. An abstract nobody judged counts as wrong even if it is useful. Results are abstracts to read, not a verdict on a scientific claim.
