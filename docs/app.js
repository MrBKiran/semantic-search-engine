const RUNTIME = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const REVISION = "751bff37182d3f1213fa05d7196b954e230abad9";
let encoder; // loaded only when someone types their own search

function encode(text) {
  encoder ??= import(RUNTIME).then(({ pipeline }) => pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", { dtype: "q8", revision: REVISION }));
  return encoder.then((run) => run(text, { pooling: "mean", normalize: true })).then((out) => Array.from(out.data))
    .catch((e) => { encoder = undefined; throw e; });
}

loadData().then(async (d) => {
  const response = await fetch("vectors.bin");
  if (!response.ok) { $("#result").append(el("p", { class: "error" }, "The index did not load. Reload the page.")); return; }
  const vectors = new Int8Array(await response.arrayBuffer());
  let latest = 0;
  const box = el("input", { type: "search", maxlength: 300, placeholder: "Type a question or a claim" });
  const note = el("p", { class: "small muted", role: "status" });
  $(".controls").append(
    el("form", { onsubmit: (e) => { e.preventDefault(); own(box.value.trim()); } }, el("label", {}, "Your own search", box), el("button", { class: "primary" }, "Search")),
    el("p", { class: "small muted", style: "margin-top:12px" }, "Your first own search downloads a language model of about 25 MB. It runs in your browser, so your search text is not sent anywhere."), note,
    el("h3", {}, "Example claims"),
    el("div", { class: "row" }, d.examples.map((x) => el("button", { type: "button", style: "text-align:left;font-weight:400;font-size:.875rem", onclick: () => { latest++; note.textContent = ""; box.value = x.text; show(x.text, x.vector); } }, x.text))));

  async function own(text) {
    if (!text) return;
    const turn = ++latest;
    show(text, null);
    note.textContent = "Loading the language model for semantic search…";
    try {
      const vector = await encode(text);
      if (turn !== latest) return; // a newer search has started
      show(text, vector);
      note.textContent = "";
    } catch (e) {
      if (turn === latest) note.textContent = "The language model did not load, so only keyword results are shown. Check your connection and search again.";
    }
  }

  function show(text, vector) {
    const words = Search.keyword(d, text), lists = { Keyword: words };
    if (vector) { lists.Semantic = Search.semantic(d, vectors, vector); lists.Hybrid = Search.fuse(d.k, words, lists.Semantic); }
    const place = Object.fromEntries(Object.entries(lists).map(([m, l]) => [m, new Map(l.map((doc, i) => [doc, i + 1]))]));
    const column = (m) => el("div", { style: "flex:1 1 220px;min-width:0" }, el("h3", {}, m),
      !lists[m] ? el("p", { class: "muted" }, "Waiting for the language model.") : !lists[m].length ? el("p", { class: "muted" }, "No abstract shares a word with this search.")
        : el("ol", { style: "padding-left:1.3em;margin:0" }, lists[m].slice(0, 10).map((doc) => el("li", { style: "padding:8px 0;border-bottom:1px solid var(--line);overflow-wrap:anywhere" },
          el("a", { href: "https://api.semanticscholar.org/CorpusID:" + encodeURIComponent(d.ids[doc]), target: "_blank", rel: "noopener" }, d.titles[doc] || "Untitled"),
          el("div", { class: "small muted" }, Object.keys(lists).filter((o) => o !== m).map((o) => `${o.toLowerCase()} ${place[o].get(doc) ? "#" + place[o].get(doc) : "not in top 50"}`).join(", "))))));
    $("#result").replaceChildren(el("h2", {}, text), el("div", { class: "row", style: "align-items:flex-start;gap:24px" }, ["Hybrid", "Keyword", "Semantic"].map(column)));
  }

  $("#evidence").append(el("h2", {}, "How well it works"),
    el("p", {}, "Measured on 300 scientific claims with known relevant abstracts."),
    table(["Method", "Relevant abstracts found in the top 10", "nDCG@10"], ["hybrid", "keyword", "semantic"].map((m) => [m, Math.round(d.test[m]["recall@10"] * 100) + "%", d.test[m]["ndcg@10"].toFixed(3)])),
    el("p", { style: "margin-top:12px" }, "Keyword and semantic search do about equally well but miss different papers, so combining them helps."),
    el("p", {}, "This page uses smaller, rounded vectors, so its order can differ slightly from the measured version. Semantic search reads only the first part of long abstracts."));
  show(d.examples[0].text, d.examples[0].vector);
});
