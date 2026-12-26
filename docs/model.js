// The same three rankings as src/search/
const Search = (() => {
  const tokenize = (text) => text.toLowerCase().match(/[\p{L}\p{N}]+/gu) || [];
  const best = (scores, keep) => Array.from(scores, (_, i) => i).filter((i) => keep(scores[i])).sort((a, b) => scores[b] - scores[a] || a - b).slice(0, 50);
  function keyword(d, query) {
    const scores = new Float64Array(d.ids.length);
    for (const w of tokenize(query)) {
      if (!Object.hasOwn(d.words, w)) continue;
      const [idf, p] = d.words[w];
      for (let i = 0; i < p.length; i += 2) scores[p[i]] += idf * (p[i + 1] * (d.k1 + 1) / (p[i + 1] + d.k1 * (1 - d.b + d.b * d.lengths[p[i]] / d.average)));
    }
    return best(scores, (s) => s > 0);
  }
  function semantic(d, vectors, q) {
    const scores = new Float64Array(d.ids.length);
    for (let i = 0, at = 0; i < scores.length; i++) for (const v of q) scores[i] += vectors[at++] * v;
    return best(scores, () => true);
  }
  function fuse(k, ...lists) {
    const scores = new Map();
    for (const list of lists) list.forEach((doc, i) => scores.set(doc, (scores.get(doc) || 0) + 1 / (k + i + 1)));
    return [...scores.keys()].sort((a, b) => scores.get(b) - scores.get(a) || a - b);
  }
  return { tokenize, keyword, semantic, fuse };
})();
if (typeof module !== "undefined") module.exports = Search;
