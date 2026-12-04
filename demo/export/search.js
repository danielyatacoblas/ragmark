// ragmark browser search: BM25 + vector + RRF over the exported JSON index.
// Mirrors ragmark.retrieve.bm25, ragmark.embed.fake and ragmark.retrieve.rrf exactly,
// so it reproduces the scores recorded in queries.json. No dependencies. ES module.
// Query embedding works in the browser only for the "fake" (hashing) embedder;
// for a semantic model, embed the query with the same model or use recorded queries.

const WORD = /[\p{L}\p{N}_]+/gu;

export function fold(text) {
  return text.toLowerCase().normalize("NFKD").replace(/\p{M}/gu, "");
}

export function tokenize(text) {
  return fold(text).match(WORD) ?? [];
}

export function fnv1a32(text) {
  let h = 0x811c9dc5;
  for (const byte of new TextEncoder().encode(text)) {
    h ^= byte;
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h >>> 0;
}

export function embedFake(text, dim) {
  const vec = new Float64Array(dim);
  const words = tokenize(text);
  const feats = words.map((w) => ["w:" + w, 1.0]);
  for (const w of words) {
    const padded = Array.from("#" + w + "#");
    for (let i = 0; i + 3 <= padded.length; i++) {
      feats.push(["c:" + padded.slice(i, i + 3).join(""), 0.3]);
    }
  }
  for (const [feat, weight] of feats) {
    const h = fnv1a32(feat);
    vec[h % dim] += ((h >>> 16) & 1 ? 1 : -1) * weight;
  }
  const norm = Math.sqrt(vec.reduce((s, v) => s + v * v, 0));
  return norm ? Array.from(vec, (v) => v / norm) : Array.from(vec);
}

export function bm25Search(index, query, k) {
  const avgdl = index.avgdl || 1;
  const n = index.ids.length;
  const scores = new Map();
  for (const term of new Set(tokenize(query))) {
    const postings = index.postings[term];
    if (!postings) continue;
    const idf = Math.log(1 + (n - postings.length + 0.5) / (postings.length + 0.5));
    for (const [i, tf] of postings) {
      const norm = tf + index.k1 * (1 - index.b + (index.b * index.doc_len[i]) / avgdl);
      scores.set(i, (scores.get(i) ?? 0) + (idf * tf * (index.k1 + 1)) / norm);
    }
  }
  return [...scores]
    .sort((a, b) => b[1] - a[1] || a[0] - b[0])
    .slice(0, k)
    .map(([i, score]) => ({ id: index.ids[i], score }));
}

export function vectorSearch(vectors, queryVec, k) {
  return vectors.vectors
    .map((v, i) => [v.reduce((s, x, j) => s + x * queryVec[j], 0), i])
    .sort((a, b) => b[0] - a[0] || a[1] - b[1])
    .slice(0, k)
    .map(([score, i]) => ({ id: vectors.ids[i], score }));
}

export function rrf(lists, k = 60, topK = 5) {
  const fused = new Map();
  for (const [method, hits] of Object.entries(lists)) {
    hits.forEach((hit, idx) => {
      const rank = idx + 1;
      const entry = fused.get(hit.id) ?? { id: hit.id, rrf: 0, scores: {} };
      entry.rrf += 1 / (k + rank);
      entry.scores[method] = hit.score;
      entry.scores[method + "_rank"] = rank;
      fused.set(hit.id, entry);
    });
  }
  const bestRank = (e) =>
    Math.min(...Object.entries(e.scores).filter(([key]) => key.endsWith("_rank")).map(([, v]) => v));
  return [...fused.values()]
    .sort((a, b) => b.rrf - a.rrf || bestRank(a) - bestRank(b) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
    .slice(0, topK);
}

// Full pipeline, same parameters as the export: 20 candidates per method, RRF k=60.
export function hybridSearch(bm25Index, vectors, query, topK = 5, candidates = 20) {
  const lexical = bm25Search(bm25Index, query, candidates);
  const qvec = embedFake(query, vectors.dim);
  const semantic = vectorSearch(vectors, qvec, candidates);
  return rrf({ bm25: lexical, vector: semantic }, 60, topK);
}
