// Verify that demo/export/search.js reproduces the Python scores in queries.json.
// Usage: node scripts/check_search_js.mjs [demo/export]
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";

const dir = resolve(process.argv[2] ?? "demo/export");
const { hybridSearch } = await import(pathToFileURL(join(dir, "search.js")).href);
const load = (p) => JSON.parse(readFileSync(join(dir, p), "utf-8"));
const bm25 = load("index/bm25.json");
const vectors = load("index/vectors.json");
const { queries, k } = load("queries.json");
let bad = 0;
for (const q of queries) {
  const got = hybridSearch(bm25, vectors, q.question, k);
  const want = q.chunks;
  const same =
    got.length === want.length &&
    got.every((g, i) => g.id === want[i].chunk_id && Math.abs(g.rrf - want[i].scores.rrf) < 1e-6);
  if (!same) {
    bad++;
    console.log("MISMATCH", q.id, got.map((g) => g.id), want.map((w) => w.chunk_id));
  }
}
console.log(`${queries.length - bad}/${queries.length} queries match`);
process.exit(bad ? 1 : 0);
