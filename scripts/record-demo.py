"""Record the README media: docs/media/demo.mp4 and demo.gif, docs/screens/, docs/showcase.png.

1. Runs the real CLI (ingest, hybrid query, benchmark, answer with a local Ollama model)
   and saves what it printed to docs/media/demo-session.json.
2. Builds a self-contained HTML page that replays those results, then runs the exported
   browser index live (search.js: BM25 + vectors + RRF).
3. Records the page with Playwright (system Chrome) and converts the WebM with ffmpeg.

Nothing is invented: every number and line comes from a command run by this script or from
demo/export. The benchmark table and the cited passage are formatted from the commands'
JSON output, and pending reasons are shortened into English. The local model is slow on
CPU, so the wait is skipped and the real duration is shown on screen.

Usage (repo root, `uv sync --extra local`, Ollama running):
    uv run python scripts/record-demo.py            # capture and render
    uv run python scripts/record-demo.py --reuse    # render again from the saved session
"""

from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "docs" / "media"
SCREENS = ROOT / "docs" / "screens"
SESSION = MEDIA / "demo-session.json"
EXPORT = ROOT / "demo" / "export"
REPO = "github.com/danielyatacoblas/ragmark"
MACHINE = "CPU-only laptop, no GPU"
MODEL = "deepseek-r1:8b"
HEADER = f"ragmark · {MACHINE} · Ollama {MODEL} · $0"
EMBEDDER = "st:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
QUESTION = "¿Qué valor se usa normalmente para la constante k de RRF?"
BROWSER_QUERY = "cómo combino BM25 con la búsqueda vectorial"
CORPUS = "corpora/ragmark-demo-es/docs"
DB = ".demo-video.db"
BENCH_OUT = ".demo-video-bench"
NOISE = ("warning", "loading weights", "it/s]")


def run(args: list[str]) -> tuple[str, float]:
    """Run the real CLI; return its stdout and the wall-clock seconds."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore"}
    start = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "ragmark.cli", *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return proc.stdout, time.perf_counter() - start


def lines_of(text: str) -> list[str]:
    return [
        line.rstrip()
        for line in text.splitlines()
        if line.strip() and not any(n in line.lower() for n in NOISE)
    ]


def shown(args: list[str]) -> str:
    return "ragmark " + " ".join(f'"{a}"' if " " in a else a for a in args)


def english_reason(reason: str) -> str:
    low = reason.lower()
    if "gasto" in low:
        return "needs a paid API (no spend approved)"
    if "reranker" in low:
        return "reranker model (~2 GB) not downloaded"
    if "modo completo" in low:
        return "only measurable with an LLM generator"
    if "ollama" in low:
        return "takes hours on this CPU"
    return reason


def capture() -> dict[str, Any]:
    ingest = ["ingest", CORPUS, "--db", DB, "--embedder", EMBEDDER]
    ingest_out, _ = run(ingest)

    query = ["query", QUESTION, "--db", DB, "-k", "3"]
    query_out, _ = run(query)

    bench = ["bench", "configs/bench/demo-es.yaml", "--out", BENCH_OUT]
    run(bench)  # before the LLM answer, so latencies are measured on an idle machine
    results = next((ROOT / BENCH_OUT).glob("*.json"))
    rows: list[dict[str, Any]] = []
    for item in json.loads(results.read_text(encoding="utf-8"))["runs"]:
        row: dict[str, Any] = {
            "id": item["config"],
            "label": item["label"],
            "status": item["status"],
        }
        if item["status"] == "done":
            agg = item["retrieval"]["aggregates"]
            row["recall"] = agg["recall@5"]
            row["mrr"] = agg["mrr@10"]
            row["p50"] = agg["latency_ms"]["p50"]
        else:
            row["reason"] = english_reason(item.get("reason", ""))
        rows.append(row)

    answer = [*query, "--llm", f"ollama:{MODEL}", "--json"]
    answer_out, seconds = run(answer)
    payload = json.loads(answer_out[answer_out.index("{") :])
    reply = payload["answer"]
    by_id = {h["chunk_id"]: h for h in payload["hits"]}
    citations = [
        {
            "marker": c["marker"],
            "file": Path(c["source"]).name,
            "supported": c["supported"],
            "heading": " > ".join(by_id[c["chunk_id"]]["headings"]),
            "text": by_id[c["chunk_id"]]["text"],
        }
        for c in reply["citations"]
    ]
    return {
        "recorded_at": time.strftime("%Y-%m-%d"),
        "machine": MACHINE,
        "files": sorted(p.name for p in (ROOT / CORPUS).iterdir()),
        "ingest": {"cmd": shown(ingest), "out": lines_of(ingest_out)},
        "query": {"cmd": shown(query), "out": lines_of(query_out)},
        "bench": {"cmd": shown(bench), "rows": rows},
        "answer": {
            "cmd": shown(answer),
            "text": reply["text"],
            "source": reply["source"],
            "citations": citations,
            "seconds": round(seconds),
        },
    }


# ---------------------------------------------------------------- page

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
html,body{width:100%;height:100%;overflow:hidden;background:#16181f;color:#e2e5ea;
font-family:"Cascadia Code",Consolas,monospace}
.bar{position:fixed;left:0;right:0;top:0;height:46px;background:#22252e;display:flex;
align-items:center;gap:10px;padding:0 18px;color:#aab1bd;font-size:17px;white-space:nowrap}
.dot{width:13px;height:13px;border-radius:50%;flex:none}
.cap{position:fixed;left:0;right:0;bottom:0;height:78px;background:#0a0b0f;color:#fff;
display:flex;align-items:center;padding:0 28px;font:600 24px/1.25 "Segoe UI",system-ui,sans-serif}
main{position:fixed;left:0;right:0;top:46px;bottom:78px;display:flex;flex-direction:column;
justify-content:center;padding:18px 32px}
.term{position:relative;background:#0b0d12;border:1px solid #30363d;border-radius:12px;
padding:22px 26px;font-size:20px;line-height:1.55}
.term.big{font-size:27px}
.cmd{color:#6ebeff;white-space:pre-wrap;margin-bottom:12px}.cmd::before{content:"$ ";color:#78d28c}
.l{white-space:pre-wrap}.hi{color:#ffb266}.ok{color:#78d28c}.dim{color:#8c93a0}
.cols{display:grid;grid-template-columns:repeat(3,1fr);gap:2px 18px;color:#c9d1d9;margin-bottom:22px}
.badge{display:inline-block;margin:0 0 14px;padding:8px 16px;border-radius:8px;background:#42361a;
color:#fad278;font:600 20px "Segoe UI",system-ui,sans-serif}
.quote{margin-top:14px;padding:14px 18px;border-left:4px solid #78d28c;background:#13201a;
white-space:pre-wrap;color:#d7e3dc}
.quote b{display:block;color:#78d28c;margin-bottom:6px;font-weight:600}
mark{background:#5c4a14;color:#ffe9a8;padding:0 3px;border-radius:3px}
table{width:100%;border-collapse:collapse;font-size:17px;line-height:1.35}
th,td{text-align:left;padding:5px 9px;border-bottom:1px solid #262b36;vertical-align:top}
th{color:#8c93a0;font-weight:400}td.n{color:#ffb266;white-space:nowrap}
tr.p td{color:#8c93a0}
input{width:100%;font:24px "Segoe UI",system-ui,sans-serif;padding:12px 16px;background:#0b0d12;
color:#fff;border:2px solid #388bfd;border-radius:10px;margin-bottom:14px}
h1{font:700 62px/1.1 "Segoe UI",system-ui,sans-serif;color:#6ebeff;margin-bottom:28px}
h2{font:700 30px "Segoe UI",system-ui,sans-serif;color:#6ebeff;margin-bottom:22px}
.lead{font:400 30px/1.45 "Segoe UI",system-ui,sans-serif;margin-bottom:22px}
.lead.ok{color:#78d28c}.lead.dim{color:#8c93a0;font-size:24px}
.flow{display:flex;flex-wrap:wrap;gap:16px 10px;align-items:center}
.box{padding:16px 14px;border:2px solid #6ebeff;border-radius:12px;background:#10233a;
font:600 21px "Segoe UI",system-ui,sans-serif;text-align:center;width:262px}
.box small{display:block;color:#aab1bd;font:400 15px "Segoe UI",sans-serif;margin-top:4px}
.arrow{color:#8c93a0;font-size:26px;width:18px;text-align:center}
.url{font:700 46px "Segoe UI",system-ui,sans-serif;color:#fff;margin-top:42px;text-align:center}
"""

PLAYER = """
const sleep = (ms) => (window.FAST ? Promise.resolve() : new Promise((r) => setTimeout(r, ms)));
const main = document.querySelector("main");
const cap = document.querySelector(".cap");
async function play(){
  const list = window.ONLY != null ? [SCENES[window.ONLY]] : SCENES;
  for (const s of list){
    cap.textContent = s.caption;
    if (s.kind === "card"){ main.innerHTML = s.html; await sleep(s.hold); continue; }
    if (s.kind === "browser"){ await browserScene(s); continue; }
    main.innerHTML = `<div class="term ${s.size || ""}"><div class="cmd"></div></div>`;
    const term = main.querySelector(".term");
    const cmd = term.querySelector(".cmd");
    if (window.FAST) cmd.textContent = s.cmd;
    else for (const ch of s.cmd){ cmd.textContent += ch; await sleep(16); }
    await sleep(450);
    // Lay out every block at once (hidden) so the panel never jumps while lines appear.
    const blocks = s.blocks.map((b) => { const d = document.createElement("div"); d.innerHTML = b;
      d.style.visibility = "hidden"; term.appendChild(d); return d; });
    for (const d of blocks){ d.style.visibility = "visible"; await sleep(s.step || 90); }
    await sleep(s.hold);
  }
  window.__done = true;
}
async function browserScene(s){
  main.innerHTML = `<div class="badge">embedder fake:256 — feature hashing, NOT semantic</div>
    <input><table><thead><tr><th>#</th><th>file § section</th><th>bm25</th><th>vector</th><th>rrf</th></tr></thead><tbody></tbody></table>`;
  const input = main.querySelector("input"); const body = main.querySelector("tbody");
  const byId = Object.fromEntries(CHUNKS.map((c) => [c.id, c]));
  const render = () => {
    body.replaceChildren();
    if (!input.value.trim()) return;
    hybridSearch(BM25, VECTORS, input.value, 5).forEach((h, i) => {
      const c = byId[h.id]; const tr = document.createElement("tr");
      const cell = (t, cls) => { const td = document.createElement("td"); td.textContent = t; if (cls) td.className = cls; tr.appendChild(td); };
      cell(String(i + 1)); cell(c.file + (c.headings.length ? " § " + c.headings.at(-1) : ""));
      cell(h.scores.bm25 != null ? `#${h.scores.bm25_rank} ${h.scores.bm25.toFixed(2)}` : "—", "n");
      cell(h.scores.vector != null ? `#${h.scores.vector_rank} ${h.scores.vector.toFixed(3)}` : "—", "n");
      cell(h.rrf.toFixed(4), "n"); body.appendChild(tr);
    });
  };
  if (window.FAST){ input.value = s.query; render(); }
  else for (const ch of s.query){ input.value += ch; render(); await sleep(55); }
  await sleep(s.hold);
}
play();
"""


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def line(text: str, cls: str = "") -> str:
    return f'<div class="l {cls}">{esc(text)}</div>'


def output_class(text: str) -> str:
    if text.lstrip().startswith(("bm25", "vector", "rrf")):
        return "hi"
    return "" if text[:2] in ("1.", "2.", "3.") else "dim"


SHORT_LABELS = {  # config id -> label that fits the frame (configs/bench/demo-es.yaml)
    "C1": "vector, local MiniLM",
    "C1f": "vector, fake hash",
    "C2": "BM25",
    "C3": "hybrid RRF",
    "C3f": "hybrid, fake hash",
    "C4": "+ contextual retrieval",
    "C5": "+ reranker",
    "C6": "full context",
    "C0": "closed book (control)",
    "V1": "Vertex AI RAG Engine",
    "V2": "Vertex embedding control",
}


def latency(ms: float) -> str:
    return "<1 ms" if ms < 1 else f"{ms:.0f} ms"


def bench_table(rows: list[dict[str, Any]]) -> list[str]:
    def num(m: dict[str, Any]) -> str:
        return f"{m['mean']:.3f}"

    body: list[str] = []
    for row in rows:
        if row["status"] == "done":
            body.append(
                f"<tr><td>{row['id']}</td><td>{esc(str(SHORT_LABELS.get(row['id'], row['label'])))}</td>"
                f"<td class='n'>{num(row['recall'])}</td><td class='n'>{num(row['mrr'])}</td>"
                f"<td class='n'>{latency(row['p50'])}</td></tr>"
            )
        else:
            body.append(
                f"<tr class='p'><td>{row['id']}</td><td>{esc(str(SHORT_LABELS.get(row['id'], row['label'])))}</td>"
                f"<td colspan='3'>pending: {esc(row['reason'])}</td></tr>"
            )
    head = "<tr><th>id</th><th>configuration</th><th>recall@5</th><th>MRR@10</th><th>p50</th></tr>"
    return [f"<table>{head}{''.join(body)}</table>"]


def answer_blocks(answer: dict[str, Any]) -> list[str]:
    blocks = [
        f"<div class='badge'>took {answer['seconds']} s on {MACHINE}</div>",
        line(f"answer ({answer['source']}):", "dim"),
        line(answer["text"]),
    ]
    for c in answer["citations"]:
        mark = "supported ✓" if c["supported"] else "weak support"
        blocks.append(line(f"  [{c['marker']}] {c['file']} — citation {mark}", "ok"))
        passage = esc(c["text"].split("\n\n", 1)[-1])
        passage = passage.replace("suele valer 60", "<mark>suele valer 60</mark>")
        blocks.append(
            f"<div class='quote'><b>cited passage [{c['marker']}] · {c['file']}</b>{passage}</div>"
        )
    return blocks


def card(caption: str, inner: str, hold: int) -> dict[str, Any]:
    return {"kind": "card", "caption": caption, "html": inner, "hold": hold}


def term(caption: str, cmd: str, blocks: list[str], hold: int, **extra: Any) -> dict[str, Any]:
    return {
        "kind": "term",
        "caption": caption,
        "cmd": cmd,
        "blocks": blocks,
        "hold": hold,
        **extra,
    }


def architecture() -> str:
    steps = [
        ("Ingest", "md · html · pdf · docx"),
        ("Chunk", "fixed · recursive · heading"),
        ("Embed + BM25", "local models · FTS5"),
        ("Store", "SQLite + sqlite-vec / pgvector"),
        ("Hybrid RRF", "top 20 + top 20, k = 60"),
        ("Rerank", "optional"),
        ("Cited answer", "every [n] verified"),
        ("Benchmark", "CIs · honest pending"),
    ]
    boxes = [f"<div class='box'>{n}<small>{s}</small></div>" for n, s in steps]
    rows: list[str] = []
    for start in (0, 4):
        rows.append("<div class='arrow'>→</div>".join(boxes[start : start + 4]))
    return (
        f"<h2>Architecture</h2><div class='flow'>{rows[0]}</div>"
        f"<div class='flow' style='margin-top:18px'>{rows[1]}</div>"
        f"<div class='url'>{REPO}</div>"
    )


def scenes_for(session: dict[str, Any]) -> list[dict[str, Any]]:
    manifest = json.loads((EXPORT / "manifest.json").read_text(encoding="utf-8"))
    files = "".join(f"<div>{esc(f)}</div>" for f in session["files"])
    ingest = session["ingest"]
    query = session["query"]
    intro = (
        "<h1>ragmark</h1>"
        "<div class='lead'>Small teams pay for managed RAG without knowing if they need it:<br>"
        "no recall, latency or cost numbers they can reproduce.</div>"
        "<div class='lead ok'>Hybrid BM25 + vector search, answers with checked citations,<br>"
        "and a benchmark that never invents a number.</div>"
        "<div class='lead dim'>This demo: Spanish demo corpus, local models only, $0.</div>"
    )
    return [
        card("The problem and the idea.", intro, 7000),
        term(
            "1. Ingest the Spanish demo corpus: chunks, local embeddings and a full-text index.",
            wrapped(ingest["cmd"]),
            [f"<div class='cols'>{files}</div>", *[line(t, "ok") for t in ingest["out"]]],
            4200,
        ),
        term(
            "2. Hybrid search: BM25 rank, vector rank and the fused RRF score of every hit.",
            wrapped(query["cmd"]),
            [line(t, output_class(t)) for t in query["out"]],
            6000,
        ),
        term(
            "3. A local model answers, and the citation is checked against the passage.",
            wrapped(session["answer"]["cmd"]),
            answer_blocks(session["answer"]),
            8000,
            step=350,
        ),
        term(
            "4. Benchmark: measured configurations; what cannot run says why.",
            session["bench"]["cmd"],
            bench_table(session["bench"]["rows"]),
            8000,
        ),
        {
            "kind": "browser",
            "caption": "5. The same ranking in the browser: search.js over "
            f"{manifest['corpus']['chunks']} exported chunks, no server.",
            "query": BROWSER_QUERY,
            "hold": 6000,
        },
        card("Apache-2.0 · runs on a laptop · paid APIs off by default.", architecture(), 8500),
    ]


def wrapped(cmd: str) -> str:
    """Break a long command before its options, so no option is split across lines."""
    return cmd.replace(" --db ", " \\\n    --db ")


def build_page(scenes: list[dict[str, Any]]) -> str:
    def read(name: str) -> str:
        return (EXPORT / name).read_text(encoding="utf-8")

    search = read("search.js").replace("export function", "function")
    data = (
        f"const SCENES = {json.dumps(scenes, ensure_ascii=False)};\n"
        f"const BM25 = {read('index/bm25.json')};\n"
        f"const VECTORS = {read('index/vectors.json')};\n"
        f"const CHUNKS = {read('index/chunks.json')};\n"
    )
    dots = "".join(
        f"<span class='dot' style='background:{c}'></span>"
        for c in ("#f0645a", "#f0be50", "#6ec86e")
    )
    return (
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>ragmark demo</title>"
        f"<style>{CSS}</style><body><div class='bar'>{dots}&nbsp;{HEADER}</div><main></main>"
        f"<div class='cap'></div><script>{data}{search}{PLAYER}</script></body></html>"
    )


# ---------------------------------------------------------------- outputs

SCREEN_SCENES = {  # docs/screens/<name>.png -> scene index
    "ingest": 1,
    "hybrid-search": 2,
    "answer-citations": 3,
    "benchmark": 4,
    "browser-search": 5,
    "architecture": 6,
}
SHOWCASE = ("hybrid-search", "answer-citations", "benchmark")


def shoot(browser: Any, url: str, scene: int, path: Path, width: int, scale: float) -> None:
    page = browser.new_page(viewport={"width": width, "height": 720}, device_scale_factor=scale)
    page.add_init_script(f"window.FAST = true; window.ONLY = {scene};")
    page.goto(url)
    page.wait_for_function("window.__done === true", timeout=30_000)
    overflow = page.evaluate(
        "(() => { const m = document.querySelector('main'); "
        "return m.scrollHeight - m.clientHeight; })()"
    )
    if overflow > 1:
        raise SystemExit(f"{path.name}: content overflows the frame by {overflow} px")
    page.screenshot(path=str(path))
    page.close()


def screenshots(page_file: Path, tmp: Path) -> None:
    from playwright.sync_api import sync_playwright

    SCREENS.mkdir(parents=True, exist_ok=True)
    url = page_file.as_uri()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for name, index in SCREEN_SCENES.items():
            shoot(browser, url, index, SCREENS / f"{name}.png", 1280, 2)
        # Showcase: three panels of the same size, side by side, at 1.5x.
        panels: list[str] = []
        for name in SHOWCASE:
            panel = tmp / f"{name}.png"
            shoot(browser, url, SCREEN_SCENES[name], panel, 1024, 1.5)
            panels.append(panel.as_uri())
        width, height = 3 * 1536 + 4 * 32, 1080 + 2 * 32
        sheet = tmp / "showcase.html"
        sheet.write_text(
            "<!doctype html><body style='margin:0;background:#0c0d11;display:flex;gap:32px;"
            "padding:32px'>"
            + "".join(f"<img src='{u}' width='1536' height='1080'>" for u in panels),
            encoding="utf-8",
        )
        page = browser.new_page(viewport={"width": width, "height": height})
        page.goto(sheet.as_uri())
        page.wait_for_load_state("load")
        showcase = ROOT / "docs" / "showcase.png"
        page.screenshot(path=str(showcase))
        browser.close()
    print(f"showcase {width}x{height}, {showcase.stat().st_size / 1e6:.1f} MB")


def record(page_file: Path, tmp: Path) -> Path:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        context = browser.new_context(
            viewport={"width": 1280, "height": 720},
            record_video_dir=str(tmp),
            record_video_size={"width": 1280, "height": 720},
        )
        page = context.new_page()
        page.goto(page_file.as_uri())
        page.wait_for_function("window.__done === true", timeout=300_000)
        page.wait_for_timeout(500)
        video = page.video
        assert video is not None
        context.close()  # finishes writing the WebM
        webm = Path(video.path())
        browser.close()
    return webm


def convert(webm: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        raise SystemExit("ffmpeg and ffprobe are required")
    mp4, gif = MEDIA / "demo.mp4", MEDIA / "demo.gif"
    quiet = [ffmpeg, "-y", "-loglevel", "error", "-i"]
    encode = ["-c:v", "libx264", "-crf", "26", "-preset", "slow", "-pix_fmt", "yuv420p"]
    subprocess.run(
        [*quiet, str(webm), *encode, "-movflags", "+faststart", "-an", str(mp4)], check=True
    )
    probe = [ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]
    duration = float(
        subprocess.run([*probe, str(mp4)], capture_output=True, text=True, check=True).stdout
    )
    speed = max(1.0, duration / 29)  # the GIF stays under 30 s
    vf = (
        f"setpts=PTS/{speed:.3f},fps=8,scale=960:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none"
    )
    subprocess.run([*quiet, str(webm), "-vf", vf, str(gif)], check=True)
    print(f"mp4 {duration:.0f} s, {mp4.stat().st_size / 1e6:.2f} MB")
    print(f"gif x{speed:.1f}, {gif.stat().st_size / 1e6:.2f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Record the ragmark demo media.")
    parser.add_argument(
        "--reuse", action="store_true", help="render docs/media/demo-session.json; run nothing"
    )
    args = parser.parse_args()
    MEDIA.mkdir(parents=True, exist_ok=True)
    if args.reuse:
        session = json.loads(SESSION.read_text(encoding="utf-8"))
    else:
        try:
            session = capture()
        finally:
            (ROOT / DB).unlink(missing_ok=True)
            shutil.rmtree(ROOT / BENCH_OUT, ignore_errors=True)
        text = json.dumps(session, ensure_ascii=False, indent=2) + "\n"
        SESSION.write_text(text, encoding="utf-8", newline="\n")
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        page_file = tmp / "demo.html"
        page_file.write_text(build_page(scenes_for(session)), encoding="utf-8")
        screenshots(page_file, tmp)
        convert(record(page_file, tmp))


if __name__ == "__main__":
    main()
