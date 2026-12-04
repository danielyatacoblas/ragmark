"""Record the README demo video: docs/media/demo.mp4 and docs/media/demo.gif.

1. Runs the real CLI (ingest, hybrid query with scores, answer with citations from a
   local Ollama model, benchmark) and captures its output.
2. Builds a self-contained HTML page that replays that output as a terminal session,
   then runs the exported browser index live (search.js: BM25 + vectors + RRF).
3. Records the page with Playwright (system Chrome, no browser download) and converts
   the WebM with ffmpeg.

Nothing is invented: every line on screen comes from a command run by this script or
from demo/export. The only speed-up is the replay itself (the local LLM answer takes
about a minute on CPU), and the video says so.

Usage (from the repo root, environment synced, Ollama optional):
    uv run python scripts/record-demo.py [--no-llm]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEDIA = ROOT / "docs" / "media"
EXPORT = ROOT / "demo" / "export"
EMBEDDER = "st:sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
QUESTION = "¿Qué valor se usa normalmente para la constante k de RRF?"
BROWSER_QUERY = "cómo combino BM25 con la búsqueda vectorial"
LLM = "ollama:deepseek-r1:8b"
DB = ".demo-video.db"
BENCH_OUT = ".demo-video-bench"
NOISE = ("warn", "loading weights", "futurewarning", "userwarning", "it/s]")


def run(args: list[str]) -> tuple[list[str], float]:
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
    seconds = time.perf_counter() - start
    lines = [
        line.rstrip()
        for line in (proc.stdout + proc.stderr).splitlines()
        if line.strip() and not any(n in line.lower() for n in NOISE)
    ]
    return lines, seconds


def shown(args: list[str]) -> str:
    return "ragmark " + " ".join(f'"{a}"' if " " in a else a for a in args)


def capture(use_llm: bool) -> list[dict[str, object]]:
    scenes: list[dict[str, object]] = []
    ingest = ["ingest", "corpora/ragmark-demo-es/docs", "--db", DB, "--embedder", EMBEDDER]
    lines, _ = run(ingest)
    scenes.append(
        {
            "kind": "term",
            "title": "1 · Ingesta: Markdown → chunks → embeddings locales + FTS5",
            "cmd": shown(ingest),
            "out": lines,
        }
    )

    query = ["query", QUESTION, "--db", DB, "-k", "3"]
    lines, _ = run(query)
    scenes.append(
        {
            "kind": "term",
            "title": "2 · Búsqueda híbrida: BM25 + vector + RRF, con puntajes",
            "cmd": shown(query),
            "out": lines,
        }
    )

    if use_llm:
        answer = [*query, "--llm", LLM]
        lines, seconds = run(answer)
        note = f"Generado en local por {LLM} en {seconds:.0f} s (CPU); el video lo acelera."
    else:
        answer = [*query, "--answer"]
        lines, seconds = run(answer)
        note = "Baseline extractivo, sin LLM (source: synthetic)."
    tail = lines[lines.index(next(x for x in lines if x.startswith("answer ("))) :]
    scenes.append(
        {
            "kind": "term",
            "title": "3 · Respuesta con citas verificadas",
            "cmd": shown(answer),
            "out": ["…", *tail],
            "note": note,
        }
    )

    bench = ["bench", "configs/bench/demo-es.yaml", "--out", BENCH_OUT]
    lines, _ = run(bench)
    scenes.append(
        {
            "kind": "term",
            "title": "4 · Benchmark: métricas con IC 95 %; lo que no corre queda pending",
            "cmd": shown(bench),
            "out": [ln.replace("pendiente: ", "") for ln in lines],
        }
    )
    return scenes


CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{width:1280px;height:720px;overflow:hidden;background:#0d1117;color:#e6edf3;
font:18px/1.45 "Cascadia Code",Consolas,monospace}
.scene{position:absolute;inset:0;padding:44px 56px;display:none;flex-direction:column}
.scene.on{display:flex}
h1{font:700 56px/1.1 "Segoe UI",system-ui,sans-serif;color:#fff}
h2{font:600 24px/1.3 "Segoe UI",system-ui,sans-serif;color:#7ee787;margin-bottom:18px}
.lead{font:400 26px/1.5 "Segoe UI",system-ui,sans-serif;color:#c9d1d9;margin-top:24px;max-width:1100px}
.tag{display:inline-block;margin-top:28px;padding:6px 14px;border:1px solid #30363d;border-radius:6px;
font:15px "Segoe UI",sans-serif;color:#8b949e}
.term{flex:1;background:#010409;border:1px solid #30363d;border-radius:10px;padding:20px 24px;overflow:hidden}
.cmd{color:#79c0ff;white-space:pre-wrap}.cmd::before{content:"$ ";color:#7ee787}
.out{white-space:pre-wrap;color:#c9d1d9;font-size:16px}
.out .hi{color:#ffa657}.out .ok{color:#7ee787}.out .pend{color:#8b949e}
.note{margin-top:12px;font:15px "Segoe UI",sans-serif;color:#8b949e}
input{width:100%;font:22px "Segoe UI",sans-serif;padding:12px 16px;background:#010409;color:#fff;
border:1px solid #388bfd;border-radius:8px;margin-bottom:18px}
table{width:100%;border-collapse:collapse;font-size:17px}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid #21262d}th{color:#8b949e;font-weight:400}
td.num{color:#ffa657}
.flow{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin-top:20px}
.box{padding:16px 18px;border:1px solid #388bfd;border-radius:10px;background:#0b1d33;
font:18px "Segoe UI",sans-serif;min-width:150px;text-align:center}
.box small{display:block;color:#8b949e;font-size:13px;margin-top:4px}
.arrow{color:#8b949e;font-size:24px}
"""

PLAYER = """
const scenes = SCENES;
const root = document.getElementById("root");
const sleep = (ms) => (window.FAST ? Promise.resolve() : new Promise((r) => setTimeout(r, ms)));
function cls(line){
  if (/pending/.test(line)) return "pend";
  if (/^\\s*(bm25|vector|rrf)|·/.test(line)) return "hi";
  if (/\\(ok\\)|done/.test(line)) return "ok";
  return "";
}
async function typeInto(el, text, ms){ for (const ch of text){ el.textContent += ch; await sleep(ms); } }
async function play(){
  const list = window.ONLY != null ? [scenes[window.ONLY]] : scenes;
  for (const s of list){
    const el = document.createElement("section"); el.className = "scene on"; root.replaceChildren(el);
    if (s.kind === "card"){ el.innerHTML = s.html; await sleep(s.hold); continue; }
    if (s.kind === "term"){
      el.innerHTML = `<h2></h2><div class="term"><div class="cmd"></div><div class="out"></div></div><div class="note"></div>`;
      el.querySelector("h2").textContent = s.title;
      await typeInto(el.querySelector(".cmd"), s.cmd, 22);
      await sleep(400);
      const out = el.querySelector(".out");
      for (const line of s.out){ const d = document.createElement("div"); d.className = cls(line); d.textContent = line; out.appendChild(d); await sleep(70); }
      if (s.note) el.querySelector(".note").textContent = s.note;
      await sleep(s.hold || 3800); continue;
    }
    if (s.kind === "browser"){ await browserScene(el, s); continue; }
  }
  window.__done = true;
}
async function browserScene(el, s){
  el.innerHTML = `<h2></h2><input><table><thead><tr><th>#</th><th>archivo § sección</th><th>bm25</th><th>vector</th><th>rrf</th></tr></thead><tbody></tbody></table><div class="note"></div>`;
  el.querySelector("h2").textContent = s.title;
  const input = el.querySelector("input"); const body = el.querySelector("tbody");
  const byId = Object.fromEntries(CHUNKS.map((c) => [c.id, c]));
  const render = () => {
    body.replaceChildren();
    if (!input.value.trim()) return;
    for (const [i, h] of hybridSearch(BM25, VECTORS, input.value, 5).entries()){
      const c = byId[h.id]; const tr = document.createElement("tr");
      const cell = (t, num) => { const td = document.createElement("td"); td.textContent = t; if (num) td.className = "num"; tr.appendChild(td); };
      cell(String(i + 1)); cell(c.file + (c.headings.length ? " § " + c.headings.at(-1) : ""));
      cell(h.scores.bm25 != null ? `#${h.scores.bm25_rank} ${h.scores.bm25.toFixed(2)}` : "—", true);
      cell(h.scores.vector != null ? `#${h.scores.vector_rank} ${h.scores.vector.toFixed(3)}` : "—", true);
      cell(h.rrf.toFixed(4), true); body.appendChild(tr);
    }
  };
  for (const ch of s.query){ input.value += ch; render(); await sleep(70); }
  el.querySelector(".note").textContent = s.note;
  await sleep(s.hold);
}
play();
"""


def card(inner: str, hold: int) -> dict[str, object]:
    return {"kind": "card", "html": inner, "hold": hold}


def build_page(term_scenes: list[dict[str, object]]) -> str:
    bm25 = (EXPORT / "index" / "bm25.json").read_text(encoding="utf-8")
    vectors = (EXPORT / "index" / "vectors.json").read_text(encoding="utf-8")
    chunks = (EXPORT / "index" / "chunks.json").read_text(encoding="utf-8")
    search = (
        (EXPORT / "search.js").read_text(encoding="utf-8").replace("export function", "function")
    )
    manifest = json.loads((EXPORT / "manifest.json").read_text(encoding="utf-8"))
    intro = card(
        "<h1>ragmark</h1>"
        "<p class='lead'>RAG pequeño y medible: búsqueda híbrida BM25 + vectores + RRF, respuestas "
        "con citas verificadas y un benchmark reproducible.</p>"
        "<p class='lead'>¿Necesita una base chica un servicio RAG gestionado? Aquí se mide: "
        "recall, MRR, latencia y costo por consulta.</p>"
        "<span class='tag'>Todo en local · $0 · datos de demo (corpus propio, CC BY 4.0)</span>",
        6500,
    )
    flow = "".join(
        f"<div class='box'>{name}<small>{sub}</small></div><span class='arrow'>→</span>"
        for name, sub in [
            ("Ingesta", "md · html · pdf · docx"),
            ("Chunking", "fixed · recursive · heading"),
            ("Embeddings + BM25", "local · FTS5"),
            ("Store", "SQLite+sqlite-vec · pgvector"),
            ("Híbrido RRF", "top-20 + top-20, k=60"),
            ("Reranker", "opcional"),
            ("Respuesta", "citas [n] verificadas"),
        ]
    ).removesuffix("<span class='arrow'>→</span>")
    arch = card(
        "<h2>Arquitectura</h2><div class='flow'>" + flow + "</div>"
        "<p class='lead'>Mismo contrato RetrievalResult para el harness de evaluación, el benchmark "
        "y el adaptador de Vertex AI RAG Engine. Proveedores pagos solo con RAGMARK_ALLOW_SPEND=1.</p>",
        8500,
    )
    browser = {
        "kind": "browser",
        "title": "5 · La misma búsqueda híbrida, en vivo en el navegador (search.js, sin servidor)",
        "query": BROWSER_QUERY,
        "note": f"Índice exportado: {manifest['corpus']['chunks']} chunks, embedder "
        f"{manifest['embedder']['spec']} (hashing, no semántico; reproduce Python 30/30).",
        "hold": 6500,
    }
    outro = card(
        "<h1>ragmark</h1><p class='lead'>ragmark demo export → demo/export/ "
        "(corpus, índices, 30 trazas con source honesto, bench.json)</p>"
        "<p class='lead'>Apache-2.0 · danielyatacoblas</p>",
        4500,
    )
    scenes = [intro, *term_scenes, browser, arch, outro]
    for s in scenes:
        if s["kind"] == "term":
            s["hold"] = 7500 if "Benchmark" in str(s["title"]) else 5200
    data = (
        f"const SCENES = {json.dumps(scenes, ensure_ascii=False)};\n"
        f"const BM25 = {bm25};\nconst VECTORS = {vectors};\nconst CHUNKS = {chunks};\n"
    )
    script = data + search + PLAYER
    return (
        "<!doctype html><html lang='es'><meta charset='utf-8'><title>ragmark demo</title>"
        f"<style>{CSS}</style><body><div id='root'></div><script>{script}</script></body></html>"
    )


def record(page_html: str, out_webm: Path) -> None:
    from playwright.sync_api import sync_playwright

    with tempfile.TemporaryDirectory() as tmp:
        page_file = Path(tmp) / "demo.html"
        page_file.write_text(page_html, encoding="utf-8")
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome")
            context = browser.new_context(
                viewport={"width": 1280, "height": 720},
                record_video_dir=tmp,
                record_video_size={"width": 1280, "height": 720},
            )
            page = context.new_page()
            page.goto(page_file.as_uri())
            page.wait_for_function("window.__done === true", timeout=300_000)
            page.wait_for_timeout(500)
            video = page.video
            context.close()
            browser.close()
            assert video is not None
            shutil.copy2(video.path(), out_webm)


SCREENS = {  # scene index in build_page -> docs/screens/<name>.png
    1: "ingest",
    2: "hybrid-search",
    3: "answer-citations",
    4: "benchmark",
    5: "browser-search",
    6: "architecture",
}


def screenshots(page_html: str) -> None:
    """Static renders of each scene (same page, animations off) plus docs/showcase.png."""
    from playwright.sync_api import sync_playwright

    screens = ROOT / "docs" / "screens"
    screens.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        page_file = Path(tmp) / "demo.html"
        page_file.write_text(page_html, encoding="utf-8")
        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome")
            for index, name in SCREENS.items():
                page = browser.new_page(viewport={"width": 1280, "height": 720})
                page.add_init_script(f"window.FAST = true; window.ONLY = {index};")
                page.goto(page_file.as_uri())
                page.wait_for_function("window.__done === true", timeout=30_000)
                page.screenshot(path=str(screens / f"{name}.png"))
                page.close()
            imgs = {n: (screens / f"{n}.png").as_uri() for n in SCREENS.values()}
            showcase = f"""<!doctype html><meta charset='utf-8'><style>
              body{{margin:0;width:1920px;height:900px;background:#0d1117;display:grid;
              grid-template-columns:1.25fr 1fr;gap:24px;padding:32px;box-sizing:border-box}}
              img{{width:100%;border:1px solid #30363d;border-radius:12px;display:block}}
              .col{{display:flex;flex-direction:column;gap:24px;justify-content:center}}
              </style><div class='col'><img src='{imgs["browser-search"]}'></div>
              <div class='col'><img src='{imgs["hybrid-search"]}'><img src='{imgs["benchmark"]}'></div>"""
            show_file = Path(tmp) / "showcase.html"
            show_file.write_text(showcase, encoding="utf-8")
            page = browser.new_page(viewport={"width": 1920, "height": 900})
            page.goto(show_file.as_uri())
            page.wait_for_load_state("load")
            page.screenshot(path=str(ROOT / "docs" / "showcase.png"))
            browser.close()
    print(f"screens: {', '.join(SCREENS.values())} + docs/showcase.png")


def convert(webm: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise SystemExit("ffmpeg not found")
    mp4, gif = MEDIA / "demo.mp4", MEDIA / "demo.gif"
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(webm),
            "-c:v",
            "libx264",
            "-crf",
            "28",
            "-preset",
            "slow",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(mp4),
        ],
        check=True,
    )
    # GIF: same video sped up to stay under ~30 s and 8 MB.
    duration = float(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "csv=p=0",
                str(mp4),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    speed = max(1.0, duration / 28)
    vf = (
        f"setpts=PTS/{speed:.3f},fps=8,scale=960:-1:flags=lanczos,split[a][b];"
        "[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none"
    )
    subprocess.run(
        [ffmpeg, "-y", "-loglevel", "error", "-i", str(webm), "-vf", vf, str(gif)], check=True
    )
    print(f"{mp4.name}: {duration:.0f} s, {mp4.stat().st_size / 1e6:.1f} MB")
    print(f"{gif.name}: x{speed:.1f} speed, {gif.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-llm", action="store_true", help="extractive answer instead of Ollama")
    parser.add_argument(
        "--reuse", action="store_true", help="replay docs/media/demo-script.json; run nothing"
    )
    parser.add_argument("--screens-only", action="store_true", help="screenshots, no video")
    args = parser.parse_args()
    MEDIA.mkdir(parents=True, exist_ok=True)
    script_file = MEDIA / "demo-script.json"
    if args.reuse:
        scenes = json.loads(script_file.read_text(encoding="utf-8"))
    else:
        try:
            scenes = capture(use_llm=not args.no_llm)
        finally:
            Path(ROOT / DB).unlink(missing_ok=True)
            shutil.rmtree(ROOT / BENCH_OUT, ignore_errors=True)
        script_file.write_text(
            json.dumps(scenes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    page = build_page(scenes)
    screenshots(page)
    if args.screens_only:
        return
    with tempfile.TemporaryDirectory() as tmp:
        webm = Path(tmp) / "demo.webm"
        record(page, webm)
        convert(webm)
    print("done")


if __name__ == "__main__":
    main()
