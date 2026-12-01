"""Assemble results/slides/project into a standalone deck and a PDF.

    results/slides/index.html   one page; arrow keys or click to move, N toggles speaker notes
    results/slides/slides.pdf   one 1920x1080 page per slide (needs Chrome or Edge)

Slides live in results/slides/project/slides/<id>.html, in the order given by deck.json.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "results" / "slides"
SRC = DECK / "project"

# Images that the online deck stores as uploaded assets, mapped to the files in this repository.
IMAGES = {
    "e2af3bab0c3c48ab40ad6e8f8d519c43": "../distance_demo/nu_val_001222.jpg",
    "eb5b0ddd9068463bfe745f663e5f9317": "../distance_demo/nu_val_000841.jpg",
}
FONTS = ("https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700"
         "&family=IBM+Plex+Sans:wght@400;600&family=IBM+Plex+Mono:wght@400;600&display=swap")
BROWSERS = [Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
            Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")]

VIEWER_CSS = """
html, body { margin: 0; height: 100%; background: #0d0f12; overflow: hidden; }
#stage { position: absolute; left: 50%; top: 50%; width: 1920px; height: 1080px; transform-origin: center; }
#stage > section { position: absolute; inset: 0; width: 1920px; height: 1080px; overflow: hidden; display: none; }
#stage > section.on { display: flex; }
aside { display: none; }
body.notes aside { display: block; position: absolute; left: 0; right: 0; bottom: 0; z-index: 9; padding: 24px 128px;
  background: rgba(13,15,18,0.94); color: #F4F1EA; font: 24px/1.45 'IBM Plex Sans', Arial, sans-serif; }
#count { position: fixed; right: 16px; bottom: 12px; color: #8A8F98; font: 13px 'IBM Plex Mono', monospace; }
"""
PRINT_CSS = """
@page { size: 1920px 1080px; margin: 0; }
html, body { margin: 0; }
section { width: 1920px; height: 1080px; position: relative; overflow: hidden; page-break-after: always; break-after: page; }
aside { display: none; }
.rise { animation: none !important; }
"""
VIEWER_JS = """
const slides = [...document.querySelectorAll('#stage > section')];
let i = Math.max(0, slides.findIndex(s => '#' + s.id === location.hash));
function fit() {
  const k = Math.min(innerWidth / 1920, innerHeight / 1080);
  document.getElementById('stage').style.transform = `translate(-50%, -50%) scale(${k})`;
}
function show(n) {
  i = Math.min(slides.length - 1, Math.max(0, n));
  slides.forEach((s, j) => s.classList.toggle('on', j === i));
  document.getElementById('count').textContent = `${i + 1} / ${slides.length}  ·  N for notes`;
  history.replaceState(null, '', '#' + slides[i].id);
}
addEventListener('keydown', e => {
  if (['ArrowRight', 'PageDown', ' '].includes(e.key)) show(i + 1);
  if (['ArrowLeft', 'PageUp'].includes(e.key)) show(i - 1);
  if (e.key.toLowerCase() === 'n') document.body.classList.toggle('notes');
});
addEventListener('click', e => show(i + (e.clientX > innerWidth / 3 ? 1 : -1)));
addEventListener('resize', fit);
fit(); show(i);
"""


def sections() -> tuple[str, str]:
    deck = json.loads((SRC / "deck.json").read_text(encoding="utf-8"))
    parts = []
    for sid in deck["order"]:
        html = (SRC / "slides" / f"{sid}.html").read_text(encoding="utf-8")
        html = re.sub(r"/_blob/([0-9a-f]{32})", lambda m: IMAGES[m.group(1)], html)
        parts.append(html)
    return deck["title"], "\n".join(parts)


def main():
    title, body = sections()
    css = (SRC / "deck.css").read_text(encoding="utf-8")
    head = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>' \
           f'<meta name="viewport" content="width=device-width, initial-scale=1">' \
           f'<link rel="stylesheet" href="{FONTS}"><style>{css}'
    (DECK / "index.html").write_text(
        f"{head}{VIEWER_CSS}</style></head><body><div id=\"stage\">{body}</div><div id=\"count\"></div>"
        f"<script>{VIEWER_JS}</script></body></html>", encoding="utf-8")
    printable = DECK / "print.html"
    printable.write_text(f"{head}{PRINT_CSS}</style></head><body>{body}</body></html>", encoding="utf-8")

    browser = next((b for b in BROWSERS if b.exists()), None)
    if browser:
        pdf = DECK / "slides.pdf"
        subprocess.run([str(browser), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--virtual-time-budget=15000", f"--print-to-pdf={pdf}", printable.as_uri()],
                       check=True, timeout=180)
        print("wrote", pdf)
    printable.unlink()
    print("wrote", DECK / "index.html")


if __name__ == "__main__":
    main()
