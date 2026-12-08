"""Build index.html next to every docs/papers/<model>/README.md, and papers.html from papers.md
(run through scripts/make_papers.sh).

The Markdown file is the only source. Headless Chrome/Edge renders it with marked and mermaid
(pinned versions from the jsDelivr CDN), and the result is saved without scripts, with the
diagrams as inline SVG, so the page opens offline. A Mermaid syntax error fails the build.
"""

import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARKED = "https://cdn.jsdelivr.net/npm/marked@15.0.12/marked.min.js"
MERMAID = "https://cdn.jsdelivr.net/npm/mermaid@11.17.2/dist/mermaid.min.js"
BROWSERS = ["C:/Program Files/Google/Chrome/Application/chrome.exe",
            "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
            "google-chrome", "chromium", "chromium-browser", "microsoft-edge"]  # fmt: skip

CSS = """
*{box-sizing:border-box}
body{margin:0;font:16px/1.6 "Segoe UI",system-ui,-apple-system,Roboto,sans-serif;color:#1f2933;background:#f7f8fa}
main{max-width:1000px;margin:0 auto;padding:28px 24px 64px}
nav{font-size:14px;margin-bottom:18px}
h1{font-size:28px;line-height:1.25;margin:0 0 10px}
h2{font-size:21px;margin:40px 0 10px;padding-bottom:6px;border-bottom:2px solid #d5dbe3}
p,li{max-width:80ch}
a{color:#1b62b5}
code{font:13.5px Consolas,"Cascadia Mono",monospace;background:#eef1f5;padding:1px 5px;border-radius:4px}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;margin:10px 0;background:#fff;font-size:14.5px}
th,td{border:1px solid #d5dbe3;padding:7px 10px;text-align:left;vertical-align:top}
th{background:#eef1f5}
thead:has(th:empty):not(:has(th:not(:empty))){display:none}
figure{margin:14px 0;padding:16px;background:#fff;border:1px solid #d5dbe3;border-radius:8px;overflow-x:auto;text-align:center}
figure svg{max-width:100%;height:auto}
@media print{body{background:#fff;font-size:12px}table,figure{break-inside:avoid}}
"""

PAGE = """<!DOCTYPE html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title><style>{css}</style></head>
<body><main><nav>{nav}</nav><article></article></main>
<script type="text/plain" id="md">{md}</script>
<script src="{marked}"></script><script src="{mermaid}"></script>
<script>
(async () => {{
  const article = document.querySelector("article");
  const box = document.createElement("textarea");
  box.innerHTML = document.getElementById("md").textContent;
  article.innerHTML = marked.parse(box.value);
  for (const t of article.querySelectorAll("table")) {{
    const d = document.createElement("div"); d.className = "scroll"; t.replaceWith(d); d.append(t);
  }}
  for (const h of article.querySelectorAll("h2, h3"))  // same anchors as GitHub
    h.id = h.textContent.toLowerCase().replace(/[^\\p{{L}}\\p{{N}}\\s_-]/gu, "").replace(/ /g, "-");
  for (const a of article.querySelectorAll('a[href$=".md"]'))
    a.setAttribute("href", a.getAttribute("href").replace(/README\\.md$/, "index.html").replace(/papers\\.md$/, "papers.html"));
  mermaid.initialize({{ startOnLoad: false, theme: "neutral", fontFamily: '"Segoe UI", sans-serif',
                       flowchart: {{ nodeSpacing: 30, rankSpacing: 32 }} }});
  let i = 0;
  try {{
    for (const c of article.querySelectorAll("code.language-mermaid")) {{
      const f = document.createElement("figure");
      f.innerHTML = (await mermaid.render("diagram" + ++i, c.textContent)).svg;
      c.parentElement.replaceWith(f);
    }}
    document.body.dataset.done = i;
  }} catch (e) {{ document.body.dataset.error = String(e.message || e); }}
}})();
</script></body></html>"""


def find_browser() -> str:
    for b in [os.environ.get("CHROME", ""), *BROWSERS]:
        if b and (Path(b).is_file() or shutil.which(b)):
            return b
    sys.exit("Chrome or Edge not found: set CHROME=/path/to/browser")


def build(md_path: Path, browser: str, tmp: Path) -> None:
    md = md_path.read_text(encoding="utf-8")
    title = re.search(r"^# (.+)$", md, re.M)[1]
    page = tmp / "page.html"
    is_list = md_path.name == "papers.md"
    nav = ('<a href="../BAO_CAO_EDA_MO_HINH.html">← Báo cáo EDA và đề xuất mô hình</a>' if is_list
           else '<a href="../papers.html">← Danh sách bài báo và mô hình</a>')  # fmt: skip
    page.write_text(PAGE.format(title=html.escape(title), nav=nav, css=CSS, md=html.escape(md), marked=MARKED,
                                mermaid=MERMAID), encoding="utf-8")  # fmt: skip
    dom = subprocess.run([browser, "--headless=new", "--disable-gpu", f"--user-data-dir={tmp / 'profile'}",
                          "--window-size=1100,1400", "--virtual-time-budget=30000", "--dump-dom", page.as_uri()],
                         capture_output=True, timeout=120).stdout.decode("utf-8")  # fmt: skip
    want = md.count("```mermaid")
    if f'data-done="{want}"' not in dom:
        err = re.search(r'data-error="([^"]*)"', dom)
        sys.exit(f"{md_path}: rendering failed: {html.unescape(err[1]) if err else 'no output (offline?)'}")
    dom = re.sub(r"<script\b.*?</script>\s*", "", dom, flags=re.S).replace(f' data-done="{want}"', "")
    out = md_path.with_name("papers.html" if is_list else "index.html")
    out.write_text(dom.strip() + "\n", encoding="utf-8", newline="\n")
    print(f"{out.relative_to(HERE)}  ({want} diagrams, {out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    only = sys.argv[1:]
    browser = find_browser()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        for md in [HERE / "papers.md", *sorted(HERE.glob("*/README.md"))]:
            if not only or md.parent.name in only:
                build(md, browser, Path(tmp))
