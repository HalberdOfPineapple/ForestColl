# /// script
# requires-python = ">=3.10"
# dependencies = ["markdown-it-py==4.4.0", "mdit-py-plugins==0.8.0", "latex2mathml==3.81.1"]
# ///
"""Run with uv run presentation/build_milestones.py. No scripts or remote assets at read time."""
from base64 import b64encode
from html import escape
import json
from pathlib import Path
import re

from latex2mathml.converter import convert
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent / "ForestColl-01-Milestones.html"
CSS = """
:root{--ink:#182e38;--accent:#006c5e;--soft:#ecf5f1;--line:#d6e2df;--muted:#496373}
*{box-sizing:border-box}html{scroll-padding-top:72px}
body{margin:0;background:#f3f5f3;color:var(--ink);font:17px/1.6 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1040px;margin:auto;background:white;padding:36px clamp(20px,6vw,84px) 72px;border-top:6px solid var(--accent)}
nav{position:sticky;top:0;background:white;display:flex;gap:24px;overflow-x:auto;padding:12px 0;border-bottom:1px solid var(--line);z-index:3}
nav a{white-space:nowrap;font-size:14px;text-decoration:none;font-weight:650}
a{color:var(--accent);text-underline-offset:3px}a:hover{text-decoration-thickness:2px}
h1,h2{font:normal clamp(34px,4vw,49px)/1.12 Georgia,serif;letter-spacing:-.035em;margin:30px 0 15px;text-wrap:balance}
h2{font-size:clamp(29px,3vw,36px);margin-top:48px;border-top:1px solid var(--line);padding-top:30px}
h3{font-size:21px;line-height:1.3;margin:30px 0 10px}
p,li{max-width:78ch;margin:10px 0 16px}li::marker{font-weight:650;color:var(--accent)}
p:has(>a+a),p:has(>img)+p,h3+p:has(+.scroll.rates){font-size:14px;color:var(--muted)}
h1+p{font-size:18px}
h1+p+p{background:var(--soft);padding:15px 20px;border-left:3px solid var(--accent);max-width:none}
#important-findings ~ h3{scroll-margin-top:28px}
.findings h3{border-top:1px solid var(--line);padding-top:19px;margin-top:20px}
.findings h3:first-of-type{border:none;padding-top:0}
.findings p:has(>a+a){max-width:none}
.findings table{min-width:0}
.findings tbody tr:last-child{color:var(--accent);font-weight:700}
.findings th:last-child{width:26%}
header{color:var(--accent);font-weight:700;font-size:13px;letter-spacing:.08em;text-transform:uppercase}
nav{gap:18px;flex-wrap:wrap}nav a{font-size:13px}
details{margin:16px 0;padding:0 16px;border:1px solid var(--line);border-radius:7px}
summary{font-weight:600;color:var(--accent);font-size:15px;padding:12px 0;cursor:pointer}
details[open] summary{margin-bottom:14px;border-bottom:1px solid var(--line)}
.rates tbody tr:last-child,.plans tbody tr:last-child{background:var(--soft);color:#00584d}
.rates tbody tr:last-child{font-weight:750}
.rates td:not(:first-child){width:18%}
.rates td:first-child,.plans td:first-child{width:40%}
.meter{display:flex;align-items:center;gap:12px;justify-content:flex-end}
.track{background:#e6eeef;flex:1;height:12px}
.track i{display:block;background:#5279ac;height:100%}
.bandwidth tr:nth-child(n+3) i{background:#b84c21}
.meter strong{min-width:54px;font-weight:550}
.bandwidth td:not(:first-child){width:34%}
p:has(>img){max-width:none;margin:30px 0 5px;overflow:auto}img{display:block;width:100%;min-width:620px}
pre,.math.block{background:#f2f6f6;padding:16px;overflow:auto}
.math.block math{font-size:1.22em;margin:auto;min-width:max-content}
code{font-size:.9em}pre code{font-size:14px}
.scroll{overflow-x:auto;margin:18px 0 24px}table{width:100%;border-collapse:collapse;font-size:15px;line-height:1.45}
th,td{text-align:left;vertical-align:top;border-bottom:1px solid var(--line);padding:11px 12px}
th{background:#eaf0ef;font-size:14px}td:first-child{font-weight:600}
.scroll td,.scroll th{vertical-align:middle}
@media(max-width:600px){
.rates table,.bandwidth table,.plans table{min-width:0;font-size:13px}
.rates th,.bandwidth th,.plans th{font-size:12px}
.scroll td,.scroll th{padding:8px 4px}
.rates td:first-child{width:34%}
.meter{display:block}.track{display:block;margin-bottom:3px;height:7px}
}
@media(max-width:700px){main{padding-top:6px}body{font-size:16px}nav{gap:6px 16px;flex-wrap:wrap}nav a{font-size:12px}html{scroll-padding-top:102px}table{min-width:490px}td,th{padding:9px}ol,ul{padding-left:22px}}
@media print{body,table{font-size:10pt}main{padding:0}nav{display:none}h2,h3{break-after:avoid}tr,img,.math.block{break-inside:avoid}pre{white-space:pre-wrap}}
"""


def math_html(formula, options):
    return convert(formula, display="block" if options["display_mode"] else "inline")


def relocate(token):
    """Resolve relative paths from the Markdown source one level below the HTML."""
    attr = "src" if token.type == "image" else "href"
    target = token.attrGet(attr)
    if not target or target.startswith("#"):
        return
    path, sep, fragment = target.partition("#")
    source = HERE / path
    if not source.is_file():
        raise FileNotFoundError(source)
    if token.type == "image":
        assert source.suffix == ".png"
        token.attrSet("src", "data:image/png;base64," + b64encode(source.read_bytes()).decode())
    else:
        assert path.startswith("../")
        token.attrSet("href", path[3:] + sep + fragment)


# Only these four original selections belong in the milestone comparison.
BASELINES = {
    "ForestColl": "A",
    "ForestColl + Joint Planning": "B",
    "ForestColl + Pruning": "C",
    "ForestColl + Joint Planning + Pruning": "E",
}
SECTIONS = [
    ("scope-and-terminology", "Methods"),
    ("important-findings", "Findings"),
    ("1-when-pruning-loses", "1 · Pruning"),
    ("2-what-limits-broadcast", "2 · Broadcast"),
    ("3-what-the-optimizer-guarantees", "3 · Optimizer"),
    ("4-what-the-experiments-show", "4 · Experiments"),
    ("can-multimem-use-two-or-four-gpus-out-of-eight", "Discussion"),
]


def mark_table(match, results):
    """Validate the readable Markdown tables against the saved experiment."""
    table = match[0]
    kind = ""
    values = re.findall(r"<td[^>]*>(.*?)</td>", table)
    if "AllReduce throughput per GPU" in table:
        kind = "rates"
        speed = next(results)
        for i, name in enumerate([*BASELINES, "Multimem-aware optimizer"]):
            expected = [name]
            for case in speed:
                rate = case["ratesGBps"][BASELINES[name]] if name in BASELINES else case["exactGBps"]
                expected.append(f"{rate:.3f}")
            assert values[4*i:4*i+4] == expected, name
    elif "Bandwidth in use" in table:
        kind = "bandwidth"
        def meter(value):
            pct = value[0]
            return (f'<span class="meter"><span class="track" aria-hidden="true">'
                    f'<i style="width:{pct}"></i></span><strong>{pct}</strong></span>')
        table = re.sub(r"[0-9]+(?:[.][0-9]+)?%", meter, table)
    elif "How it decides" in table:
        kind = "plans"
    return f'<div class="scroll {kind}">{table}</div>'


def build():
    md = MarkdownIt("commonmark", {"html": True}).enable("table")
    md.use(dollarmath_plugin, renderer=math_html)
    tokens = md.parse((HERE / "milestones.md").read_text())
    top = "main-result--400-gbs-per-gpu"
    nav = [f'<a href="#{top}">Results</a>']
    sections = iter(SECTIONS)
    slug = None
    for i, token in enumerate(tokens):
        if token.type == "heading_open" and token.tag == "h2":
            slug, label = next(sections)
            token.attrSet("id", slug)
            nav.append(f'<a href="#{slug}">{escape(label)}</a>')
        if token.type == "heading_open" and token.tag == "h3" and tokens[i+1].content.startswith("Main result"):
            token.attrSet("id", top)
        if slug == "important-findings" and token.type == "heading_open" and token.tag == "h3":
            title = tokens[i+1].content.lower()
            token.attrSet("id", re.sub(r"[^a-z0-9 -]", "", title).replace(" ", "-"))
        for child in token.children or []:
            if child.type in ("image", "link_open"):
                relocate(child)
    assert next(sections, None) is None
    body = md.renderer.render(tokens, md.options, {})
    body = re.sub(r'(<h2 id="important-findings">.*?)(?=<h2 )',
                  r'<section class="findings">\1</section>', body, flags=re.S)
    folder = HERE.parent / "results/2026-12-27/comparison"
    cases = [json.loads(line) for line in (folder / "comparison.jsonl").read_text().splitlines()]
    cases.sort(key=lambda r: (r["nicGbps"], r["servers"]))
    assert [(r["nicGbps"],r["servers"]) for r in cases] == [(b, m) for b in (400,800) for m in (2,4,8)]
    results = iter([cases[:3], cases[3:]])
    body = re.sub(r"<table>.*?</table>", lambda m: mark_table(m, results), body, flags=re.S)
    assert next(results, None) is None
    assert "$" not in body
    OUTPUT.write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ForestColl 01 · Milestones and open questions</title>
<style>{CSS}</style></head>
<body><main><header>Experiment 01 &nbsp; / &nbsp; Milestone tracker &nbsp; / &nbsp; 27 December 2026</header>
<nav aria-label="Milestones">{''.join(nav)}</nav>
{body}</main></body></html>
""")


if __name__ == "__main__":
    build()
