"""Builds index.html from template.html: copies code excerpts from the repository (so text and line numbers are exact) and
embeds the recorded trace. In the template, [[code FILE START-END new=LINES]] inserts an excerpt; lines in `new` are marked as
lines that exist only because of multimem.
Usage: python build_walkthrough.py"""
import html
import io
import json
import keyword
import os
import re
import tokenize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
STUDY = "experiments/multimem_optimum/"
TRACE = os.path.join(ROOT, STUDY, "results", "2026-12-17", "walkthrough_trace.json")


def highlightedLines(path):
    source = open(path).read()
    lines = source.split("\n")
    marks = {}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        kind = {tokenize.COMMENT: "c", tokenize.STRING: "s", tokenize.NUMBER: "n"}.get(token.type)
        if token.type == tokenize.NAME and keyword.iskeyword(token.string):
            kind = "k"
        if kind is None:
            continue
        for row in range(token.start[0], token.end[0] + 1):
            begin = token.start[1] if row == token.start[0] else 0
            end = token.end[1] if row == token.end[0] else len(lines[row - 1])
            marks.setdefault(row, []).append((begin, end, kind))
    result = []
    for number, line in enumerate(lines, 1):
        out, position = "", 0
        for begin, end, kind in sorted(marks.get(number, [])):
            out += html.escape(line[position:begin]) + f'<i class="{kind}">' + html.escape(line[begin:end]) + "</i>"
            position = end
        result.append(out + html.escape(line[position:]))
    return result


def lineSet(text):
    numbers = set()
    for part in filter(None, text.split(",")):
        low, _, high = part.partition("-")
        numbers.update(range(int(low), int(high or low) + 1))
    return numbers


def excerpt(match):
    path, spans, new = match.group(1), match.group(2), lineSet(match.group(3) or "")
    lines = highlightedLines(os.path.join(ROOT, path))
    body = ""
    previous = None
    shown = sorted(lineSet(spans))
    indent = min(len(re.match(r" *", re.sub(r"<[^>]+>", "", lines[n - 1])).group()) for n in shown if re.sub(r"<[^>]+>", "", lines[n - 1]).strip())
    for number in shown:
        if previous is not None and number != previous + 1:
            body += '<span class="gap">⋯</span>'
        text = lines[number - 1]
        text = text[indent:] if text[:indent].strip() == "" else re.sub(r"^(<[^>]+>)? {%d}" % indent, r"\1", text)
        body += f'<span class="ln{" new" if number in new else ""}" data-n="{number}">{text or " "}</span>'
        previous = number
    legend = '<span class="newkey">added for multimem</span>' if new else ""
    return f'<div class="code"><div class="codehead"><span>{html.escape(path)}:{shown[0]}–{shown[-1]}</span>{legend}</div><pre>{body}</pre></div>'


def main():
    page = open(os.path.join(HERE, "template.html")).read()
    page = re.sub(r"\[\[code (\S+) ([\d,\-]+)(?: new=([\d,\-]+))?\]\]", excerpt, page)
    trace = json.dumps(json.load(open(TRACE)), separators=(",", ":")).replace("</", "<\\/")
    page = page.replace("/*TRACE*/null", trace)
    assert "[[code" not in page, page[page.index("[[code"):][:80]
    open(os.path.join(HERE, "index.html"), "w").write(page)
    print("index.html", len(page))


if __name__ == "__main__":
    main()
