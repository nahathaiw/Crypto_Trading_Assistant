"""Build slides/report.pdf with LaTeX (pdflatex, A4) from slides/slides.html. Run build_slides.py first."""
import json
import re
import subprocess
from html.parser import HTMLParser

from PIL import Image, ImageDraw, ImageFont

from build_slides import OUT

COLORS = ("338CED", "E76624", "1A9FB8", "D28E05", "E24D8B", "8F7FF0")
VOID = {"br", "img", "meta", "line"}
HEAD = r"""\documentclass[a4paper,11pt]{article}
\usepackage[T1]{fontenc}\usepackage{mathptmx,microtype,booktabs,tabularx,pgfplots,enumitem,titlesec,fancyhdr,needspace}\usepackage[margin=25mm]{geometry}\usepackage[hidelinks]{hyperref}\pgfplotsset{compat=1.15}
\hbadness=10000
\definecolor{ink}{HTML}{191919}\definecolor{dim}{HTML}{666666}\definecolor{blue2}{HTML}{1F5FAF}\definecolor{todo}{HTML}{CC0000}
""" + "".join(f"\\definecolor{{s{i}}}{{HTML}}{{{c}}}" for i, c in enumerate(COLORS, 1)) + r"""
\titleformat{\section}{\large\bfseries\color{blue2}\raggedright}{\thesection.}{.5em}{}\titlespacing*{\section}{0pt}{16pt plus 4pt}{6pt}\setlist{nosep,leftmargin=1.4em}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}\fancyhead[L]{\color{dim}\footnotesize AI Crypto Trading Assistant}\fancyhead[R]{\color{dim}\footnotesize Generative AI final project}\fancypagestyle{first}{\fancyhead{}}\setlength{\headheight}{14pt}\fancyfoot[C]{\color{dim}\footnotesize\thepage}
\hypersetup{colorlinks=true,urlcolor=blue2,pdftitle={AI Crypto Trading Assistant}}\setlength{\parindent}{0pt}\setlength{\parskip}{6pt}\setlength{\fboxsep}{5pt}\renewcommand{\arraystretch}{1.25}
\begin{document}\color{ink}
"""


class Tree(HTMLParser):
    def __init__(self):
        super().__init__()
        self.root = {"tag": "root", "a": {}, "c": []}
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = {"tag": tag, "a": dict(attrs), "c": []}
        self.stack[-1]["c"].append(node)
        if tag not in VOID:
            self.stack.append(node)

    def handle_endtag(self, tag):
        if tag in [n["tag"] for n in self.stack[1:]]:
            while self.stack.pop()["tag"] != tag:
                pass

    def handle_data(self, data):
        self.stack[-1]["c"].append(data)


def cjk(m):
    """pdfLaTeX has no Chinese font here, so Chinese text becomes a small image."""
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 200, index=3)
    name = f"cjk_{'_'.join(f'{ord(c):x}' for c in m[0])}.png"
    im = Image.new("RGB", (200 * len(m[0]), 240), "white")
    ImageDraw.Draw(im).text((0, -40), m[0], font=font, fill="#191919")
    im.save(OUT / "img" / name)
    return f"\\raisebox{{-.2em}}{{\\includegraphics[height=1.2em]{{img/{name}}}}}"


def esc(t):
    t = re.sub('"([^"]*)"', '“\\1”', t)
    t = "".join({"\\": r"\textbackslash{}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}.get(c, "\\" + c if c in "&%$#_{}" else c) for c in t)
    t = re.sub("[\u4e00-\u9fff]+", cjk, t).replace("\n", " ").replace("\"", "\\textquotedbl{}")
    return re.sub(r"(^|[\s(])-(?=\d)", r"\1\\textminus{}", t)


figures = 0


def caption(text):
    global figures
    figures += 1
    return f"\\par{{\\centering\\footnotesize\\textbf{{Figure {figures}.}} {text}\\par}}\n"


def find(n, tag):
    return [x for c in n["c"] if isinstance(c, dict) for x in ([c] if c["tag"] == tag else []) + find(c, tag)]


def inner(n):
    return "".join(tex(c) for c in n["c"])


def columns(n, widths):
    kids = [c for c in n["c"] if isinstance(c, dict)]
    cell = lambda k: tex(k) if k["tag"] == "figure" else inner(k)
    return "\\hfill".join(f"\\begin{{minipage}}[t]{{{w}\\linewidth}}\\setlength{{\\parskip}}{{4pt}}\\raggedright\\vspace{{0pt}} {cell(k)}\\end{{minipage}}" for k, w in zip(kids, widths)) + "\\par\n"


def plot(n):
    d = json.loads(find(n, "script")[0]["c"][0])
    last, ticks = len(d["times"]) - 1, [round((len(d["times"]) - 1) * k / 4) for k in range(5)]
    lines = "".join(f"\\addplot[s{s},line width={1.3 if s == 1 else .8}pt{',dashed' if s == 4 else ''}] coordinates {{" + "".join(f"({i},{v})" for i, v in enumerate(c)) + f"}};\\addlegendentry{{{esc(name)}}}"
                    for name, s, c in zip(d["names"], d["slots"], d["curves"]))
    return ("\\begin{tikzpicture}\\begin{axis}[width=\\linewidth,height=68mm,xmin=0,xmax=" + str(last) + ",axis lines=left,axis line style={dim},ymajorgrids,grid style={black!10},"
            "tick label style={font=\\scriptsize,color=dim},scaled ticks=false,yticklabel style={/pgf/number format/fixed},xtick={" + ",".join(map(str, ticks)) + "},xticklabels={" + ",".join(d["times"][i][5:10] for i in ticks)
            + "},legend columns=3,legend style={font=\\scriptsize,draw=none,at={(.5,-.14)},anchor=north}]" + lines + "\\end{axis}\\end{tikzpicture}" + caption(inner(find(n, "figcaption")[0])))


def table(n):
    rows = [[c for c in r["c"] if isinstance(c, dict)] for r in find(n, "tr")]
    spec = "".join("r" if "num" in c["a"].get("class", "") else ">{\\raggedright\\arraybackslash}X" for c in rows[0])
    line = lambda r, bold="": " & ".join(bold + "{" + inner(c) + "}" for c in r) + "\\\\"
    return f"{{\\small\\begin{{tabularx}}{{\\linewidth}}{{@{{}}{spec}@{{}}}}\\toprule {line(rows[0], chr(92) + 'textbf')}\\midrule " + "".join(line(r) for r in rows[1:]) + "\\bottomrule\\end{tabularx}}\\par\n"


def tex(n):
    if isinstance(n, str):
        return esc(n)
    tag, cls, a = n["tag"], n["a"].get("class", ""), n["a"]
    if tag == "span" and cls == "no":
        return ""
    if tag == "table":
        return table(n)
    if tag == "figure":
        return plot(n)
    if tag == "img":
        return f"\\includegraphics[width=\\linewidth,height=.4\\textheight,keepaspectratio]{{{a['src']}}}" + caption(esc(a["alt"][0].upper() + a["alt"][1:]))
    if cls == "flow":
        kids = [c for c in n["c"] if isinstance(c, dict)]
        return "\\hfill".join(f"\\fcolorbox{{{'blue2' if 'code' in k['a'].get('class', '') else 'black!25'}}}{{white}}{{\\begin{{minipage}}[t][27mm]{{.155\\textwidth}}\\raggedright\\scriptsize {inner(k)}\\end{{minipage}}}}" for k in kids) + "\\par\\vspace{4mm}\n"
    if cls == "cols":
        return columns(n, (.48, .48))
    if "grid-template-columns" in a.get("style", ""):
        return inner(n) if not find(n, "figure") else "".join(tex(c) if c["tag"] == "figure" else inner(c) for c in n["c"] if isinstance(c, dict))
    if cls == "slot":
        return "\\fcolorbox{todo}{white}{\\parbox{.9\\linewidth}{\\centering\\vspace{8mm}" + inner(n) + "\\vspace{8mm}}}\\par "
    x = inner(n)
    if tag == "b":
        return f"\\textbf{{{x}}}" + ("\\par " if n.get("block") else "")
    return {"h1": f"\\thispagestyle{{first}}{{\\centering\\LARGE\\bfseries {x}\\par}}", "h2": f"\\needspace{{58mm}}\\section{{{x}}}", "br": "\\\\ ", "a": f"\\href{{{a.get('href', '')}}}{{{x}}}", "ul": f"\\begin{{itemize}}{x}\\end{{itemize}}",
            "li": f"\\item {x}\n", "p": (f"{{\\centering {x}\\par}}\n" if cls == "sub" else f"{{\\footnotesize\\color{{dim}} {x}\\par}}\n" if cls == "note" else f"{{{x}\\par}}\n"),
            "span": f"{{\\color{{todo}}\\bfseries {x}}}" if cls == "todo" else x}.get(tag, x)


def main():
    t = Tree()
    t.feed((OUT / "slides.html").read_text())
    for f in [x for x in find(t.root, "div") if x["a"].get("class") == "flow"]:
        for b in find(f, "b"):
            b["block"] = True
    pages = find(t.root, "section")
    (OUT / "report.tex").write_text(HEAD + "\n".join(map(inner, pages)).replace("See the slide on AI help", "See the section on AI help") + "\\end{document}\n")
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"], cwd=OUT, capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("\n".join(x for x in r.stdout.splitlines() if x.startswith(("!", "l.")))[:1500])
    log = (OUT / "report.log").read_text(errors="ignore")
    print(f"Built report.pdf (A4), {log.count('Overfull')} overfull boxes, {log.count('Missing character')} missing characters")


if __name__ == "__main__":
    main()
