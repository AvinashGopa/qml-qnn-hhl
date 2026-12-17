"""Theory notes: one Markdown source (notes/notes.md) -> the web theory section (HTML) and the PDF.

    python scripts/build_notes.py            -> build/notes_body.html, docs/assets/QML_QNN_HHL_Theory_Notes.pdf

{{K.key}} placeholders are filled from results/qnn_nbK_keys.json (written when the notebooks are executed), so every
number in the notes is the number the notebook printed. Hindi terms are written [term]{.hi}.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
import shared as S  # noqa: E402

NOTES, BUILD = ROOT / "notes", ROOT / "build"
PDF_NAME = "QML_QNN_HHL_Theory_Notes.pdf"
PANDOC = shutil.which("pandoc") or "/opt/anaconda3/bin/pandoc"

LUA = r'''
function Span(el)
  if el.classes:includes("hi") then
    if FORMAT:match("latex") then
      local t = {pandoc.RawInline("latex", "{\\hifont ")}
      for _, x in ipairs(el.content) do table.insert(t, x) end
      table.insert(t, pandoc.RawInline("latex", "}"))
      return t
    else
      el.attributes["lang"] = "hi"
      return el
    end
  end
end
function BlockQuote(el)
  if FORMAT:match("latex") then
    local t = {pandoc.RawBlock("latex", "\\begin{notebox}")}
    for _, x in ipairs(el.content) do table.insert(t, x) end
    table.insert(t, pandoc.RawBlock("latex", "\\end{notebox}"))
    return t
  end
  return pandoc.Div(el.content, {class = "box warn"})
end
'''

PREAMBLE = r'''
\usepackage{fontspec}
\newfontfamily\hifont[Script=Devanagari]{Kohinoor Devanagari}
\usepackage{newunicodechar}
\newunicodechar{⟨}{\ensuremath{\langle}}\newunicodechar{⟩}{\ensuremath{\rangle}}
\newunicodechar{₂}{\textsubscript{2}}\newunicodechar{₃}{\textsubscript{3}}\newunicodechar{₅}{\textsubscript{5}}
\newunicodechar{ⱼ}{\textsubscript{\textit{j}}}\newunicodechar{ₖ}{\textsubscript{\textit{k}}}\newunicodechar{ₗ}{\textsubscript{\textit{l}}}
\newunicodechar{⁻}{\textsuperscript{$-$}}\newunicodechar{¹}{\textsuperscript{1}}\newunicodechar{ⁿ}{\textsuperscript{\textit{n}}}
\newunicodechar{†}{\ensuremath{\dagger}}\newunicodechar{⊙}{\ensuremath{\odot}}\newunicodechar{≥}{\ensuremath{\geq}}\newunicodechar{≤}{\ensuremath{\leq}}
\newunicodechar{→}{\ensuremath{\rightarrow}}\newunicodechar{←}{\ensuremath{\leftarrow}}\newunicodechar{∝}{\ensuremath{\propto}}
\newunicodechar{σ}{\ensuremath{\sigma}}\newunicodechar{κ}{\ensuremath{\kappa}}\newunicodechar{θ}{\ensuremath{\theta}}\newunicodechar{ε}{\ensuremath{\varepsilon}}
\newunicodechar{λ}{\ensuremath{\lambda}}\newunicodechar{φ}{\ensuremath{\phi}}\newunicodechar{ρ}{\ensuremath{\rho}}\newunicodechar{ω}{\ensuremath{\omega}}
\newunicodechar{Ω}{\ensuremath{\Omega}}\newunicodechar{π}{\ensuremath{\pi}}
\usepackage{fancyhdr}
\pagestyle{fancy}\fancyhf{}\renewcommand{\headrulewidth}{0pt}
\fancyfoot[L]{\footnotesize Prepared by Dr. Avinash Gopa, Avyagraha Research and Analytics LLP (www.aviqlabs.com)}
\fancyfoot[R]{\footnotesize \thepage}
\fancypagestyle{plain}{\fancyhf{}\renewcommand{\headrulewidth}{0pt}\fancyfoot[L]{\footnotesize Prepared by Dr. Avinash Gopa, Avyagraha Research and Analytics LLP (www.aviqlabs.com)}\fancyfoot[R]{\footnotesize \thepage}}
\usepackage{xurl}
\usepackage{framed}
\newenvironment{notebox}{\begin{leftbar}\small}{\end{leftbar}}
\usepackage{titlesec}
\titleformat{\section}{\Large\bfseries}{}{0pt}{}
\titleformat{\subsection}{\large\bfseries}{}{0pt}{}
\titlespacing*{\section}{0pt}{16pt}{8pt}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\usepackage{float}\floatplacement{figure}{H}
\renewcommand{\arraystretch}{1.15}
'''


def keys():
    out = {}
    for f in sorted((ROOT / "results").glob("qnn_nb*_keys.json")):
        k = re.search(r"nb(\d+)", f.name).group(1)
        for name, v in json.loads(f.read_text()).items():
            out[f"{k}.{name}"] = str(v)
    return out


def filled():
    K = keys()
    src = (NOTES / "notes.md").read_text(encoding="utf-8")

    def rep(m):
        if m.group(1) not in K:
            raise KeyError(f"notes.md: no key {m.group(1)} (run nbbuild first)")
        return K[m.group(1)]
    out = re.sub(r"\{\{(\d+\.\w+)\}\}", rep, src)
    assert "{{" not in out
    return out


def pandoc(src, to, extra=()):
    BUILD.mkdir(exist_ok=True)
    (BUILD / "filter.lua").write_text(LUA)
    r = subprocess.run([PANDOC, "-f", "markdown+tex_math_dollars+bracketed_spans+raw_html+pipe_tables", "-t", to,
                        "--lua-filter", str(BUILD / "filter.lua"), *extra], input=src, capture_output=True, text=True, cwd=NOTES)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return r.stdout


def html_body():
    body = pandoc(filled(), "html5", ["--mathjax", "--wrap=none", "--shift-heading-level-by=1"])
    body = body.replace('src="fig/', 'src="assets/fig/')
    (ROOT / "docs" / "assets" / "fig").mkdir(parents=True, exist_ok=True)
    for f in (NOTES / "fig").glob("*.png"):
        shutil.copy(f, ROOT / "docs" / "assets" / "fig" / f.name)
    (BUILD / "notes_body.html").write_text(body, encoding="utf-8")
    return body


def pdf():
    src = filled()
    # vector versions of the TikZ diagrams in the PDF
    for name in ["hhl_circuit", "reupload_circuit", "hybrid_loop", "vqa_loop"]:
        src = src.replace(f"fig/{name}.png", f"fig/{name}.pdf")
    # in print, the interactive flowchart is replaced by a pointer to the web page
    src = re.sub(r'<div class="flow-widget"[^>]*></div>',
                 f"*Interactive flowcharts for every topic are on the course web page: {S.PAGES}session.html*", src)
    title = ("---\ntitle: 'Quantum Machine Learning: QML, Quantum Neural Networks and HHL'\n"
             "subtitle: 'Theory notes with practical notebooks'\n"
             f"author: '{S.AUTHOR}, {S.ROLE}, {S.FIRM}'\n"
             "date: 'December 2026'\n---\n\n")
    front = (f"{S.PROGRAMME_MD}\n\n**Course web page:** <{S.PAGES}>  \n**Notebooks (open in Google Colab):** "
             f"<https://github.com/{S.REPO}/tree/main/notebooks>\n\n\\tableofcontents\n\\newpage\n\n")
    (BUILD / "preamble.tex").write_text(PREAMBLE, encoding="utf-8")
    tex = pandoc(title + front + src, "latex", ["--standalone", "-V", "documentclass=article", "-V", "fontsize=11pt",
                                                "-V", "geometry=a4paper,margin=2.3cm,bottom=2.6cm", "-V", "mainfont=Times New Roman",
                                                "-V", "linkcolor=black", "-V", "urlcolor=black", "-V", "toccolor=black",
                                                "-H", str(BUILD / "preamble.tex"), "--resource-path", str(NOTES)])
    tex = tex.replace("{fig/", "{" + str(NOTES / "fig") + "/")
    (BUILD / "notes.tex").write_text(tex, encoding="utf-8")
    r = subprocess.run(["tectonic", "--keep-logs", "notes.tex"], cwd=BUILD, capture_output=True, text=True)
    if r.returncode:
        print(r.stderr[-3000:])
        raise RuntimeError("tectonic failed")
    log = (BUILD / "notes.log").read_text(errors="ignore")
    missing = sorted(set(re.findall(r"Missing character: There is no (.) ", log)))
    overfull = len(re.findall(r"Overfull \\hbox \((\d+\.\d+)pt", log))
    print(f"PDF built; missing glyphs: {missing or 'none'}; overfull boxes: {overfull}")
    shutil.copy(BUILD / "notes.pdf", ROOT / "docs" / "assets" / PDF_NAME)


if __name__ == "__main__":
    html_body()
    pdf()
    print("notes: HTML fragment and PDF written")
