"""index.html: course home: the ten topics with links into the notes and notebooks, the PDF, Colab buttons, glossary."""
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
import shared as S  # noqa: E402
from sitebuild import COLAB, page_shell  # noqa: E402
import qnn_content as C  # noqa: E402

TOPICS = [
    ("Session on QML, QNN, HHL", "t-session", "The plan, the roadmap flowchart and what you will be able to do", None),
    ("Introduction", "t-intro", "Qubit, measurement and shots, gates, entanglement, interference, a short history", "1"),
    ("Why QML", "t-why", "Three hopes (state space, linear algebra, quantum data) and the fine print", "1"),
    ("Quantum models of ML algorithms", "t-models", "HHL step by step on a fertiliser blend; quantum PCA, quantum SVM, quantum kernels", "1"),
    ("Variational quantum machine learning", "t-variational", "Parameterised circuits, encodings, the parameter-shift rule, barren plateaus", "2"),
    ("Building neural networks in quantum model", "t-qnn", "Classical vs quantum neural networks; where the non-linearity comes from", "2"),
    ("A single-qubit neural network", "t-single", "Data re-uploading = a Fourier series; fitting Nagpur's seasonal temperature", "3"),
    ("A single-qubit neural network for classification", "t-classify", "U3(w·x + b) layers; the circle test; rice vs jute from weather", "4"),
    ("Hybrid quantum-classical neural network for molecular energy problem", "t-hybrid", "H₂ Hamiltonian, VQE, a classical network that predicts the circuit angle", "5"),
    ("Summary", "t-summary", "Scoreboard, take-home messages, glossary, check-yourself questions, references", None),
]


def build():
    nbs = C.NOTEBOOKS
    rows = "".join(
        f'<tr><td>{i}</td><td><a href="session.html#{aid}"><b>{html.escape(t)}</b></a><br><span class="small">{html.escape(d)}</span></td>'
        + (f'<td><a href="session.html#nbqnn-{nb}">Notebook {nb}</a> · <a href="{COLAB}{nbs[nb]["file"]}_STUDENT.ipynb" target="_blank" rel="noopener">Colab</a></td>'
           if nb else "<td>all notebooks</td>" if i == 10 else "<td></td>") + "</tr>"
        for i, (t, aid, d, nb) in enumerate(TOPICS, 1))
    nbrows = "".join(
        f'<tr><td>Notebook {k}</td><td>{html.escape(s["title"])}<br><span class="small">{html.escape(s["parts"])}</span></td>'
        f'<td><a class="btn colab" href="{COLAB}{s["file"]}_STUDENT.ipynb" target="_blank" rel="noopener">Open in Colab</a> '
        f'<a href="{COLAB}{s["file"]}_INSTRUCTOR.ipynb" target="_blank" rel="noopener">with solutions</a> · '
        f'<a href="notebooks/{s["file"]}_STUDENT.ipynb" download>.ipynb</a></td></tr>'
        for k, s in nbs.items())
    side = (f'<nav id="side"><a class="brand" href="index.html"><img src="assets/avyagraha_logo_white.png" alt="Avyagraha"><b>QML · QNN · HHL<br>'
            f'<span>Course home</span></b></a><a class="nbh" href="#top">Overview</a><a href="#topics">The ten topics</a>'
            f'<a href="#notes">Theory notes (PDF)</a><a href="#notebooks">Notebooks in Colab</a><a href="#honest">Honesty notes</a>'
            f'<div class="grp">Pages</div><a href="session.html">Theory notes and notebooks</a><a href="quiz.html">Quiz</a>'
            f'<a href="{S.SITE}" target="_blank" rel="noopener">Avyagraha · aviqlabs.com</a></nav>')
    body = f'''<style>.hi{{font-family:"Kohinoor Devanagari","Noto Sans Devanagari","Nirmala UI","Mangal",sans-serif}}
.hub td{{vertical-align:top}} .hub td:first-child{{white-space:nowrap;font-weight:600}} .hi-sub{{font-size:19px;margin-top:4px;color:#E6DDF5}}</style>
<header class="hero" id="top"><div class="wrap">
 <div class="hero-top"><a href="{S.SITE}" target="_blank" rel="noopener"><img src="assets/avyagraha_logo_white.png" alt="Avyagraha" class="hero-logo"></a>
 <div><div class="kicker">{S.PROGRAMME}</div><h1>{html.escape(S.TOPIC)}</h1>
 <div class="hi-sub"><span class="hi" lang="hi">{S.TOPIC_HI}</span></div></div></div>
 <p class="lead">Theory notes and hands-on notebooks for a session on quantum machine learning: from the qubit to the HHL algorithm, variational
 circuits, quantum neural networks, a neural network made of a single qubit, and a hybrid quantum-classical network for the energy of a molecule.
 Every circuit is simulated on an ordinary computer, every number comes from the executed notebooks, and every quantum model is compared honestly
 with classical ones.</p>
 <div class="person">{S.AUTHOR}<small>{S.ROLE}, {S.FIRM} · <a href="{S.SITE}" target="_blank" rel="noopener">www.aviqlabs.com</a></small></div>
 <div class="cta"><a class="btn" href="session.html">Theory notes and notebooks</a><a class="btn" href="assets/QML_QNN_HHL_Theory_Notes.pdf" target="_blank">Theory notes (PDF)</a>
 <a class="btn ghost" href="#notebooks">Notebooks in Colab</a><a class="btn ghost" href="quiz.html">Quiz</a></div>
</div></header>
<div class="wrap hub">
<section class="part" id="topics"><div class="part-head"><span class="tag">Syllabus</span><h1>The ten topics</h1></div>
<table class="plain wide"><thead><tr><th>No.</th><th>Topic (opens the notes)</th><th>Practical</th></tr></thead><tbody>{rows}</tbody></table></section>
<section class="part" id="notes"><div class="part-head"><span class="tag">Read</span><h1>Theory notes</h1></div>
<p>The notes explain each topic in plain words, then with the maths, then with the notebook's real result, and end with a glossary,
check-yourself questions and 32 references checked against Crossref and arXiv. Read them on the <a href="session.html">session page</a>
(interactive flowcharts, maths typeset in the browser) or download the <a href="assets/QML_QNN_HHL_Theory_Notes.pdf" target="_blank">PDF</a> (18 pages).</p></section>
<section class="part" id="notebooks"><div class="part-head"><span class="tag">Practice</span><h1>Notebooks</h1></div>
<p>Each notebook comes as a participant copy (exercises blank, marked ____) and a copy with solutions and saved outputs. They open in Google
Colab with nothing to upload; cells that need Qiskit or PennyLane install them first. On the session page the NumPy cells also run in your browser.</p>
<table class="plain wide"><tbody>{nbrows}</tbody></table></section>
<section class="part" id="honest"><div class="part-head"><span class="tag">Read first</span><h1>Honesty notes</h1></div>
<ul><li>All quantum circuits are <b>simulated</b> without noise. Real hardware adds gate errors and shot noise.</li>
<li>The fertiliser target in Notebook 1 (100 kg N, 50 kg P₂O₅ per hectare) is illustrative; HHL is shown for understanding, and <code>np.linalg.solve</code> is far faster for such a problem.</li>
<li>Where classical models do better (two moons, rice vs jute), the notes and notebooks say so. The single-qubit network equals, and cannot beat, a Fourier series of the same degree.</li>
<li>H₂ in a minimal basis is a 4-qubit toy problem; it is used to teach the hybrid method, not to claim an advantage.</li>
<li>Hindi technical terms follow the glossary of the speaker's lecture; please report any that read oddly.</li></ul></section>
</div>'''
    out = page_shell(f"{S.TOPIC} · GHRCE · Avyagraha", "Theory notes and Colab notebooks: QML, quantum neural networks, HHL, single-qubit networks, hybrid networks for molecules.",
                     side, body)
    (ROOT / "docs" / "index.html").write_text(out, encoding="utf-8")
    print("docs/index.html written")
