"""session.html: theory notes (Part A, from notes/notes.md via scripts/build_notes.py) + five notebooks (Part B).

Build order: python common/nbbuild.py qnn  ->  python scripts/extract_figs.py  ->  python scripts/build_notes.py
          -> python common/sitebuild.py qnn hub quiz
"""
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _keys():
    out = {}
    for k in "12345":
        f = ROOT / "results" / f"qnn_nb{k}_keys.json"
        out[k] = json.loads(f.read_text()) if f.exists() else {}
    return out


KEYS = _keys()
(ROOT / "docs" / "assets" / "qnn_data.js").write_text("window.QNN_DATA = " + json.dumps(KEYS, ensure_ascii=False) + ";\n")

META = {"ho": "qnn", "label": "QML · QNN · HHL", "id": "qnn",
        "title": "Quantum machine learning, quantum neural networks and HHL",
        "short": "Theory notes and notebooks", "page": "session.html",
        "lead": "Ten topics, from the qubit to a hybrid quantum-classical neural network: why quantum machine learning, the HHL algorithm "
                "solving a fertiliser-blend equation, variational circuits and the parameter-shift rule, a quantum neural network and its "
                "barren plateau, a single-qubit network that learns Nagpur's seasonal temperature, a single-qubit classifier for rice vs jute, "
                "and a hybrid network that computes the energy of H₂. Every circuit is simulated; every number comes from the notebooks."}

THEORY_TOC = [("t-session", "1 · Session on QML, QNN, HHL"), ("t-intro", "2 · Introduction"), ("t-why", "3 · Why QML"),
              ("t-models", "4 · Quantum models of ML algorithms"), ("t-variational", "5 · Variational QML"),
              ("t-qnn", "6 · Building quantum neural networks"), ("t-single", "7 · A single-qubit neural network"),
              ("t-classify", "8 · Single-qubit classifier"), ("t-hybrid", "9 · Hybrid NN for molecular energy"),
              ("t-summary", "10 · Summary")]

STYLE = '''<style>
.notes h2{margin-top:44px;padding-top:10px;border-top:1px solid var(--line)}
.notes h2:first-child{border-top:0;margin-top:8px}
.notes h3{margin-top:24px}
.notes table{border-collapse:collapse;margin:12px 0 18px;font-size:14.5px;width:100%}
.notes table th,.notes table td{border-bottom:1px solid #d9dee2;padding:6px 9px;text-align:left;vertical-align:top}
.notes table thead th{border-bottom:2px solid #8a979e}
.notes figure{margin:18px auto;text-align:center}
.notes figure img{max-width:100%;height:auto;border:1px solid #e3e6e8;background:#fff}
.notes figcaption{font-size:13.5px;color:#4d5a61;margin-top:6px;text-align:left}
.notes .math.display{display:block;overflow-x:auto;margin:10px 0}
.notes .katex{font-size:1.06em}
.notes blockquote,.notes .box.warn{margin:16px 0}
.hi{font-family:"Kohinoor Devanagari","Noto Sans Devanagari","Nirmala UI","Mangal",sans-serif;color:#5a3d8a}
.pdf-cta{border:1px solid var(--line);border-left:5px solid var(--navy);padding:12px 16px;margin:10px 0 18px;background:#fbfbf8}
</style>
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.11/katex.min.css">
<script defer src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.11/katex.min.js"></script>
<script defer src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.11/contrib/auto-render.min.js"
 onload="renderMathInElement(document.querySelector('.notes'),{delimiters:[{left:'\\\\[',right:'\\\\]',display:true},{left:'\\\\(',right:'\\\\)',display:false}],throwOnError:false})"></script>
'''

_body = (ROOT / "build" / "notes_body.html").read_text(encoding="utf-8") if (ROOT / "build" / "notes_body.html").exists() else ""
THEORY = (STYLE + '<div class="pdf-cta"><b>The same notes as a PDF</b> (18 pages, with all figures and references): '
          '<a href="assets/QML_QNN_HHL_Theory_Notes.pdf" target="_blank" rel="noopener">QML_QNN_HHL_Theory_Notes.pdf</a>. '
          'On this page the maths is typeset in the browser and the flowcharts are interactive.</div>'
          f'<div class="notes">{_body}</div>')

PLAN = '''
<div class="grid2">
<table class="plain plan"><thead><tr><th>Minutes</th><th>Activity</th></tr></thead><tbody>
<tr><td colspan="2"><b>Theory (Part A) · about 85 min</b></td></tr>
<tr><td>5</td><td>1 · The session at a glance: roadmap flowchart (Play), the ten topics</td></tr>
<tr><td>12</td><td>2 · Qubit, Bloch sphere, measurement and shots, gates, Bell state, interference</td></tr>
<tr><td>8</td><td>3 · Why QML: three hopes, four kinds of QML, the fine print</td></tr>
<tr><td>15</td><td>4 · HHL: the five steps on the board, the fertiliser blend, cost and caveats; QPCA, QSVM, kernels</td></tr>
<tr><td>12</td><td>5 · Variational loop, encodings, parameter-shift rule (derive it), barren plateaus</td></tr>
<tr><td>8</td><td>6 · Classical vs quantum neural network; where the non-linearity comes from; Fourier view</td></tr>
<tr><td>8</td><td>7–8 · Single-qubit network: re-uploading, Fourier series; classifier with U3(w·x + b)</td></tr>
<tr><td>12</td><td>9 · Molecule → qubits → VQE → hybrid network; 10 · Summary and the questions to ask of any claim</td></tr>
<tr><td colspan="2"><b>Practical (Part B) · about 95 min</b></td></tr>
<tr><td>20</td><td>Notebook 1: Bell state, memory wall, HHL step by step, reading the answer, Qiskit check</td></tr>
<tr><td>20</td><td>Notebook 2: parameter shift, 2-qubit QNN vs classical models, shot noise, barren plateau</td></tr>
<tr><td>15</td><td>Notebook 3: single-qubit network on Nagpur temperature</td></tr>
<tr><td>15</td><td>Notebook 4: circle test and rice vs jute</td></tr>
<tr><td>20</td><td>Notebook 5: H₂ Hamiltonian, VQE, hybrid network; quiz</td></tr>
</tbody></table>
<div>
<div class="box key"><div class="box-title">Learning outcomes</div><ol class="outcomes">
<li>Write qubit states and gates as vectors and matrices, and explain measurement, shots and entanglement.</li>
<li>Explain why quantum computers were proposed for machine learning, and list the conditions (loading, readout, conditioning, noise) that decide whether a speed-up survives.</li>
<li>Follow the five steps of the HHL algorithm, run it on a 2 × 2 system and interpret fidelity and success probability.</li>
<li>Build, differentiate with the parameter-shift rule and train a variational quantum circuit; recognise shot noise and barren plateaus.</li>
<li>Show that a single-qubit re-uploading network is a Fourier series and train it for regression and classification.</li>
<li>Explain how a classical neural network and a quantum circuit are trained together for a molecular energy problem.</li></ol></div>
<div class="box teach"><div class="box-title">How to run this session</div>
For a 3-hour slot follow the plan as written. For 2 hours: teach Part A sections 1–5 and 7, then run Notebooks 1, 3 and 5 only; Notebooks 2 and 4 are
self-study. Ask participants to open the notebooks in Colab (participant copies have blanks, marked ____) while you run the same cells here.
Cells marked "Runs in Colab or Jupyter" need Qiskit or PennyLane: their saved outputs are shown on this page.</div>
<div class="box stat"><div class="box-title">Before the class</div>Open this page once on the projector computer with internet: Python (Pyodide) and
KaTeX load from a CDN and the browser caches them. Every NumPy cell runs in the browser; the longest (training loops in Notebooks 3 and 4) take
up to a minute there and a few seconds in Colab.</div>
</div></div>
'''

DATA_FILES = ["Crop_recommendation.csv", "nagpur_tmax_seasonal.csv", "h2_hamiltonians.json"]
PACKAGES = ["numpy", "pandas", "scipy", "matplotlib", "scikit-learn"]
MICROPIP = []
SCRIPTS = ["qnn_data.js", "qnn_flows.js"]
FILES_TABLE = [
    ("nagpur_tmax_seasonal.csv", "Mean daily maximum temperature (°C) at Nagpur for each day of the year (doy 1–365), averaged over 2001–2025, from NASA "
                                 "POWER daily data (29 February dropped). Used in Notebook 3."),
    ("Crop_recommendation.csv", "Crop Recommendation dataset (Ingle 2020, Kaggle; public): N, P, K, temperature, humidity, pH, rainfall and a crop label "
                                "for 2200 rows (100 per crop). Notebook 4 uses rice and jute."),
    ("h2_hamiltonians.json", "Qubit Hamiltonians of H₂ (STO-3G basis, Jordan–Wigner mapping, 4 qubits, 15 Pauli terms) at 24 bond lengths 0.3–2.5 Å, "
                             "with Hartree–Fock and exact (full CI) energies, computed with PennyLane quantum chemistry by scripts/make_data.py. Notebook 5."),
]
REFERENCES = '''
<li>The full reference list (32 papers, all checked against Crossref or arXiv) is at the end of the theory notes above and in the PDF.</li>
<li>Harrow A.W., Hassidim A., Lloyd S. (2009) Quantum algorithm for linear systems of equations. <em>Physical Review Letters</em> 103: 150502.</li>
<li>Aaronson S. (2015) Read the fine print. <em>Nature Physics</em> 11: 291-293.</li>
<li>Cerezo M. et al. (2021) Variational quantum algorithms. <em>Nature Reviews Physics</em> 3: 625-644.</li>
<li>McClean J.R. et al. (2018) Barren plateaus in quantum neural network training landscapes. <em>Nature Communications</em> 9: 4812.</li>
<li>Pérez-Salinas A., Cervera-Lierta A., Gil-Fuster E., Latorre J.I. (2020) Data re-uploading for a universal quantum classifier. <em>Quantum</em> 4: 226.</li>
<li>Schuld M., Sweke R., Meyer J.J. (2021) Effect of data encoding on the expressive power of variational quantum-machine-learning models. <em>Physical Review A</em> 103: 032430.</li>
<li>Cervera-Lierta A., Kottmann J.S., Aspuru-Guzik A. (2021) Meta-variational quantum eigensolver. <em>PRX Quantum</em> 2: 020329.</li>
<li>Peruzzo A. et al. (2014) A variational eigenvalue solver on a photonic quantum processor. <em>Nature Communications</em> 5: 4213.</li>
<li>Tools: NumPy, pandas, SciPy, scikit-learn, matplotlib; Qiskit and PennyLane (open source) for the checks; Pyodide (Python in the browser); KaTeX; Plotly.js.</li>
'''


def glance(keys):
    a, b, c, d, e = (KEYS.get(k, {}) for k in "12345")
    if not all([a, b, c, d, e]):
        return ""
    tiles = [
        (f'{a["dap"]} + {a["urea"]} kg', f'DAP and urea per hectare for 100 kg N and 50 kg P₂O₅: HHL finds the direction of this answer with fidelity '
                                         f'above 0.9999 from 6 clock qubits, but at 9 clock qubits only about {float(a["p9"]) * 1e5:.0f} runs in 100,000 succeed'),
        (f'{b["acc4"]} vs {b["acc_svm"]}', "test accuracy of a 4-layer, 2-qubit quantum neural network vs an RBF support vector machine on the two moons"),
        (f'{b["bp2"]} → {b["bp10"]}', "variance of a gradient in random 40-layer circuits at 2 and at 10 qubits: the barren plateau"),
        (f'{c["q4"]} °C', f'error of a single-qubit network with 4 uploads on Nagpur\'s seasonal Tmax: identical to the best Fourier series of degree 4 ({c["f4"]} °C)'),
        (f'{d["r4"]} vs {d["rsvm"]}', "rice vs jute from temperature, humidity and rainfall: single-qubit classifier (4 layers) vs SVM"),
        (f'{e["max_unseen"]} mHa', f'largest error of the hybrid quantum-classical network on unseen H₂ bond lengths (chemical accuracy 1.6 mHa); '
                                   f'Hartree–Fock is off by {e["hf_far"]} mHa at 2.5 Å'),
    ]
    return '<div class="glance">' + "".join(
        f'<div class="stat-tile"><div class="num">{html.escape(n)}</div><div class="lbl">{html.escape(l)}</div></div>' for n, l in tiles) + "</div>"
