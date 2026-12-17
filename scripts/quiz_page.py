"""quiz.html: 24 simple-to-medium questions in two sets (ideas; notebooks and results). Numbers come from results/qnn_nb*_keys.json."""
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "common"))
import shared as S  # noqa: E402
from sitebuild import brand_footer, page_shell  # noqa: E402

K = {k: json.loads((ROOT / "results" / f"qnn_nb{k}_keys.json").read_text()) for k in "12345"}


def q(text, options, answer, explain, level="concept"):
    return {"q": text, "options": options, "answer": answer, "explain": explain, "level": level}


THEORY = [
    q("A qubit is in the state 0.6|0⟩ + 0.8|1⟩. What is the probability of measuring 1?",
      ["0.8", "0.64", "0.36", "0.2"], 1, "The Born rule: P(1) = |0.8|² = 0.64, and P(0) = 0.36; they add up to 1."),
    q("What does a Hadamard followed by a CNOT do to |00⟩?",
      ["It gives |11⟩", "It gives the Bell state (|00⟩ + |11⟩)/√2, an entangled state", "Nothing", "It gives (|01⟩ + |10⟩)/√2 with no entanglement"], 1,
      f"The Hadamard makes a superposition on qubit 0 and the CNOT copies it into qubit 1. Notebook 1 measured only 00 ({K['1']['n00']}) and 11 ({K['1']['n11']})."),
    q("Why do people say n qubits are 'big'?",
      ["Each qubit stores a 64-bit number", "Their state has 2<sup>n</sup> amplitudes; 50 qubits ≈ 18 petabytes of classical memory",
       "They run at higher clock speeds", "Measurement returns 2<sup>n</sup> numbers at once"], 1,
      "The state vector doubles with every qubit. But a measurement returns only n bits, which is why size alone does not give speed."),
    q("Which statement about measurement is correct?",
      ["It reveals all amplitudes", "It returns one random outcome; estimating a probability needs many shots",
       "It never changes the state", "Its error does not depend on the number of shots"], 1,
      "Each shot is one sample. The standard error falls as 1/√shots: 100× more shots for 10× more precision."),
    q("What does the HHL algorithm output?",
      ["The vector x printed as numbers", "A quantum state |x⟩ proportional to A⁻¹|b⟩", "The eigenvalues of A", "The determinant of A"], 1,
      "HHL prepares |x⟩. Reading all of x needs many repeated runs, which can erase the speed-up."),
    q("In HHL, which step divides by the eigenvalues?",
      ["Loading |b⟩", "The Hadamards on the clock", "The controlled rotation of the ancilla, giving amplitude C/λ", "The final measurement of the b register"], 2,
      "Phase estimation writes λ into the clock; the ancilla rotation conditioned on the clock puts C/λ into an amplitude."),
    q("Which of these is NOT a condition for HHL's exponential speed-up?",
      ["A is sparse and well conditioned", "|b⟩ can be loaded quickly", "Only a summary of x is needed", "A must be a 2 × 2 matrix"], 3,
      "The speed-up is about large N. Aaronson (2015), 'Read the fine print', lists the real conditions: loading, sparsity, conditioning, readout."),
    q("What is 'dequantisation' (Tang 2019)?",
      ["Turning a qubit into a bit by measuring it", "A classical algorithm that matches a claimed quantum speed-up given similar data access",
       "Removing noise from a quantum computer", "Compiling a circuit into CNOTs"], 1,
      "Tang found a quantum-inspired classical algorithm for recommendation systems; several QML speed-ups were later dequantised."),
    q("In a variational quantum algorithm, what runs on the classical computer?",
      ["The encoding circuit", "The entangling gates", "The cost function and the optimiser that updates θ", "The measurement"], 2,
      "The quantum computer evaluates the circuit; an ordinary computer computes the cost and chooses the next angles."),
    q("The parameter-shift rule for a rotation gate says ∂f/∂θ equals:",
      ["f(θ + π/2) − f(θ − π/2) divided by 2", "f(θ + ε) − f(θ) divided by ε for a tiny ε", "f(π/2) · f(−π/2)", "zero at every θ"], 0,
      f"It is exact, with large shifts that survive noise. Notebook 2 matched finite differences to {K['2']['shift_err']}."),
    q("What is a barren plateau?",
      ["A circuit with no gates", "A cost landscape whose gradients become exponentially small as qubits are added, so training stalls",
       "A classical dataset with no labels", "A noise-free region of a chip"], 1,
      f"McClean et al. (2018). In Notebook 2 the gradient variance fell from {K['2']['bp2']} at 2 qubits to {K['2']['bp10']} at 10."),
    q("Where does a quantum neural network get its non-linearity in the data?",
      ["From a ReLU gate", "From encoding the data as rotation angles (sines and cosines), re-uploading, and measurement",
       "From the CNOT gate alone", "It has none: QNNs are linear in the data"], 1,
      "The evolution is linear in the state, but rotations by data angles and repeated uploads make the output a Fourier series in the data."),
]

PRACTICE = [
    q("Notebook 1: how much DAP and urea give 100 kg N and 50 kg P₂O₅ per hectare?",
      [f"{K['1']['dap']} kg DAP and {K['1']['urea']} kg urea", "100 kg DAP and 50 kg urea", "50 kg DAP and 100 kg urea", "217 kg urea only"], 0,
      "From 0.46·DAP = 50 (P₂O₅) and 0.18·DAP + 0.46·urea = 100 (N).", "practical"),
    q("Notebook 1: what happened to HHL's success probability as clock qubits were added?",
      ["It rose to 1", f"It fell, from {K['1']['p2']} at 2 clock qubits to {K['1']['p9']} at 9", "It stayed at 0.5", "It is always exactly 1 in a simulator"], 1,
      "More clock qubits represent smaller eigenvalues, so C must be smaller and the ancilla reads 1 less often.", "practical"),
    q("Notebook 2: how did the 4-layer, 2-qubit QNN compare on the two-moons test set?",
      [f"QNN {K['2']['acc4']}, SVM {K['2']['acc_svm']}: it matched the SVM but did not beat it", "It beat every classical model by 10 points",
       "It could not learn at all", "It needed no circuit runs"], 0,
      "Small QNNs can match small classical models on small data; they have no proven advantage there.", "practical"),
    q("Notebook 2: with 100 shots, ⟨Z⟩ estimates wobbled by about 0.017. With 10,000 shots?",
      [f"About {K['2']['sd10k']}", "About 0.017 (no change)", "About 0.0000017", "Exactly zero"], 0,
      "100 times more shots → 10 times smaller error (1/√shots).", "practical"),
    q("A single-qubit model uploads R<sub>z</sub>(x) L times. Its output is:",
      ["A polynomial of degree 2<sup>L</sup>", "A Fourier series with frequencies 0 … L", "Always a straight line", "A random function"], 1,
      "Each upload adds e<sup>±ix/2</sup> factors; Schuld, Sweke and Meyer (2021) showed the model is a degree-L Fourier series.", "concept"),
    q("Notebook 3: on Nagpur's seasonal maximum temperature, how did the single qubit with 4 uploads compare with a classical Fourier series of degree 4?",
      [f"Both {K['3']['q4']} °C: the qubit equals, but cannot beat, the Fourier fit", "The qubit was ten times better",
       "The qubit could not fit the monsoon dip at all", "The Fourier series failed"], 0,
      "The re-uploading qubit is a trainable Fourier series, so the best classical fit of the same degree is its ceiling.", "practical"),
    q("Notebook 3: why did one upload (L = 1) miss the monsoon dip?",
      ["It had too few data points", "It can only draw one annual wave (frequency 1)", "RZ cannot encode days", "Training diverged"], 1,
      f"L = 1 gives only the annual harmonic: RMSE {K['3']['q1']} °C. Two uploads add the half-year harmonic: {K['3']['q2']} °C.", "practical"),
    q("Why can a ONE-layer single-qubit classifier starting from |0⟩ use only the first feature?",
      ["U3 ignores all inputs", "Starting from |0⟩, the phases φ and λ of U3 do not change the measurement probabilities; only θ (feature 1) does",
       "The second feature is always zero", "Measurement removes features"], 1,
      f"p₁ = sin²(θ/2). On the circle test one layer scored {K['4']['c1']}; six layers {K['4']['c6']}.", "concept"),
    q("Notebook 4: rice vs jute from temperature, humidity and rainfall. Which is true?",
      [f"The 4-layer single qubit ({K['4']['r4']}) was below logistic regression ({K['4']['rlr']}) and SVM ({K['4']['rsvm']})",
       "The single qubit beat all classical models", "No model beat guessing", "Random forest scored 0.5"], 0,
      "One qubit learns a real crop decision, but classical classifiers do it better and cheaper.", "practical"),
    q("In the hybrid network for H₂, what does the classical neural network output?",
      ["The energy", "The bond length", "The angle θ of the quantum circuit for a given bond length", "The Pauli coefficients"], 2,
      "θ = NN(R); the circuit then gives the energy, and gradients flow back by parameter shift × back-propagation (meta-VQE idea).", "concept"),
    q("Notebook 5: how well did the hybrid network do on bond lengths it never saw?",
      [f"Largest error {K['5']['max_unseen']} mHa, within chemical accuracy (1.6 mHa)", "Errors of about 233 mHa", "It only worked on training points", "It needed one VQE per bond length"], 0,
      f"Trained on 9 bond lengths, it gave all 24 within chemical accuracy. Hartree–Fock is off by {K['5']['hf_far']} mHa at 2.5 Å.", "practical"),
    q("Why is chemistry often named as the first place for useful quantum advantage?",
      ["Molecules are classical objects", "Molecular electrons are quantum; strongly correlated systems such as the nitrogenase cofactor FeMoco are hard for exact classical methods",
       "Chemistry data sets are small", "Chemists prefer quantum computers"], 1,
      "Reiher et al. (2017) estimated that a fault-tolerant machine with about a hundred logical qubits could study FeMoco's reaction mechanism.", "concept"),
]

SETS = {"theory": {"title": "Ideas: qubits, why QML, HHL, variational circuits, QNNs", "page": "session.html", "questions": THEORY},
        "practice": {"title": "Notebooks: single-qubit networks, classifier, hybrid network and the results", "page": "session.html", "questions": PRACTICE}}


def build():
    for s in SETS.values():
        for i, x in enumerate(s["questions"]):
            assert 0 <= x["answer"] < len(x["options"]) and x["explain"], (s["title"], i)
    (ROOT / "docs" / "assets" / "quiz_data.js").write_text("window.QUIZ = " + json.dumps({"sets": SETS}, ensure_ascii=False, indent=1) + ";\n")
    n = sum(len(s["questions"]) for s in SETS.values())
    old = (ROOT.parent / "QML_Website" / "docs" / "quiz.html").read_text(encoding="utf-8")
    style = re.search(r'<div class="wrap" id="quiz">(<style>.*?</style>)', old, re.S).group(1)
    tabs = "".join(f'<button class="qz-tab" data-mode="{k}" type="button">{html.escape(v["title"])} ({len(v["questions"])})</button>'
                   for k, v in SETS.items()) + f'<button class="qz-tab" data-mode="all" type="button">Full quiz ({n})</button>'
    side = (f'<nav id="side"><a class="brand" href="index.html"><img src="assets/avyagraha_logo_white.png" alt="Avyagraha"><b>Quiz<br>'
            f'<span>QML · QNN · HHL</span></b></a><a class="nbh" href="#top">Overview</a><a href="#quiz">Questions</a>'
            f'<div class="grp">Pages</div><a href="index.html">Course home</a><a href="session.html">Theory notes and notebooks</a>'
            f'<a href="assets/QML_QNN_HHL_Theory_Notes.pdf" target="_blank">Theory notes (PDF)</a>'
            f'<a href="{S.SITE}" target="_blank" rel="noopener">Avyagraha · aviqlabs.com</a></nav>')
    body = f'''<header class="hero" id="top"><div class="wrap">
 <div class="hero-top"><a href="{S.SITE}" target="_blank" rel="noopener"><img src="assets/avyagraha_logo_white.png" alt="Avyagraha" class="hero-logo"></a>
 <div><div class="kicker">{S.PROGRAMME}</div><h1>Quiz: quantum machine learning, quantum neural networks and HHL</h1></div></div>
 <p class="lead">{n} simple-to-medium questions on the ideas of the session and on the real results of the five notebooks. Choose an answer to
 see at once whether it is right and why. Your answers stay in this browser only.</p>
 <div class="person">{S.AUTHOR}<small>{S.ROLE}, {S.FIRM} · <a href="{S.SITE}" target="_blank" rel="noopener">www.aviqlabs.com</a></small></div>
</div></header>
<div class="wrap" id="quiz">{style}
<div class="qz-tabs">{tabs}</div>
<div class="qz-tools"><label>Your name (optional, for the printout): <input type="text" id="qz-name" maxlength="60"></label>
<label><input type="checkbox" id="qz-shuffle"> Shuffle questions and options</label>
<button class="btn ghost" type="button" id="qz-reset">Start again</button>
<button class="btn ghost" type="button" id="qz-key">Trainer: show answer key</button></div>
<div id="qz-sticky"><span id="qz-progress"></span><div id="qz-bar"><div id="qz-bar-fill"></div></div><span id="qz-score"></span></div>
<div id="qz-list"></div>
<div id="qz-result" hidden></div>
</div>'''
    out = page_shell("Quiz · QML, QNN and HHL · GHRCE · Avyagraha", "Multiple-choice quiz with instant feedback on quantum machine learning, quantum neural networks and HHL.",
                     side, body, "", '<script src="assets/quiz_data.js"></script>\n<script src="assets/quiz.js"></script>\n')
    (ROOT / "docs" / "quiz.html").write_text(out, encoding="utf-8")
    print(f"docs/quiz.html: {n} questions")
