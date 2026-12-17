/* QML, QNN and HHL session: interactive flowcharts (theory and notebooks).
   Numbers come from the executed notebooks via window.QNN_DATA (docs/assets/qnn_data.js, written by scripts/qnn_page.py). */
(function () {
  const N = (id, x, y, label, kind, detail, sub, w, h) => ({ id, x, y, label, kind, detail, sub, w, h });
  const E = (from, to, label, extra) => Object.assign({ from, to, label }, extra || {});
  const S = (on, text) => ({ on, text });
  const D = window.QNN_DATA || {};
  const K = (nb, name) => { const r = (D[nb] || {}); return name in r ? r[name] : "…"; };
  const F = {};

  // ------------------------------------------------------------------ the session at a glance
  F.roadmap = {
    title: "The session: from the promise of quantum machine learning to a hybrid network for molecules", w: 980, h: 330,
    nodes: [
      N("intro", 90, 80, "Introduction", "data", "Qubits, superposition, measurement, entanglement: the vocabulary for the rest of the session. Notebook 1, sections 1–2.", "qubits, gates, shots", 140),
      N("why", 265, 80, "Why QML", "process", "Huge state spaces, quantum data, linear-algebra speed-ups, and the fine print: loading, readout, noise, dequantisation.", "promise and limits", 130),
      N("models", 440, 80, "Quantum ML algorithms", "model", "Quantum versions of ML building blocks: HHL for linear systems, quantum PCA, quantum SVM and kernels, Grover-type search. Notebook 1 runs HHL.", "HHL, qPCA, QSVM", 160),
      N("var", 640, 80, "Variational QML", "ai", "Parameterised circuits trained by a classical optimiser: the NISQ way. Parameter-shift gradients, shot noise, barren plateaus. Notebook 2.", "circuit + optimiser", 150),
      N("qnn", 840, 80, "Quantum neural networks", "ai", "Layers of encoding and trainable rotations; data re-uploading gives the non-linearity. Notebook 2.", "layers, re-uploading", 150),
      N("sq", 840, 245, "Single-qubit NN", "process", "One qubit, many uploads: a Fourier series. Notebook 3 fits Nagpur's temperature year.", "regression", 140),
      N("sqc", 600, 245, "Single-qubit classifier", "process", "U3(w·x + b) layers; fidelity with |1⟩ is the class probability. Notebook 4: circle and rice vs jute.", "classification", 160),
      N("hyb", 360, 245, "Hybrid NN for molecules", "output", "A classical network predicts the circuit angle from the bond length; VQE energies train it. Notebook 5: H₂.", "VQE + neural network", 170),
      N("sum", 120, 245, "Summary", "warn", "What works today (small hybrid models, chemistry), what does not yet (HHL-type speed-ups on real data), and how to judge claims.", "honest scoreboard", 130),
    ],
    edges: [E("intro", "why"), E("why", "models"), E("models", "var"), E("var", "qnn"), E("qnn", "sq"), E("sq", "sqc"), E("sqc", "hyb"), E("hyb", "sum")],
    steps: [S(["intro"], "Start with the language of qubits and measurement."), S(["intro", "why"], "Ask why anyone would use them for machine learning."),
      S(["why", "models"], "Meet the first wave: quantum algorithms for linear algebra, with HHL as the star."),
      S(["models", "var"], "Then the second wave, built for today's noisy machines: variational circuits."),
      S(["var", "qnn"], "Arrange variational circuits in layers and you have a quantum neural network."),
      S(["qnn", "sq"], "Shrink it to one qubit to see exactly what it computes."), S(["sq", "sqc"], "Use the same qubit to classify."),
      S(["sqc", "hyb"], "Combine a classical network with a quantum circuit for chemistry."), S(["hyb", "sum"], "Close with an honest summary.")],
  };

  // ------------------------------------------------------------------ HHL
  F.hhl = {
    title: "HHL: dividing by eigenvalues inside the amplitudes", w: 980, h: 340,
    nodes: [
      N("load", 85, 90, "Load |b⟩", "data", "Write the right-hand side b as a normalised quantum state. For the fertiliser plan b = (100, 50) kg becomes one RY rotation. For big b this loading step alone can cost as much as the classical solve.", "state preparation", 130),
      N("qpe", 270, 90, "Phase estimation", "process", "Hadamards on a clock register, controlled e^{iAt·2^k}, inverse QFT: each eigenvalue λⱼ of A is written into the clock as an n-bit number. More clock qubits, finer eigenvalues.", "clock ← λⱼ", 150),
      N("rot", 465, 90, "Rotate ancilla", "ai", "An extra qubit is rotated so that its |1⟩ amplitude is C/λⱼ. This is where the division by the eigenvalue happens.", "amplitude C/λⱼ", 140),
      N("unc", 650, 90, "Uncompute", "process", "Run phase estimation backwards so the clock returns to |0…0⟩ and does not stay entangled with the answer.", "inverse QPE", 130),
      N("ps", 840, 90, "Post-select", "decision", "Measure the ancilla. Only when it reads 1 does the b register hold |x⟩ ∝ A⁻¹b. Notebook 1: success probability " + K("1", "p5") + " with 5 clock qubits, so most runs are thrown away.", "", 140, 76),
      N("x", 840, 255, "|x⟩, not x", "output", "The answer is a quantum state. Reading its numbers needs many repeated runs: Notebook 1 estimates about " + K("1", "runs_needed") + " runs for 10,000 useful shots.", "a state", 130),
      N("fine", 560, 255, "The fine print", "warn", "Speed-up needs sparse, well-conditioned A, fast loading of b and only a summary of x (Aaronson 2015). Tang (2019) and others found classical algorithms that match several QML speed-ups.", "conditions", 150),
      N("check", 290, 255, "Check vs classical", "model", "Fertiliser plan: " + K("1", "dap") + " kg DAP and " + K("1", "urea") + " kg urea per ha. HHL fidelity " + K("1", "fid2") + " with 2 clock qubits, above 0.9999 from 6. Qiskit agrees with the NumPy version to " + K("1", "qiskit_diff") + ".", "np.linalg.solve", 150),
    ],
    edges: [E("load", "qpe"), E("qpe", "rot"), E("rot", "unc"), E("unc", "ps"), E("ps", "x", "anc = 1"), E("ps", "load", "anc = 0: repeat", { dashed: true, via: [[840, 30], [85, 30]] }),
      E("x", "fine"), E("fine", "check")],
    steps: [S(["load"], "Encode b as a quantum state."), S(["load", "qpe"], "Phase estimation writes every eigenvalue of A into the clock register."),
      S(["qpe", "rot"], "The controlled rotation puts C/λ into the ancilla's amplitude: the division."),
      S(["rot", "unc"], "Undo the phase estimation so only the answer remains."),
      S(["unc", "ps"], "Measure the ancilla; keep the run only if it reads 1."), S(["ps", "x"], "The b register now holds |x⟩ ∝ A⁻¹b."),
      S(["x", "fine"], "Read the fine print before claiming a speed-up."), S(["fine", "check"], "Always check against the classical solution.")],
  };

  // ------------------------------------------------------------------ the variational loop
  F.vqa = {
    title: "The variational loop: a quantum circuit evaluates, a classical optimiser learns", w: 980, h: 330,
    nodes: [
      N("x", 80, 100, "Data x", "data", "Two features per point (the two moons), scaled to angles in [0, π].", "features → angles", 120),
      N("enc", 235, 100, "Encode", "process", "RY(x_k) on qubit k, repeated in every layer (data re-uploading).", "RY(x)", 110),
      N("u", 400, 100, "Trainable U(θ)", "ai", "RY(θ) rotations and a CNOT that entangles the qubits. 4 parameters per layer; Notebook 2 trains 1 to 4 layers.", "rotations + CNOT", 150),
      N("m", 575, 100, "Measure ⟨Z⟩", "model", "Expectation of Z on qubit 0; class-1 probability p = (1 − ⟨Z⟩)/2. On hardware estimated from shots: SD " + K("2", "sd100") + " with 100 shots.", "p = (1 − ⟨Z⟩)/2", 140),
      N("loss", 760, 100, "Cost", "process", "Mean squared error between p and the label, averaged over the training points. Computed classically.", "mean (p − y)²", 120),
      N("g", 760, 255, "Parameter shift", "process", "∂f/∂θ = [f(θ+π/2) − f(θ−π/2)]/2: two extra circuit runs per parameter. Matched finite differences to " + K("2", "shift_err") + ".", "2 runs per θ", 150),
      N("opt", 480, 255, "Optimiser", "decision", "Adam updates θ; the loop repeats 150 times.", "", 140, 72),
      N("res", 190, 255, "Result", "warn", "Test accuracy: QNN 1 layer " + K("2", "acc1") + ", 4 layers " + K("2", "acc4") + "; logistic regression " + K("2", "acc_lr") + ", SVM " + K("2", "acc_svm") + ".", "honest comparison", 150),
    ],
    edges: [E("x", "enc"), E("enc", "u"), E("u", "m"), E("m", "loss"), E("loss", "g"), E("g", "opt"), E("opt", "u", "new θ", { via: [[480, 178], [400, 178]] }), E("opt", "res", "done", { dashed: true })],
    steps: [S(["x", "enc"], "Turn data into rotation angles."), S(["enc", "u"], "Apply the trainable circuit."), S(["u", "m"], "Measure."),
      S(["m", "loss"], "Compare with the labels."), S(["loss", "g"], "Get exact gradients with the parameter-shift rule."),
      S(["g", "opt", "u"], "Update θ and run the circuit again."), S(["opt", "res"], "Stop and compare honestly with classical models.")],
  };

  // ------------------------------------------------------------------ the single-qubit network
  F.reupload = {
    title: "A single-qubit neural network: W₀, then L times (upload x, rotate)", w: 980, h: 300,
    nodes: [
      N("z", 70, 95, "|0⟩", "data", "One qubit, starting at the north pole of the Bloch sphere.", "", 80),
      N("w0", 200, 95, "W₀", "ai", "A general rotation RZ·RY·RZ with 3 trainable angles.", "3 angles", 90),
      N("s1", 330, 95, "S(x) = RZ(x)", "process", "Upload the input: day of year as an angle x = 2π(day − 1)/365. Adds the frequencies ±1/2 to the amplitudes.", "upload 1", 130),
      N("w1", 470, 95, "W₁", "ai", "Trainable rotation after the first upload.", "3 angles", 90),
      N("dots", 600, 95, "… L times", "process", "Repeat upload + rotation. L uploads → frequencies 0…L in the output: a Fourier series of degree L (Schuld, Sweke and Meyer 2021).", "", 110),
      N("m", 745, 95, "⟨Z⟩", "model", "The output f(x) in [−1, 1], rescaled to °C.", "f(x)", 90),
      N("fit", 885, 95, "Fit", "output", "Nagpur Tmax RMSE: " + K("3", "q1") + " °C (L = 1), " + K("3", "q2") + " °C (L = 2), " + K("3", "q4") + " °C (L = 4).", "RMSE", 100),
      N("four", 600, 235, "Same as Fourier", "warn", "The best classical Fourier series of the same degree: " + K("3", "f1") + ", " + K("3", "f2") + ", " + K("3", "f4") + " °C. The qubit matches it but cannot beat it.", "degree L", 150),
    ],
    edges: [E("z", "w0"), E("w0", "s1"), E("s1", "w1"), E("w1", "dots"), E("dots", "m"), E("m", "fit"), E("dots", "four", "", { dashed: true }), E("four", "fit", "", { dashed: true, via: [[885, 235]] })],
    steps: [S(["z", "w0"], "Rotate the starting state."), S(["w0", "s1"], "Upload the data as a rotation about Z."), S(["s1", "w1"], "Rotate again with trainable angles."),
      S(["w1", "dots"], "Repeat: each upload adds one frequency."), S(["dots", "m"], "Measure ⟨Z⟩."), S(["m", "fit"], "Compare with the data."),
      S(["dots", "four", "fit"], "And with the classical Fourier series it secretly is.")],
  };

  // ------------------------------------------------------------------ the single-qubit classifier
  F.classify = {
    title: "Single-qubit classifier: features in, layers of U3(w·x + b), fidelity out", w: 980, h: 300,
    nodes: [
      N("x", 80, 95, "Features x", "data", "Up to 3 numbers per layer: here temperature, humidity and rainfall, standardised (or the two coordinates of the circle test).", "≤ 3 per layer", 120),
      N("l1", 240, 95, "U3(w₁·x + b₁)", "ai", "Weights scale the features, biases shift them, like a neuron's pre-activation. Alone, one layer can use only the first feature.", "layer 1", 130),
      N("l2", 410, 95, "U3(w₂·x + b₂)", "ai", "Uploading the data again lets the rotations combine features non-linearly.", "layer 2", 130),
      N("lL", 580, 95, "… layer L", "ai", "Each layer adds 6 parameters (3 weights, 3 biases).", "6 L parameters", 120),
      N("p", 750, 95, "p = |⟨1|ψ⟩|²", "model", "Fidelity with |1⟩ = probability of class 1. Trained with cross-entropy; gradients by parameter shift (bias) and chain rule (weight).", "class probability", 140),
      N("d", 890, 95, "p > 0.5 ?", "decision", "Class 1 (jute, or inside the circle) if p > 0.5.", "", 100, 70),
      N("res", 600, 240, "Results", "warn", "Circle: " + K("4", "c1") + " (L = 1), " + K("4", "c6") + " (L = 6), SVM " + K("4", "csvm") + ". Rice vs jute: qubit " + K("4", "r4") + " (L = 4), logistic regression " + K("4", "rlr") + ", SVM " + K("4", "rsvm") + ".", "honest", 170),
    ],
    edges: [E("x", "l1"), E("l1", "l2"), E("l2", "lL"), E("lL", "p"), E("p", "d"), E("d", "res", "", { dashed: true, via: [[890, 240]] })],
    steps: [S(["x", "l1"], "Feed the features into the first rotation."), S(["l1", "l2"], "Feed them again."), S(["l2", "lL"], "And again, L times."),
      S(["lL", "p"], "Read the probability of class 1."), S(["p", "d"], "Decide."), S(["d", "res"], "Compare with classical classifiers.")],
  };

  // ------------------------------------------------------------------ the hybrid network for molecules
  F.hybrid = {
    title: "Hybrid quantum-classical network: θ = NN(R), energy from the circuit", w: 980, h: 330,
    nodes: [
      N("r", 80, 100, "Bond length R", "data", "The geometry of H₂ in ångström; 9 training values from 0.5 to 2.1 Å.", "input", 120),
      N("nn", 250, 100, "Classical network", "process", "6 tanh units, 19 weights, on an ordinary computer: outputs the circuit angle θ(R).", "θ = NN(R)", 140),
      N("c", 430, 100, "Circuit |ψ(θ)⟩", "ai", "Hartree–Fock |1100⟩ plus one double-excitation gate G(θ): cos(θ/2)|1100⟩ − sin(θ/2)|0011⟩.", "4 qubits", 140),
      N("h", 610, 100, "Measure ⟨H(R)⟩", "model", "Energy as a sum of 15 Pauli-string expectations; on hardware each is estimated from shots.", "15 Pauli terms", 140),
      N("loss", 800, 100, "Loss", "process", "Mean energy over the training bond lengths (the variational principle: lower is better).", "mean E", 110),
      N("ps", 800, 255, "∂E/∂θ by shift", "process", "Parameter-shift rule on the quantum side.", "quantum gradient", 130),
      N("bp", 520, 255, "× ∂θ/∂w (backprop)", "decision", "Chain rule through the classical network; Adam updates the 19 weights.", "", 170, 74),
      N("res", 220, 255, "Whole curve", "output", "Largest error on 15 unseen bond lengths: " + K("5", "max_unseen") + " mHa; " + K("5", "n_within") + " of 24 within chemical accuracy (1.6 mHa). Hartree–Fock error at 2.5 Å: " + K("5", "hf_far") + " mHa.", "energy vs R", 150),
    ],
    edges: [E("r", "nn"), E("nn", "c", "θ"), E("c", "h"), E("h", "loss"), E("loss", "ps"), E("ps", "bp"), E("bp", "nn", "new weights", { via: [[520, 180], [250, 180]] }), E("bp", "res", "done", { dashed: true })],
    steps: [S(["r", "nn"], "A classical network reads the bond length."), S(["nn", "c"], "It outputs the angle of the quantum circuit."),
      S(["c", "h"], "The circuit prepares the trial state and its energy is measured."), S(["h", "loss"], "Average over the training bond lengths."),
      S(["loss", "ps"], "Quantum gradient: parameter shift."), S(["ps", "bp", "nn"], "Classical gradient: back-propagation; update the weights."),
      S(["bp", "res"], "One trained network gives the whole energy curve.")],
  };

  window.AVIQ_FLOWS = Object.assign(window.AVIQ_FLOWS || {}, F);
})();
