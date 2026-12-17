window.QUIZ = {
 "sets": {
  "theory": {
   "title": "Ideas: qubits, why QML, HHL, variational circuits, QNNs",
   "page": "session.html",
   "questions": [
    {
     "q": "A qubit is in the state 0.6|0⟩ + 0.8|1⟩. What is the probability of measuring 1?",
     "options": [
      "0.8",
      "0.64",
      "0.36",
      "0.2"
     ],
     "answer": 1,
     "explain": "The Born rule: P(1) = |0.8|² = 0.64, and P(0) = 0.36; they add up to 1.",
     "level": "concept"
    },
    {
     "q": "What does a Hadamard followed by a CNOT do to |00⟩?",
     "options": [
      "It gives |11⟩",
      "It gives the Bell state (|00⟩ + |11⟩)/√2, an entangled state",
      "Nothing",
      "It gives (|01⟩ + |10⟩)/√2 with no entanglement"
     ],
     "answer": 1,
     "explain": "The Hadamard makes a superposition on qubit 0 and the CNOT copies it into qubit 1. Notebook 1 measured only 00 (502) and 11 (498).",
     "level": "concept"
    },
    {
     "q": "Why do people say n qubits are 'big'?",
     "options": [
      "Each qubit stores a 64-bit number",
      "Their state has 2<sup>n</sup> amplitudes; 50 qubits ≈ 18 petabytes of classical memory",
      "They run at higher clock speeds",
      "Measurement returns 2<sup>n</sup> numbers at once"
     ],
     "answer": 1,
     "explain": "The state vector doubles with every qubit. But a measurement returns only n bits, which is why size alone does not give speed.",
     "level": "concept"
    },
    {
     "q": "Which statement about measurement is correct?",
     "options": [
      "It reveals all amplitudes",
      "It returns one random outcome; estimating a probability needs many shots",
      "It never changes the state",
      "Its error does not depend on the number of shots"
     ],
     "answer": 1,
     "explain": "Each shot is one sample. The standard error falls as 1/√shots: 100× more shots for 10× more precision.",
     "level": "concept"
    },
    {
     "q": "What does the HHL algorithm output?",
     "options": [
      "The vector x printed as numbers",
      "A quantum state |x⟩ proportional to A⁻¹|b⟩",
      "The eigenvalues of A",
      "The determinant of A"
     ],
     "answer": 1,
     "explain": "HHL prepares |x⟩. Reading all of x needs many repeated runs, which can erase the speed-up.",
     "level": "concept"
    },
    {
     "q": "In HHL, which step divides by the eigenvalues?",
     "options": [
      "Loading |b⟩",
      "The Hadamards on the clock",
      "The controlled rotation of the ancilla, giving amplitude C/λ",
      "The final measurement of the b register"
     ],
     "answer": 2,
     "explain": "Phase estimation writes λ into the clock; the ancilla rotation conditioned on the clock puts C/λ into an amplitude.",
     "level": "concept"
    },
    {
     "q": "Which of these is NOT a condition for HHL's exponential speed-up?",
     "options": [
      "A is sparse and well conditioned",
      "|b⟩ can be loaded quickly",
      "Only a summary of x is needed",
      "A must be a 2 × 2 matrix"
     ],
     "answer": 3,
     "explain": "The speed-up is about large N. Aaronson (2015), 'Read the fine print', lists the real conditions: loading, sparsity, conditioning, readout.",
     "level": "concept"
    },
    {
     "q": "What is 'dequantisation' (Tang 2019)?",
     "options": [
      "Turning a qubit into a bit by measuring it",
      "A classical algorithm that matches a claimed quantum speed-up given similar data access",
      "Removing noise from a quantum computer",
      "Compiling a circuit into CNOTs"
     ],
     "answer": 1,
     "explain": "Tang found a quantum-inspired classical algorithm for recommendation systems; several QML speed-ups were later dequantised.",
     "level": "concept"
    },
    {
     "q": "In a variational quantum algorithm, what runs on the classical computer?",
     "options": [
      "The encoding circuit",
      "The entangling gates",
      "The cost function and the optimiser that updates θ",
      "The measurement"
     ],
     "answer": 2,
     "explain": "The quantum computer evaluates the circuit; an ordinary computer computes the cost and chooses the next angles.",
     "level": "concept"
    },
    {
     "q": "The parameter-shift rule for a rotation gate says ∂f/∂θ equals:",
     "options": [
      "f(θ + π/2) − f(θ − π/2) divided by 2",
      "f(θ + ε) − f(θ) divided by ε for a tiny ε",
      "f(π/2) · f(−π/2)",
      "zero at every θ"
     ],
     "answer": 0,
     "explain": "It is exact, with large shifts that survive noise. Notebook 2 matched finite differences to 3e-10.",
     "level": "concept"
    },
    {
     "q": "What is a barren plateau?",
     "options": [
      "A circuit with no gates",
      "A cost landscape whose gradients become exponentially small as qubits are added, so training stalls",
      "A classical dataset with no labels",
      "A noise-free region of a chip"
     ],
     "answer": 1,
     "explain": "McClean et al. (2018). In Notebook 2 the gradient variance fell from 0.212 at 2 qubits to 0.0056 at 10.",
     "level": "concept"
    },
    {
     "q": "Where does a quantum neural network get its non-linearity in the data?",
     "options": [
      "From a ReLU gate",
      "From encoding the data as rotation angles (sines and cosines), re-uploading, and measurement",
      "From the CNOT gate alone",
      "It has none: QNNs are linear in the data"
     ],
     "answer": 1,
     "explain": "The evolution is linear in the state, but rotations by data angles and repeated uploads make the output a Fourier series in the data.",
     "level": "concept"
    }
   ]
  },
  "practice": {
   "title": "Notebooks: single-qubit networks, classifier, hybrid network and the results",
   "page": "session.html",
   "questions": [
    {
     "q": "Notebook 1: how much DAP and urea give 100 kg N and 50 kg P₂O₅ per hectare?",
     "options": [
      "108.7 kg DAP and 174.9 kg urea",
      "100 kg DAP and 50 kg urea",
      "50 kg DAP and 100 kg urea",
      "217 kg urea only"
     ],
     "answer": 0,
     "explain": "From 0.46·DAP = 50 (P₂O₅) and 0.18·DAP + 0.46·urea = 100 (N).",
     "level": "practical"
    },
    {
     "q": "Notebook 1: what happened to HHL's success probability as clock qubits were added?",
     "options": [
      "It rose to 1",
      "It fell, from 0.975 at 2 clock qubits to 0.00006 at 9",
      "It stayed at 0.5",
      "It is always exactly 1 in a simulator"
     ],
     "answer": 1,
     "explain": "More clock qubits represent smaller eigenvalues, so C must be smaller and the ancilla reads 1 less often.",
     "level": "practical"
    },
    {
     "q": "Notebook 2: how did the 4-layer, 2-qubit QNN compare on the two-moons test set?",
     "options": [
      "QNN 0.967, SVM 0.967: it matched the SVM but did not beat it",
      "It beat every classical model by 10 points",
      "It could not learn at all",
      "It needed no circuit runs"
     ],
     "answer": 0,
     "explain": "Small QNNs can match small classical models on small data; they have no proven advantage there.",
     "level": "practical"
    },
    {
     "q": "Notebook 2: with 100 shots, ⟨Z⟩ estimates wobbled by about 0.017. With 10,000 shots?",
     "options": [
      "About 0.0017",
      "About 0.017 (no change)",
      "About 0.0000017",
      "Exactly zero"
     ],
     "answer": 0,
     "explain": "100 times more shots → 10 times smaller error (1/√shots).",
     "level": "practical"
    },
    {
     "q": "A single-qubit model uploads R<sub>z</sub>(x) L times. Its output is:",
     "options": [
      "A polynomial of degree 2<sup>L</sup>",
      "A Fourier series with frequencies 0 … L",
      "Always a straight line",
      "A random function"
     ],
     "answer": 1,
     "explain": "Each upload adds e<sup>±ix/2</sup> factors; Schuld, Sweke and Meyer (2021) showed the model is a degree-L Fourier series.",
     "level": "concept"
    },
    {
     "q": "Notebook 3: on Nagpur's seasonal maximum temperature, how did the single qubit with 4 uploads compare with a classical Fourier series of degree 4?",
     "options": [
      "Both 0.58 °C: the qubit equals, but cannot beat, the Fourier fit",
      "The qubit was ten times better",
      "The qubit could not fit the monsoon dip at all",
      "The Fourier series failed"
     ],
     "answer": 0,
     "explain": "The re-uploading qubit is a trainable Fourier series, so the best classical fit of the same degree is its ceiling.",
     "level": "practical"
    },
    {
     "q": "Notebook 3: why did one upload (L = 1) miss the monsoon dip?",
     "options": [
      "It had too few data points",
      "It can only draw one annual wave (frequency 1)",
      "RZ cannot encode days",
      "Training diverged"
     ],
     "answer": 1,
     "explain": "L = 1 gives only the annual harmonic: RMSE 2.55 °C. Two uploads add the half-year harmonic: 1.04 °C.",
     "level": "practical"
    },
    {
     "q": "Why can a ONE-layer single-qubit classifier starting from |0⟩ use only the first feature?",
     "options": [
      "U3 ignores all inputs",
      "Starting from |0⟩, the phases φ and λ of U3 do not change the measurement probabilities; only θ (feature 1) does",
      "The second feature is always zero",
      "Measurement removes features"
     ],
     "answer": 1,
     "explain": "p₁ = sin²(θ/2). On the circle test one layer scored 0.36; six layers 0.89.",
     "level": "concept"
    },
    {
     "q": "Notebook 4: rice vs jute from temperature, humidity and rainfall. Which is true?",
     "options": [
      "The 4-layer single qubit (0.837) was below logistic regression (0.917) and SVM (0.940)",
      "The single qubit beat all classical models",
      "No model beat guessing",
      "Random forest scored 0.5"
     ],
     "answer": 0,
     "explain": "One qubit learns a real crop decision, but classical classifiers do it better and cheaper.",
     "level": "practical"
    },
    {
     "q": "In the hybrid network for H₂, what does the classical neural network output?",
     "options": [
      "The energy",
      "The bond length",
      "The angle θ of the quantum circuit for a given bond length",
      "The Pauli coefficients"
     ],
     "answer": 2,
     "explain": "θ = NN(R); the circuit then gives the energy, and gradients flow back by parameter shift × back-propagation (meta-VQE idea).",
     "level": "concept"
    },
    {
     "q": "Notebook 5: how well did the hybrid network do on bond lengths it never saw?",
     "options": [
      "Largest error 0.035 mHa, within chemical accuracy (1.6 mHa)",
      "Errors of about 233 mHa",
      "It only worked on training points",
      "It needed one VQE per bond length"
     ],
     "answer": 0,
     "explain": "Trained on 9 bond lengths, it gave all 24 within chemical accuracy. Hartree–Fock is off by 233 mHa at 2.5 Å.",
     "level": "practical"
    },
    {
     "q": "Why is chemistry often named as the first place for useful quantum advantage?",
     "options": [
      "Molecules are classical objects",
      "Molecular electrons are quantum; strongly correlated systems such as the nitrogenase cofactor FeMoco are hard for exact classical methods",
      "Chemistry data sets are small",
      "Chemists prefer quantum computers"
     ],
     "answer": 1,
     "explain": "Reiher et al. (2017) estimated that a fault-tolerant machine with about a hundred logical qubits could study FeMoco's reaction mechanism.",
     "level": "concept"
    }
   ]
  }
 }
};
