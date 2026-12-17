# Quantum Machine Learning: QML, Quantum Neural Networks and HHL

**क्वांटम मशीन लर्निंग: क्वांटम न्यूरल नेटवर्क और HHL एल्गोरिद्म**

Theory notes and hands-on notebooks for a session at the AICTE-VAANI workshop **"Quantum India: Next-Generation Technologies for a Smart Future"**,
Dept. of Information Technology, G H Raisoni College of Engineering, Nagpur, December 2026.

**Dr. Avinash Gopa** · Founder, CEO & Research Scientist · **Avyagraha Research and Analytics LLP** · [www.aviqlabs.com](https://www.aviqlabs.com)

**Course website:** https://avinashgopa.github.io/qml-qnn-hhl/ · **Theory notes (PDF):** [docs/assets/QML_QNN_HHL_Theory_Notes.pdf](docs/assets/QML_QNN_HHL_Theory_Notes.pdf)

## The ten topics

| No. | Topic | Notebook |
|---|---|---|
| 1 | Session on QML, QNN, HHL | – |
| 2 | Introduction | NB1 |
| 3 | Why QML | NB1 |
| 4 | Quantum models of ML algorithms (HHL step by step, qPCA, QSVM, kernels) | NB1 |
| 5 | Variational quantum machine learning | NB2 |
| 6 | Building neural networks in quantum model | NB2 |
| 7 | A single-qubit neural network | NB3 |
| 8 | A single-qubit neural network for classification | NB4 |
| 9 | Hybrid quantum-classical neural network for molecular energy problem | NB5 |
| 10 | Summary | all |

## Notebooks (`notebooks/`, open in Google Colab)

| Notebook | What it does |
|---|---|
| [NB1](https://colab.research.google.com/github/AvinashGopa/qml-qnn-hhl/blob/main/notebooks/NB1_Qubits_to_HHL_STUDENT.ipynb) | A state-vector simulator in NumPy; Bell state; the memory wall; **HHL step by step** on a fertiliser-blend equation (DAP + urea), checked against Qiskit |
| [NB2](https://colab.research.google.com/github/AvinashGopa/qml-qnn-hhl/blob/main/notebooks/NB2_Variational_QNN_STUDENT.ipynb) | A 2-qubit **quantum neural network**: parameter-shift gradients, training, comparison with classical models, shot noise, barren plateaus; PennyLane check |
| [NB3](https://colab.research.google.com/github/AvinashGopa/qml-qnn-hhl/blob/main/notebooks/NB3_Single_Qubit_Neural_Network_STUDENT.ipynb) | A **single-qubit neural network** (data re-uploading) fits Nagpur's seasonal maximum temperature; it equals a Fourier series of the same degree |
| [NB4](https://colab.research.google.com/github/AvinashGopa/qml-qnn-hhl/blob/main/notebooks/NB4_Single_Qubit_Classifier_STUDENT.ipynb) | A **single-qubit classifier**: the circle test and rice vs jute from weather, against logistic regression, SVM and random forest |
| [NB5](https://colab.research.google.com/github/AvinashGopa/qml-qnn-hhl/blob/main/notebooks/NB5_Hybrid_QNN_Molecular_Energy_STUDENT.ipynb) | **Hybrid quantum-classical neural network** for the energy of H₂: VQE, then a classical network that predicts the circuit angle from the bond length |

Each comes as `_STUDENT` (exercises blank, `____`) and `_INSTRUCTOR` (solutions, all outputs saved). NumPy cells also run in the browser on the website.

## Honesty notes
- All quantum circuits are **simulated** without noise.
- The fertiliser target (100 kg N, 50 kg P₂O₅ per hectare) is illustrative; classical solvers are far faster for such problems.
- Where classical models do better, the notes and notebooks say so. Every number in the notes and on the pages is read from the executed notebooks.

## Rebuild
```bash
PY=python   # numpy, pandas, scipy, scikit-learn, matplotlib, qiskit, pennylane, nbconvert, mistune, pygments; pandoc + tectonic for the PDF
$PY scripts/make_data.py                 # H2 Hamiltonians (PennyLane) and Nagpur seasonal Tmax
$PY common/nbbuild.py qnn                # execute the five notebooks (STUDENT + INSTRUCTOR), save results/qnn_nb*_keys.json
$PY scripts/extract_figs.py              # notebook figures for the notes
$PY scripts/build_notes.py               # notes/notes.md -> web theory section + PDF
$PY common/sitebuild.py qnn hub quiz     # docs/session.html, docs/index.html, docs/quiz.html
$PY common/test_page.py session.html     # headless-browser test (playwright)
```

## Data and credits
- NASA POWER daily weather for Nagpur (NASA Langley Research Center), 2001–2025.
- Crop Recommendation dataset (Ingle 2020, Kaggle; public).
- H₂ Hamiltonians computed with PennyLane quantum chemistry (STO-3G).
- Course text, code and graphics: Avyagraha Research and Analytics LLP. In-browser Python: Pyodide; maths: KaTeX.
