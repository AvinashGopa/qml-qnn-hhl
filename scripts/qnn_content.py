"""Session on QML, QNN and HHL: practical notebooks (Part B of session.html).

NB1  From qubits to HHL: a quantum linear-system solver for a fertiliser blend      (topics 2-4)
NB2  Variational quantum machine learning: building a quantum neural network         (topics 5-6)
NB3  A single-qubit neural network learns Nagpur's seasonal temperature              (topic 7)
NB4  A single-qubit neural network for classification                                (topic 8)
NB5  Hybrid quantum-classical neural network for the energy of H2                    (topic 9)

Every NumPy cell runs in the browser (Pyodide) and in Colab; cells marked HEAVY need Qiskit or PennyLane
(Colab installs them in the first cell).
"""
from shared import C, COLAB, FLOW, HEAVY, I, M, SETUP, TEACH, X

META = {"ho": "qnn", "label": "QML · QNN · HHL", "title": "Quantum machine learning, quantum neural networks and HHL",
        "page": "session.html",
        "data_note": "a fertiliser blend worked by hand (DAP 18-46-0 and urea 46-0-0; an illustrative target of 100 kg N and "
                     "50 kg P2O5 per hectare); `nagpur_tmax_seasonal.csv`: mean daily maximum temperature at Nagpur for each day "
                     "of the year, 2001-2025 (NASA POWER); `Crop_recommendation.csv` (Ingle 2020, Kaggle, public); "
                     "`h2_hamiltonians.json`: qubit Hamiltonians of H2 at 24 bond lengths, computed with PennyLane quantum "
                     "chemistry (STO-3G basis). Every quantum circuit here is **simulated** on a classical computer, without noise."}

NOTEBOOKS, KEYS, CHECKS = {}, {}, {}

PIP_QISKIT = COLAB("!pip -q install qiskit")
PIP_PL = COLAB("!pip -q install pennylane")

# ======================================================================================================== NB1
NOTEBOOKS["1"] = dict(
    file="NB1_Qubits_to_HHL", title="From qubits to HHL: solving a fertiliser-blend equation with a quantum algorithm",
    parts="≈ 30 min · state vectors, measurement, the memory wall, HHL step by step, Qiskit",
    intro="""
An agronomist wants **100 kg of nitrogen (N) and 50 kg of phosphate (P₂O₅) per hectare** and has two bags in the store:
**DAP** (18 % N, 46 % P₂O₅) and **urea** (46 % N). How many kilograms of each? That is two linear equations, A·x = b.
A school student solves it in a minute; the **HHL algorithm** (Harrow, Hassidim and Lloyd 2009) solves it on a quantum
computer, and is the reason people first said quantum computers could speed up machine learning. We build a tiny quantum
simulator in NumPy, run HHL on this 2 × 2 problem step by step, check it against Qiskit, and read the fine print.
""",
    cells=[
        SETUP("\nfrom scipy.linalg import expm"),
        M("## 1 · A qubit is a vector of two complex numbers"),
        M("""
A qubit (क्यूबिट) is a unit vector |ψ⟩ = α|0⟩ + β|1⟩. Measurement (मापन) gives 0 with probability |α|² and 1 with
probability |β|² (the Born rule). Gates are 2 × 2 unitary matrices. n qubits need a vector of **2ⁿ** amplitudes (आयाम),
and we store it as an array of shape (2, 2, …, 2) so that a gate on qubit q is a matrix product along axis q.
"""),
        C('''
def apply(state, U, qubits):
    """Apply a gate U (2^k x 2^k) to the listed qubits of a state of shape (2,)*n. Qubit 0 is the leftmost bit."""
    k = len(qubits)
    U = np.asarray(U).reshape((2,) * 2 * k)
    state = np.tensordot(U, state, axes=(list(range(k, 2 * k)), qubits))
    return np.moveaxis(state, list(range(k)), qubits)

def controlled(state, U, control, targets):
    """Apply U to the target qubits only in the part of the state where the control qubit is 1."""
    out = state.copy()
    idx = [slice(None)] * state.ndim
    idx[control] = 1
    shifted = [t - (t > control) for t in targets]          # axes move once the control axis is sliced away
    out[tuple(idx)] = apply(state[tuple(idx)], U, shifted)
    return out

def probabilities(state):
    return np.abs(state.ravel()) ** 2

H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)               # Hadamard
X_gate = np.array([[0, 1], [1, 0]])
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])

# Superposition and entanglement in three lines: H on qubit 0, then CNOT -> the Bell state (|00> + |11>)/sqrt(2)
bell = np.zeros((2, 2), complex); bell[0, 0] = 1
bell = apply(bell, H, [0])
bell = apply(bell, CNOT, [0, 1])
p_bell = probabilities(bell)
print("P(00), P(01), P(10), P(11) =", p_bell.round(3))
'''),
        C('''
# Measurement is sampling: 1000 shots of the Bell state
rng = np.random.default_rng(7)
shots = rng.choice(4, size=1000, p=p_bell)
counts = {format(k, "02b"): int(np.sum(shots == k)) for k in range(4)}
print("counts from 1000 shots:", counts)
'''),
        I("""
The two qubits always agree: only 00 and 11 appear (here {{n00}} and {{n11}} times out of 1000). Neither qubit has a value of
its own before measurement, but their results are perfectly correlated. That is **entanglement** (क्वांटम उलझाव), made by
one Hadamard and one CNOT.
"""),
        M("## 2 · Why quantum for machine learning? The memory wall"),
        C('''
rows = []
for n in [10, 20, 30, 40, 50, 60]:
    amplitudes = 2 ** n
    rows.append({"qubits": n, "amplitudes": f"{amplitudes:.3g}", "memory to store them": f"{amplitudes * 16 / 1e9:.3g} GB"})
memory_table = pd.DataFrame(rows)
display(memory_table)
gb_50 = 2 ** 50 * 16 / 1e9
'''),
        I("""
Each extra qubit doubles the vector. 50 qubits already need {{gb50}} GB (complex numbers of 16 bytes), more than any laptop
and about 18 petabytes. This is why Feynman argued in 1981 that nature should be simulated by quantum machines, and why
people hoped quantum computers could process data in spaces too large for classical memory. The catch, which we meet below,
is that you can neither load nor read out 2ⁿ numbers for free.
"""),
        M("## 3 · The fertiliser equation"),
        C('''
# rows = nutrients (N, P2O5), columns = fertilisers (DAP, urea); entries = fraction of nutrient in the fertiliser
A = np.array([[0.18, 0.46],
              [0.46, 0.00]])
b = np.array([100.0, 50.0])                 # kg N and kg P2O5 wanted per hectare (illustrative target)
x_classical = np.linalg.solve(A, b)
eigvals = np.linalg.eigvalsh(A)
kappa = abs(eigvals).max() / abs(eigvals).min()
print(f"DAP = {x_classical[0]:.1f} kg/ha, urea = {x_classical[1]:.1f} kg/ha")
print("A is symmetric (Hermitian):", np.allclose(A, A.T), "| eigenvalues:", eigvals.round(4), f"| condition number kappa = {kappa:.2f}")
'''),
        I("""
The classical answer is **{{dap}} kg DAP and {{urea}} kg urea per hectare**. HHL needs A to be Hermitian (symmetric for
real numbers), and this one happens to be. Its eigenvalues are {{lam1}} and {{lam2}}, one negative, so the quantum
algorithm must handle signs. The **condition number** κ = {{kappa}} (largest over smallest |eigenvalue|) will matter: HHL's
cost grows with κ.
"""),
        FLOW("hhl", "HHL in five steps: load b, estimate eigenvalues, rotate, uncompute, post-select"),
        M("""
## 4 · HHL step by step

Write b in the eigenvectors of A: |b⟩ = Σ βⱼ|uⱼ⟩. Then x = A⁻¹b = Σ (βⱼ/λⱼ)|uⱼ⟩. HHL does exactly this division by λⱼ,
inside the amplitudes:

1. **Load** b as the state |b⟩ (normalised to length 1).
2. **Quantum phase estimation (QPE)**: with a *clock* register of n qubits and the gates e^{iAt·2ᵏ}, write each eigenvalue
   λⱼ into the clock as an n-bit number.
3. **Controlled rotation**: an extra *ancilla* qubit is rotated so that its |1⟩ amplitude is C/λⱼ.
4. **Uncompute** the clock (inverse QPE) so it returns to |0…0⟩.
5. **Post-select**: when the ancilla is measured as 1, the b register holds |x⟩ ∝ A⁻¹b.
"""),
        C('''
def qft_matrix(n):
    N = 2 ** n
    j = np.arange(N)
    return np.exp(2j * np.pi * np.outer(j, j) / N) / np.sqrt(N)

def hhl(A, b, n_clock, t=None, C=None, signed=True):
    """HHL for a 2x2 Hermitian A on a NumPy state vector.
    Qubits: 0 = ancilla, 1..n_clock = clock (qubit 1 is the most significant bit), last = the b register."""
    A, b = np.asarray(A, float), np.asarray(b, float)
    if t is None:                                    # evolution time: largest |eigenvalue| -> a quarter turn of the clock
        t = 2 * np.pi * 0.25 / np.max(np.abs(np.linalg.eigvalsh(A)))
    N, nq = 2 ** n_clock, n_clock + 2
    clock, bq = list(range(1, n_clock + 1)), n_clock + 1
    # step 1: load |b>
    state = np.zeros((2,) * nq, complex)
    bn = b / np.linalg.norm(b)
    state[(0,) * nq] = bn[0]
    state[(0,) * (nq - 1) + (1,)] = bn[1]
    # step 2: phase estimation
    for q in clock:
        state = apply(state, H, [q])
    U = expm(1j * A * t)
    for j in range(n_clock):                         # bit j (value 2^j) sits on qubit n_clock - j
        state = controlled(state, np.linalg.matrix_power(U, 2 ** j), n_clock - j, [bq])
    state = apply(state, qft_matrix(n_clock).conj().T, clock)
    # step 3: rotate the ancilla by an angle that depends on the eigenvalue written in the clock
    m = np.arange(N)
    m = np.where(m >= N // 2, m - N, m) if signed else m          # read the clock as a signed number
    lam = 2 * np.pi * m / (t * N)
    if C is None:
        C = 2 * np.pi / (t * N)                      # the smallest eigenvalue the clock can represent
    st = state.reshape(2, N, 2).copy()
    for k in range(1, N):
        s = np.clip(C / lam[k], -1, 1)
        R = np.array([[np.sqrt(1 - s * s), -s], [s, np.sqrt(1 - s * s)]])
        st[:, k, :] = np.tensordot(R, st[:, k, :], axes=(1, 0))
    state = st.reshape((2,) * nq)
    # step 4: uncompute the clock
    state = apply(state, qft_matrix(n_clock), clock)
    for j in reversed(range(n_clock)):
        state = controlled(state, np.linalg.matrix_power(U, 2 ** j).conj().T, n_clock - j, [bq])
    for q in clock:
        state = apply(state, H, [q])
    # step 5: post-select ancilla = 1 and clock = 0
    good = state.reshape(2, N, 2)[1, 0, :]
    p_success = float(np.sum(np.abs(good) ** 2))
    return good / np.linalg.norm(good), p_success
'''),
        M("""
First a textbook case where everything is exact: A = [[1.5, 0.5], [0.5, 1.5]] has eigenvalues 1 and 2, and with t = π/2
two clock qubits hold them exactly (as the integers 1 and 2).
"""),
        C('''
A_demo = np.array([[1.5, 0.5], [0.5, 1.5]])
b_demo = np.array([1.0, 0.0])
x_q, p_demo = hhl(A_demo, b_demo, n_clock=2, t=np.pi / 2, C=1.0, signed=False)
x_true = np.linalg.solve(A_demo, b_demo)
fid_demo = abs(np.vdot(x_q, x_true / np.linalg.norm(x_true))) ** 2
print("HHL |x> =", x_q.real.round(6), "| classical x/|x| =", (x_true / np.linalg.norm(x_true)).round(6))
print(f"fidelity = {fid_demo:.6f}, success probability = {p_demo:.4f}")
'''),
        C('''
# Now the fertiliser equation, with more and more clock qubits
x_unit = x_classical / np.linalg.norm(x_classical)
rows = []
for n_clock in range(2, 10):
    x_q, p = hhl(A, b, n_clock)
    rows.append({"clock qubits": n_clock, "total qubits": n_clock + 2,
                 "HHL DAP share": x_q[0].real, "HHL urea share": x_q[1].real,
                 "fidelity": abs(np.vdot(x_q, x_unit)) ** 2, "success probability": p})
hhl_table = pd.DataFrame(rows)
print("exact shares:", x_unit.round(4))
display(hhl_table.round(4))
fid_by_n = dict(zip(hhl_table["clock qubits"], hhl_table["fidelity"]))
p_by_n = dict(zip(hhl_table["clock qubits"], hhl_table["success probability"]))
'''),
        I("""
With 2 clock qubits the eigenvalues are rounded badly and the fidelity is only {{fid2}}. With 4 clock qubits it is {{fid4}},
and from 6 upwards it stays above 0.9999 ({{fid9}} at 9). It does not rise smoothly: with 3 and 5 clock qubits both eigenvalues
happen to fall close to clock values ({{fid3}}, {{fid5}}). But look at the last column: the chance that the ancilla says "1"
(the run succeeded) falls from {{p2}} to {{p9}}, because C must be as small as the smallest eigenvalue the clock can hold. Each failed run is thrown away and repeated.
"""),
        C('''
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(hhl_table["clock qubits"], hhl_table["fidelity"], "o-", color="#4B2A8C")
ax[0].set_xlabel("clock qubits"); ax[0].set_ylabel("fidelity with the true |x>"); ax[0].set_ylim(0.9, 1.005)
ax[1].semilogy(hhl_table["clock qubits"], hhl_table["success probability"], "s-", color="#E8711A")
ax[1].set_xlabel("clock qubits"); ax[1].set_ylabel("success probability")
plt.tight_layout(); plt.show()
'''),
        M("## 5 · Reading the answer: from |x⟩ back to kilograms"),
        C('''
# HHL leaves the answer as a quantum state. To learn its two numbers we must measure many copies.
x_q, p5 = hhl(A, b, 5)
probs = np.abs(x_q) ** 2
rng = np.random.default_rng(11)
for shots in [100, 1000, 10000]:
    k = rng.binomial(shots, probs[1])                       # times the b qubit reads 1 (urea)
    share = np.array([np.sqrt(1 - k / shots), np.sqrt(k / shots)])   # magnitudes only: the sign needs other measurements
    scale = np.linalg.norm(b) / np.linalg.norm(A @ share)  # the length of x is lost; recover it classically from A x = b
    print(f"{shots:>6} shots: DAP {scale * share[0]:6.1f} kg, urea {scale * share[1]:6.1f} kg")
runs_needed = int(round(10000 / p5))
print(f"exact:        DAP {x_classical[0]:6.1f} kg, urea {x_classical[1]:6.1f} kg")
print(f"10,000 useful shots at success probability {p5:.4f} means about {runs_needed:,} runs of the circuit")
'''),
        I("""
Reading the answer costs **repeated runs**: about {{runs_needed}} circuit runs for 10,000 useful shots with 5 clock
qubits, and still only to about one decimal place. HHL's famous exponential speed-up holds only when you do **not** need all
of x, but just a summary such as xᵀMx, and when |b⟩ can be loaded quickly and A is sparse and well conditioned (Aaronson
2015, "Read the fine print"). For a 2 × 2 fertiliser plan, `np.linalg.solve` wins by a mile; the point is to see the
machinery.
"""),
        TEACH("""
Ask the class where the division by λ happens. Answer: in the ancilla rotation, which is the only non-unitary-looking step,
and it is paid for by post-selection (throwing away the failed runs). Then ask what κ does: the smallest eigenvalue sets C, and
C sets the success probability, so a badly conditioned A needs many more runs.
"""),
        M("## 6 · The same circuit in Qiskit"),
        PIP_QISKIT,
        HEAVY('''
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import QFTGate, UnitaryGate, RYGate
from qiskit.quantum_info import Statevector

def hhl_qiskit(A, b, n_clock):
    t = 2 * np.pi * 0.25 / np.max(np.abs(np.linalg.eigvalsh(A)))
    N, C = 2 ** n_clock, 2 * np.pi / (t * 2 ** n_clock)
    bq, cl, an = QuantumRegister(1, "b"), QuantumRegister(n_clock, "clock"), QuantumRegister(1, "anc")
    qc = QuantumCircuit(bq, cl, an)
    bn = np.asarray(b) / np.linalg.norm(b)
    qc.ry(2 * np.arctan2(bn[1], bn[0]), bq[0])                      # load |b>
    qc.h(cl)
    U = expm(1j * A * t)
    for j in range(n_clock):                                        # phase estimation
        qc.append(UnitaryGate(np.linalg.matrix_power(U, 2 ** j), label=f"U^{2**j}").control(1), [cl[j], bq[0]])
    qc.append(QFTGate(n_clock).inverse(), cl)
    for m in range(1, N):                                           # eigenvalue-controlled rotation of the ancilla
        lam = 2 * np.pi * (m - N if m >= N // 2 else m) / (t * N)
        qc.append(RYGate(2 * np.arcsin(np.clip(C / lam, -1, 1))).control(n_clock, ctrl_state=m), list(cl) + [an[0]])
    qc.append(QFTGate(n_clock), cl)                                 # uncompute
    for j in reversed(range(n_clock)):
        qc.append(UnitaryGate(np.linalg.matrix_power(U, 2 ** j).conj().T, label=f"U^-{2**j}").control(1), [cl[j], bq[0]])
    qc.h(cl)
    return qc

qc = hhl_qiskit(A, b, 3)
psi = Statevector(qc).data                       # Qiskit orders bits little-endian: b = bit 0, ancilla = top bit
top = 1 << (qc.num_qubits - 1)
good = np.array([psi[top], psi[top | 1]])
x_qiskit = (good / np.linalg.norm(good)).real
x_numpy, _ = hhl(A, b, 3)
qiskit_diff = float(np.abs(x_qiskit - x_numpy.real).max())
print("Qiskit |x> =", x_qiskit.round(6), "| our NumPy HHL =", x_numpy.real.round(6), "| max difference", f"{qiskit_diff:.1e}")
ops = qc.decompose(reps=3).count_ops()
print("after decomposition to basic gates:", qc.num_qubits, "qubits,", ops.get("cx", 0), "CNOTs, depth", qc.decompose(reps=3).depth())
print(qc.draw(output="text", fold=110))
'''),
        I("""
Qiskit and our 40-line NumPy simulator agree to {{qiskit_diff}}. Even this 5-qubit, 2 × 2 instance needs
{{n_cx}} CNOT gates once the controlled gates are broken into hardware gates: far too deep for today's noisy processors.
"""),
        X("Exercise 1 · A different recommendation",
          "Change the target to **120 kg N and 60 kg P₂O₅** per hectare, solve it classically and with HHL using 6 clock qubits, and compare.",
          '''
b_new = np.array([____, ____])
x_new = np.linalg.solve(A, b_new)
x_q_new, p_new = hhl(A, b_new, ____)
print("classical shares:", (x_new / np.linalg.norm(x_new)).round(4), "| HHL:", x_q_new.real.round(4), "| success", round(p_new, 4))
''',
          '''
b_new = np.array([120.0, 60.0])
x_new = np.linalg.solve(A, b_new)
x_q_new, p_new = hhl(A, b_new, 6)
print("classical shares:", (x_new / np.linalg.norm(x_new)).round(4), "| HHL:", x_q_new.real.round(4), "| success", round(p_new, 4))
'''),
        X("Exercise 2 · What does a large condition number cost?",
          "Make the matrix badly conditioned, A2 = [[1, 0.9], [0.9, 1]] (eigenvalues 0.1 and 1.9), and compare the success probability with the fertiliser matrix at 6 clock qubits.",
          '''
A2 = np.array([[1.0, ____], [____, 1.0]])
print("kappa =", round(abs(np.linalg.eigvalsh(A2)).max() / abs(np.linalg.eigvalsh(A2)).min(), 1))
x2, p2 = hhl(A2, b, 6)
print("success probability:", round(p2, 4), "vs fertiliser matrix:", round(p_by_n[6], 4))
''',
          '''
A2 = np.array([[1.0, 0.9], [0.9, 1.0]])
print("kappa =", round(abs(np.linalg.eigvalsh(A2)).max() / abs(np.linalg.eigvalsh(A2)).min(), 1))
x2, p2 = hhl(A2, b, 6)
print("success probability:", round(p2, 4), "vs fertiliser matrix:", round(p_by_n[6], 4))
'''),
        M("""
## 7 · Take-home
- A quantum state of n qubits holds 2ⁿ amplitudes; that is the hope behind quantum machine learning.
- HHL divides by eigenvalues inside the amplitudes: load b, phase estimation, controlled rotation, uncompute, post-select.
- It needs Hermitian A, a good clock, a well-conditioned matrix, fast loading of b, and it returns a *state*, not numbers.
- Classical solvers win for small or dense problems; HHL is a building block for fault-tolerant machines, not for today's.
"""),
    ])
KEYS["1"] = {
    "n00": "counts['00']", "n11": "counts['11']", "gb50": "f'{gb_50:,.0f}'",
    "dap": "f'{x_classical[0]:.1f}'", "urea": "f'{x_classical[1]:.1f}'", "lam1": "f'{eigvals[0]:.4f}'", "lam2": "f'{eigvals[1]:.4f}'",
    "kappa": "f'{kappa:.2f}'", "fid_demo": "f'{fid_demo:.6f}'", "p_demo": "f'{p_demo:.3f}'",
    "fid2": "f'{fid_by_n[2]:.3f}'", "fid3": "f'{fid_by_n[3]:.5f}'", "fid4": "f'{fid_by_n[4]:.4f}'", "fid5": "f'{fid_by_n[5]:.5f}'", "fid9": "f'{fid_by_n[9]:.5f}'",
    "p2": "f'{p_by_n[2]:.3f}'", "p4": "f'{p_by_n[4]:.4f}'", "p5": "f'{p_by_n[5]:.4f}'", "p9": "f'{p_by_n[9]:.5f}'", "runs_needed": "f'{runs_needed:,}'",
    "qiskit_diff": "f'{qiskit_diff:.0e}'", "n_cx": "ops.get('cx', 0)", "depth": "qc.decompose(reps=3).depth()",
}
CHECKS["1"] = ["counts['01'] + counts['10'] == 0", "fid_demo > 0.999999", "fid_by_n[2] < fid_by_n[5]", "fid_by_n[9] > 0.9999", "min(fid_by_n[k] for k in range(6, 10)) > 0.9999",
               "p_by_n[9] < p_by_n[2]", "qiskit_diff < 1e-6", "abs(x_classical[0] - 108.7) < 0.1"]

# ======================================================================================================== NB2
NOTEBOOKS["2"] = dict(
    file="NB2_Variational_QNN", title="Variational quantum machine learning: building a quantum neural network",
    parts="≈ 30 min · circuits as models, the parameter-shift rule, training a 2-qubit QNN, shot noise, barren plateaus",
    intro="""
A **variational quantum circuit** (परिवर्तनशील परिपथ) is a circuit with knobs: rotation angles θ that a classical optimiser
turns, exactly as it turns the weights of a neural network. In this notebook we build a 2-qubit quantum neural network (QNN)
from scratch in NumPy, compute its gradients the way a quantum computer must (the **parameter-shift rule**), train it, compare
it honestly with classical models, and then meet the two problems that decide whether such models scale: **shot noise** and
**barren plateaus** (बंजर पठार).
""",
    cells=[
        SETUP("\nfrom sklearn.datasets import make_moons\nfrom sklearn.model_selection import train_test_split\n"
              "from sklearn.linear_model import LogisticRegression\nfrom sklearn.svm import SVC\nfrom sklearn.neural_network import MLPClassifier"),
        M("## 1 · A batched simulator for RY and CNOT circuits"),
        M("""
We keep a *batch* of states, one per data point, in an array of shape (batch, 2, 2, …). Our circuits use only RY rotations
and CNOTs, whose matrices are real, so the amplitudes stay real numbers.
"""),
        C('''
def ry(theta):
    """RY(theta) for a scalar or a batch of angles: shape (..., 2, 2)."""
    t = np.asarray(theta, float)
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)

def zero_state(batch, n):
    s = np.zeros((batch,) + (2,) * n)
    s[(slice(None),) + (0,) * n] = 1.0
    return s

def gate1(s, U, q):
    """One-qubit gate on qubit q; U is (2,2) for all samples or (batch,2,2) for one gate per sample."""
    s = np.moveaxis(s, q + 1, -1)
    s = s @ U.T if U.ndim == 2 else np.einsum("b...j,bij->b...i", s, U)
    return np.moveaxis(s, -1, q + 1)

def cnot(s, c, t):
    s = s.copy()
    idx = [slice(None)] * s.ndim; idx[c + 1] = 1
    s[tuple(idx)] = np.flip(s[tuple(idx)], axis=t + 1 - (t > c))
    return s

def expval_z(s, q):
    """<Z> on qubit q for every sample: P(0) - P(1)."""
    p = np.moveaxis(s ** 2, q + 1, 1).reshape(s.shape[0], 2, -1).sum(-1)
    return p[:, 0] - p[:, 1]

print("simulator ready")
'''),
        M("""
## 2 · The quantum neural network

Each layer of our QNN does three things: **encode** the two features as rotation angles (RY(x₁) on qubit 0, RY(x₂) on
qubit 1), **mix** them with trainable rotations RY(θ) and a CNOT that entangles the qubits, then rotate again. Repeating
the encoding in every layer is called **data re-uploading**. The output is ⟨Z⟩ of qubit 0, a number in [−1, 1], and the
predicted probability of class 1 is p = (1 − ⟨Z⟩)/2.
"""),
        FLOW("vqa", "The variational loop: encode, circuit, measure, cost, classical optimiser"),
        C('''
def qnn(X, theta, n_layers):
    batch, n = X.shape
    s = zero_state(batch, n)
    th = theta.reshape(n_layers, 2, n)
    for l in range(n_layers):
        for q in range(n): s = gate1(s, ry(X[:, q]), q)          # encode (re-upload) the data
        for q in range(n): s = gate1(s, ry(th[l, 0, q]), q)      # trainable rotations
        for q in range(n - 1): s = cnot(s, q, q + 1)             # entangle
        for q in range(n): s = gate1(s, ry(th[l, 1, q]), q)      # trainable rotations
    return expval_z(s, 0)

X_raw, y = make_moons(400, noise=0.15, random_state=0)
X = (X_raw - X_raw.min(0)) / (X_raw.max(0) - X_raw.min(0)) * np.pi        # features -> angles in [0, pi]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
print("train", Xtr.shape, "test", Xte.shape, "| one forward pass, 3 samples:", qnn(Xtr[:3], np.zeros(4), 1).round(3))
'''),
        M("""
## 3 · Gradients on a quantum computer: the parameter-shift rule

A quantum computer gives no access to the amplitudes, so it cannot back-propagate. But for a gate RY(θ) the output is
f(θ) = a + b·cos θ + c·sin θ, and therefore, **exactly**,

  ∂f/∂θ = [ f(θ + π/2) − f(θ − π/2) ] / 2.

Two extra runs of the same circuit per parameter (Mitarai et al. 2018; Schuld et al. 2019). Let us check it against a
numerical derivative.
"""),
        C('''
def grad_shift(f, theta):
    """Parameter-shift gradient of a vector-valued circuit output f(theta): shape (n_params, batch)."""
    g = []
    for i in range(len(theta)):
        e = np.zeros_like(theta); e[i] = np.pi / 2
        g.append((f(theta + e) - f(theta - e)) / 2)
    return np.array(g)

theta0 = np.random.default_rng(3).normal(size=8)
f = lambda t: qnn(Xtr[:5], t, 2)
g_shift = grad_shift(f, theta0)
eps = 1e-6
g_fd = np.array([(f(theta0 + eps * np.eye(8)[i]) - f(theta0 - eps * np.eye(8)[i])) / (2 * eps) for i in range(8)])
shift_err = float(np.abs(g_shift - g_fd).max())
print(f"largest difference between parameter shift and finite difference: {shift_err:.1e}")
'''),
        I("""
The two gradients agree to {{shift_err}}, the rounding error of the finite difference. The shift rule is exact, uses
large shifts (π/2) that survive noise better than a tiny ε, and needs **2 circuit runs per parameter**, so a model with
P parameters costs 2P runs per gradient step.
"""),
        M("## 4 · Training: one to four layers"),
        C('''
def train_qnn(n_layers, steps=150, lr=0.1, seed=1):
    rng = np.random.default_rng(seed)
    th = rng.normal(0, 0.5, n_layers * 4)
    m, v, history = np.zeros_like(th), np.zeros_like(th), []
    f = lambda t: qnn(Xtr, t, n_layers)
    for k in range(steps):
        p1 = (1 - f(th)) / 2
        history.append(np.mean((p1 - ytr) ** 2))
        dloss_dp = 2 * (p1 - ytr) / len(ytr)                       # mean squared error on the probability
        g = (grad_shift(f, th) * (-0.5) * dloss_dp).sum(1)         # chain rule: dp/dtheta = -1/2 d<Z>/dtheta
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g       # Adam
        th = th - lr * (m / (1 - 0.9 ** (k + 1))) / (np.sqrt(v / (1 - 0.999 ** (k + 1))) + 1e-8)
    return th, history

acc = lambda X_, y_, th, L: float(np.mean(((1 - qnn(X_, th, L)) / 2 > 0.5) == y_))
qnn_results, histories = [], {}
for L in [1, 2, 3, 4]:
    th, hist = train_qnn(L)
    histories[L] = hist
    qnn_results.append({"model": f"QNN, {L} layer(s)", "parameters": th.size,
                        "train accuracy": acc(Xtr, ytr, th, L), "test accuracy": acc(Xte, yte, th, L)})
classical = [("Logistic regression", LogisticRegression(), 3),
             ("Neural network, 4 hidden units", MLPClassifier((4,), max_iter=3000, random_state=0), 17),
             ("SVM, RBF kernel", SVC(), None)]
for name, model, n_par in classical:
    model.fit(Xtr, ytr)
    qnn_results.append({"model": name, "parameters": n_par if n_par else len(model.support_) + 1,
                        "train accuracy": model.score(Xtr, ytr), "test accuracy": model.score(Xte, yte)})
qnn_table = pd.DataFrame(qnn_results)
display(qnn_table.round(3))
test_acc = dict(zip(qnn_table["model"], qnn_table["test accuracy"]))
'''),
        C('''
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8))
for L, h in histories.items():
    ax[0].plot(h, label=f"{L} layer(s)")
ax[0].set_xlabel("training step"); ax[0].set_ylabel("loss (mean squared error)"); ax[0].legend()
th4, _ = train_qnn(4)
gx, gy = np.meshgrid(np.linspace(0, np.pi, 80), np.linspace(0, np.pi, 80))
grid = np.c_[gx.ravel(), gy.ravel()]
pg = ((1 - qnn(grid, th4, 4)) / 2).reshape(gx.shape)
ax[1].contourf(gx, gy, pg, levels=20, cmap="PuOr_r", alpha=0.7)
ax[1].contour(gx, gy, pg, levels=[0.5], colors="k", linewidths=1)
ax[1].scatter(Xte[:, 0], Xte[:, 1], c=yte, cmap="PuOr_r", edgecolor="k", s=18)
ax[1].set_xlabel("feature 1 (angle)"); ax[1].set_ylabel("feature 2 (angle)")
plt.tight_layout(); plt.show()
'''),
        I("""
More layers help: test accuracy rises from {{acc1}} with one layer to {{acc4}} with four layers (16 parameters).
Logistic regression reaches {{acc_lr}}, a 4-unit neural network {{acc_mlp}} and an RBF support vector machine {{acc_svm}}.
On these two moons the four-layer QNN **matches the standard SVM but does not beat it**, and
every one of its gradient steps needed 2 × 16 = 32 circuit runs per data point.
"""),
        M("## 5 · Shot noise: a real device only gives samples"),
        C('''
th4_l, _ = train_qnn(4)
exact = qnn(Xte[:1], th4_l, 4)[0]
rng = np.random.default_rng(5)
rows = []
for shots in [10, 100, 1000, 10000]:
    p0 = (1 + exact) / 2
    est = [2 * rng.binomial(shots, p0) / shots - 1 for _ in range(200)]          # 200 repeated estimates of <Z>
    rows.append({"shots": shots, "mean estimate": np.mean(est), "spread (SD)": np.std(est),
                 "theory SD": np.sqrt((1 - exact ** 2) / shots)})
shot_table = pd.DataFrame(rows)
print(f"exact <Z> for this test point: {exact:.4f}")
display(shot_table.round(4))
sd100 = shot_table.loc[shot_table.shots == 100, "spread (SD)"].item()
sd10k = shot_table.loc[shot_table.shots == 10000, "spread (SD)"].item()
'''),
        I("""
With 100 shots each estimate of ⟨Z⟩ wobbles by about {{sd100}}; with 10,000 shots by {{sd10k}}. The error falls only as
1/√shots, so **ten times more precision costs a hundred times more runs**, for every parameter shift of every training step.
"""),
        M("## 6 · Barren plateaus: why big random circuits stop learning"),
        C('''
def random_circuit_gradient(n, depth, n_samples, seed):
    """d<Z0>/d(first angle) for n_samples random circuits of RY layers and alternating CNOT ladders."""
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0, 2 * np.pi, (depth, n, n_samples))
    def run(shift):
        s = zero_state(n_samples, n)
        for d in range(depth):
            for q in range(n):
                s = gate1(s, ry(angles[d, q] + (shift if d == 0 and q == 0 else 0)), q)
            for q in range(d % 2, n - 1, 2):
                s = cnot(s, q, q + 1)
        return expval_z(s, 0)
    return (run(np.pi / 2) - run(-np.pi / 2)) / 2

bp_rows = []
for n in [2, 4, 6, 8, 10]:
    g = random_circuit_gradient(n, depth=40, n_samples=300, seed=n)
    bp_rows.append({"qubits": n, "variance of the gradient": g.var()})
bp = pd.DataFrame(bp_rows)
display(bp)
plt.figure(figsize=(5.5, 3.6))
plt.semilogy(bp.qubits, bp["variance of the gradient"], "o-", color="#4B2A8C")
plt.xlabel("qubits"); plt.ylabel("Var[dE/dθ] over random circuits"); plt.tight_layout(); plt.show()
bp_var = dict(zip(bp.qubits, bp["variance of the gradient"]))
'''),
        I("""
In deep random circuits the gradient's variance falls from {{bp2}} at 2 qubits to {{bp10}} at 10 qubits, roughly a factor of
{{bp_ratio}} for every two qubits added. With 50 qubits the slope would be far smaller than shot noise can resolve: the
landscape is a **barren plateau** (McClean et al. 2018). The cures are structure: shallow or problem-inspired circuits, local
cost functions, clever initialisation, which is why "just add qubits and layers" does not work for QNNs.
"""),
        M("## 7 · The same QNN in PennyLane"),
        PIP_PL,
        HEAVY('''
import pennylane as qml
dev = qml.device("default.qubit", wires=2)

@qml.qnode(dev)
def qnn_pl(x, theta, n_layers):
    th = theta.reshape(n_layers, 2, 2)
    for l in range(n_layers):
        for q in range(2): qml.RY(x[q], wires=q)
        for q in range(2): qml.RY(th[l, 0, q], wires=q)
        qml.CNOT(wires=[0, 1])
        for q in range(2): qml.RY(th[l, 1, q], wires=q)
    return qml.expval(qml.PauliZ(0))

pl_out = np.array([qnn_pl(x, th4_l, 4) for x in Xte[:20]])
pl_diff = float(np.abs(pl_out - qnn(Xte[:20], th4_l, 4)).max())
print(f"PennyLane vs our NumPy QNN, 20 test points: max difference {pl_diff:.1e}")
print(qml.draw(qnn_pl)(Xte[0], th4_l[:4], 1))
'''),
        X("Exercise 1 · The cost of a gradient",
          "How many circuit runs does ONE training step of the 4-layer QNN need on hardware, with 280 training points, 2 runs per parameter and 1000 shots per run?",
          '''
n_params = ____
runs_per_step = 2 * n_params * ____ * ____
print(f"{runs_per_step:,} shots per training step")
''',
          '''
n_params = 16
runs_per_step = 2 * n_params * 280 * 1000
print(f"{runs_per_step:,} shots per training step")
'''),
        X("Exercise 2 · No entanglement",
          "Remove the CNOT from the QNN (write a copy `qnn_noent`), retrain with 4 layers and compare the test accuracy. Does entanglement help on this data?",
          '''
def qnn_noent(X, theta, n_layers):
    batch, n = X.shape
    s = zero_state(batch, n)
    th = theta.reshape(n_layers, 2, n)
    for l in range(n_layers):
        for q in range(n): s = gate1(s, ry(X[:, q]), q)
        for q in range(n): s = gate1(s, ry(th[l, 0, q]), q)
        # ____ (no CNOT here)
        for q in range(n): s = gate1(s, ry(th[l, 1, q]), q)
    return expval_z(s, 0)

saved = qnn
qnn = ____
th_ne, _ = train_qnn(4)
print("test accuracy without entanglement:", round(acc(Xte, yte, th_ne, 4), 3))
qnn = saved
''',
          '''
def qnn_noent(X, theta, n_layers):
    batch, n = X.shape
    s = zero_state(batch, n)
    th = theta.reshape(n_layers, 2, n)
    for l in range(n_layers):
        for q in range(n): s = gate1(s, ry(X[:, q]), q)
        for q in range(n): s = gate1(s, ry(th[l, 0, q]), q)
        for q in range(n): s = gate1(s, ry(th[l, 1, q]), q)
    return expval_z(s, 0)

saved = qnn
qnn = qnn_noent
th_ne, _ = train_qnn(4)
print("test accuracy without entanglement:", round(acc(Xte, yte, th_ne, 4), 3))
qnn = saved
'''),
        M("""
## 8 · Take-home
- A QNN is a parameterised circuit + a measurement + a classical optimiser; data enter as rotation angles.
- Gradients come from the parameter-shift rule: exact, but 2 circuit runs per parameter, each run many shots.
- On small classical data, small QNNs match small classical models; they do not beat a well-tuned SVM.
- Shot noise and barren plateaus limit how large and how deep a useful QNN can be.
"""),
    ])
KEYS["2"] = {
    "shift_err": "f'{shift_err:.0e}'",
    "acc1": "f\"{test_acc['QNN, 1 layer(s)']:.3f}\"", "acc4": "f\"{test_acc['QNN, 4 layer(s)']:.3f}\"",
    "acc_lr": "f\"{test_acc['Logistic regression']:.3f}\"", "acc_mlp": "f\"{test_acc['Neural network, 4 hidden units']:.3f}\"",
    "acc_svm": "f\"{test_acc['SVM, RBF kernel']:.3f}\"",
    "sd100": "f'{sd100:.3f}'", "sd10k": "f'{sd10k:.4f}'",
    "bp2": "f'{bp_var[2]:.3f}'", "bp10": "f'{bp_var[10]:.4f}'", "bp_ratio": "f'{(bp_var[2] / bp_var[10]) ** (1 / 4):.1f}'",
    "pl_diff": "f'{pl_diff:.0e}'",
}
CHECKS["2"] = ["shift_err < 1e-6", "test_acc['QNN, 4 layer(s)'] >= test_acc['QNN, 1 layer(s)']",
               "test_acc['SVM, RBF kernel'] >= test_acc['QNN, 4 layer(s)']", "sd10k < sd100",
               "bp_var[10] < bp_var[2] / 10", "pl_diff < 1e-6"]

# ======================================================================================================== NB3
NOTEBOOKS["3"] = dict(
    file="NB3_Single_Qubit_Neural_Network", title="A single-qubit neural network learns Nagpur's seasonal temperature",
    parts="≈ 25 min · data re-uploading, a quantum model is a Fourier series, regression on real weather data",
    intro="""
Can **one qubit** learn anything useful? Pérez-Salinas and colleagues (2020) showed that if the data are fed into the qubit
again and again (**data re-uploading**), a single qubit becomes a universal approximator. Schuld, Sweke and Meyer (2021)
explained why: such a model is a **Fourier series** whose number of frequencies equals the number of uploads. We test that on
real data: the mean daily maximum temperature of **Nagpur** for every day of the year (NASA POWER, 2001–2025), with its hot May,
monsoon dip and October bump.
""",
    cells=[
        SETUP(),
        M("## 1 · The data: Nagpur's year in temperature"),
        C('''
clim = pd.read_csv(data_path("nagpur_tmax_seasonal.csv"))
x = 2 * np.pi * (clim["doy"].values - 1) / 365                  # day of year -> angle in [0, 2 pi)
y = clim["tmax_mean"].values
lo, hi = y.min(), y.max()
y_scaled = 2 * (y - lo) / (hi - lo) - 1                          # the qubit's output lives in [-1, 1]
hottest = int(clim["doy"][clim["tmax_mean"].idxmax()])
print(f"{len(y)} days | Tmax from {lo:.1f} to {hi:.1f} C | hottest day of year: {hottest} | SD {y.std():.2f} C")
plt.figure(figsize=(8, 3.2)); plt.plot(clim["doy"], y, color="#B03A2E")
plt.xlabel("day of year"); plt.ylabel("mean Tmax (°C)"); plt.tight_layout(); plt.show()
'''),
        I("""
The curve rises to {{tmax_hi}} °C around day {{hottest}} (late May), drops when the monsoon arrives in June, recovers a little
after the rains in October and bottoms out near {{tmax_lo}} °C in December–January. A single sine wave cannot draw the monsoon
dip; we need more frequencies.
"""),
        M("""
## 2 · The single-qubit neural network

The model applies a trainable rotation W₀, then L times: **encode** x with RZ(x), then a trainable rotation Wₗ. Each
W = RZ(ω)·RY(θ)·RZ(φ) is a general rotation with 3 parameters. The output is f(x) = ⟨Z⟩.

  f(x) = ⟨0| W₀† S(x)† W₁† … Z … W₁ S(x) W₀ |0⟩, with S(x) = RZ(x).

Because RZ(x) = diag(e^{−ix/2}, e^{ix/2}), every upload multiplies amplitudes by e^{±ix/2}; after L uploads ⟨Z⟩ contains
only the frequencies 0, 1, …, L. **L uploads = a Fourier series of degree L** (Schuld, Sweke and Meyer 2021).
"""),
        FLOW("reupload", "A single-qubit neural network: rotate, upload, rotate, upload, measure"),
        C('''
def rz(a):
    a = np.asarray(a, complex)
    e = np.exp(-0.5j * a); z = np.zeros_like(e)
    return np.stack([np.stack([e, z], -1), np.stack([z, np.conj(e)], -1)], -2)

def ry_c(a):
    a = np.asarray(a, float); c, s = np.cos(a / 2), np.sin(a / 2)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(complex)

def rot(p):
    """General single-qubit rotation RZ(p2) RY(p1) RZ(p0) (p0 is applied first)."""
    return rz(p[2]) @ ry_c(p[1]) @ rz(p[0])

def qubit_model(x, params, L):
    P = params.reshape(L + 1, 3)
    psi = np.zeros((len(x), 2), complex); psi[:, 0] = 1               # every sample starts in |0>
    psi = psi @ rot(P[0]).T
    S = rz(x)                                                          # data encoding, one matrix per sample
    for l in range(1, L + 1):
        psi = np.einsum("bij,bj->bi", S, psi)                          # upload x again
        psi = psi @ rot(P[l]).T                                        # trainable rotation
    return np.abs(psi[:, 0]) ** 2 - np.abs(psi[:, 1]) ** 2            # <Z>

print("output for 3 days with random parameters:", qubit_model(x[:3], np.random.default_rng(0).normal(size=6), 1).round(3))
'''),
        M("## 3 · Training with the parameter-shift rule"),
        C('''
def train_qubit(L, steps=400, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, 3 * (L + 1))
    m, v = np.zeros_like(th), np.zeros_like(th)
    for k in range(steps):
        r = qubit_model(x, th, L) - y_scaled
        g = np.zeros_like(th)
        for i in range(len(th)):                                       # parameter shift, one pair of runs per angle
            e = np.zeros_like(th); e[i] = np.pi / 2
            g[i] = np.mean(2 * r * (qubit_model(x, th + e, L) - qubit_model(x, th - e, L)) / 2)
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        th -= lr * (m / (1 - 0.9 ** (k + 1))) / (np.sqrt(v / (1 - 0.999 ** (k + 1))) + 1e-8)
    return th

def to_celsius(f):
    return (f + 1) / 2 * (hi - lo) + lo

def fourier_fit(L):
    """Best possible degree-L Fourier series (classical least squares), for comparison."""
    cols = [np.ones_like(x)] + [fn(k * x) for k in range(1, L + 1) for fn in (np.cos, np.sin)]
    F = np.stack(cols, 1)
    coef, *_ = np.linalg.lstsq(F, y, rcond=None)
    return F @ coef

fits, rows = {}, []
for L in [1, 2, 3, 4]:
    # four random starts: training a circuit can stall in a poor local minimum, so keep the best and report the worst
    runs = [train_qubit(L, seed=sd) for sd in range(4)]
    rmses = [np.sqrt(np.mean((to_celsius(qubit_model(x, t, L)) - y) ** 2)) for t in runs]
    th = runs[int(np.argmin(rmses))]
    pred = to_celsius(qubit_model(x, th, L))
    fits[L] = pred
    rows.append({"uploads L": L, "qubit parameters": th.size,
                 "qubit RMSE (°C)": min(rmses), "worst of 4 starts (°C)": max(rmses),
                 "Fourier terms": 2 * L + 1, "best Fourier RMSE (°C)": np.sqrt(np.mean((fourier_fit(L) - y) ** 2))})
sq_table = pd.DataFrame(rows)
worst = dict(zip(sq_table["uploads L"], sq_table["worst of 4 starts (°C)"]))
display(sq_table.round(3))
rmse_q = dict(zip(sq_table["uploads L"], sq_table["qubit RMSE (°C)"]))
rmse_f = dict(zip(sq_table["uploads L"], sq_table["best Fourier RMSE (°C)"]))
'''),
        C('''
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(clim["doy"], y, color="0.55", lw=3, label="Nagpur mean Tmax (data)")
for L, c in zip([1, 2, 4], ["#E8711A", "#2E86C1", "#4B2A8C"]):
    ax.plot(clim["doy"], fits[L], color=c, lw=1.6, label=f"single qubit, L = {L}")
ax.set_xlabel("day of year"); ax.set_ylabel("°C"); ax.legend(fontsize=9)
plt.tight_layout(); plt.show()
'''),
        I("""
With one upload the qubit can draw only the annual wave (RMSE {{q1}} °C). Two uploads add the half-year harmonic and catch the
monsoon dip (RMSE {{q2}} °C); four uploads reach {{q4}} °C. In every case the qubit lands on (or within a few hundredths of)
the **best possible Fourier series of the same degree** ({{f1}}, {{f2}}, {{f4}} °C), and never better, because that is
exactly what it is. Training is not automatic, though: with four uploads one of the four random starts stalled at
{{w4}} °C, so circuits, like neural networks, are trained from several starts. The qubit also uses more parameters (15 against 9 at L = 4). The single-qubit network is a beautiful, honest
model: a trainable Fourier series.
"""),
        TEACH("""
Draw the frequency argument on the board: RZ(x) puts e^{−ix/2} and e^{+ix/2} on the two amplitudes; ⟨Z⟩ multiplies an amplitude
by a conjugate, so after L uploads the exponents range over −L…L. Then ask: "how could we get frequencies up to 2L with the same
L uploads?" (Answer: scale the input, RZ(2x), or use two qubits in parallel.)
"""),
        M("## 4 · The same model in PennyLane"),
        PIP_PL,
        HEAVY('''
import pennylane as qml
dev1 = qml.device("default.qubit", wires=1)

@qml.qnode(dev1)
def qubit_model_pl(xi, params, L):
    P = params.reshape(L + 1, 3)
    qml.Rot(*P[0], wires=0)                  # Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi)
    for l in range(1, L + 1):
        qml.RZ(xi, wires=0)
        qml.Rot(*P[l], wires=0)
    return qml.expval(qml.PauliZ(0))

th_check = np.random.default_rng(1).normal(size=9)
pl_vals = np.array([qubit_model_pl(xi, th_check, 2) for xi in x[:30]])
pl_diff3 = float(np.abs(pl_vals - qubit_model(x[:30], th_check, 2)).max())
print(f"PennyLane vs NumPy single-qubit model: max difference {pl_diff3:.1e}")
print(qml.draw(qubit_model_pl)(x[0], th_check, 2))
'''),
        X("Exercise 1 · Faster frequencies",
          "Encode RZ(2x) instead of RZ(x) with L = 2 (change one line in a copy of the model). Is the fit better or worse than L = 2 with RZ(x), and why?",
          '''
def qubit_model_2x(x, params, L):
    P = params.reshape(L + 1, 3)
    psi = np.zeros((len(x), 2), complex); psi[:, 0] = 1
    psi = psi @ rot(P[0]).T
    S = rz(____ * x)
    for l in range(1, L + 1):
        psi = np.einsum("bij,bj->bi", S, psi)
        psi = psi @ rot(P[l]).T
    return np.abs(psi[:, 0]) ** 2 - np.abs(psi[:, 1]) ** 2

saved_model = qubit_model
qubit_model = qubit_model_2x
th2x = train_qubit(2)
print("RMSE with RZ(2x), L = 2:", round(np.sqrt(np.mean((to_celsius(qubit_model(x, th2x, 2)) - y) ** 2)), 3), "C")
qubit_model = saved_model
''',
          '''
def qubit_model_2x(x, params, L):
    P = params.reshape(L + 1, 3)
    psi = np.zeros((len(x), 2), complex); psi[:, 0] = 1
    psi = psi @ rot(P[0]).T
    S = rz(2 * x)
    for l in range(1, L + 1):
        psi = np.einsum("bij,bj->bi", S, psi)
        psi = psi @ rot(P[l]).T
    return np.abs(psi[:, 0]) ** 2 - np.abs(psi[:, 1]) ** 2

saved_model = qubit_model
qubit_model = qubit_model_2x
th2x = train_qubit(2)
print("RMSE with RZ(2x), L = 2:", round(np.sqrt(np.mean((to_celsius(qubit_model(x, th2x, 2)) - y) ** 2)), 3), "C")
qubit_model = saved_model
'''),
        M("""
## 5 · Take-home
- Re-uploading data makes even one qubit a flexible model; without it, one qubit can only draw a single cosine.
- A re-uploading model is a Fourier series: L uploads give frequencies up to L. That is its power and its limit.
- On Nagpur's temperature year the qubit matches, but never beats, the classical Fourier fit of the same degree.
"""),
    ])
KEYS["3"] = {
    "tmax_hi": "f'{hi:.1f}'", "tmax_lo": "f'{lo:.1f}'", "hottest": "hottest",
    "q1": "f'{rmse_q[1]:.2f}'", "q2": "f'{rmse_q[2]:.2f}'", "q4": "f'{rmse_q[4]:.2f}'",
    "w4": "f'{worst[4]:.2f}'", "f1": "f'{rmse_f[1]:.2f}'", "f2": "f'{rmse_f[2]:.2f}'", "f4": "f'{rmse_f[4]:.2f}'", "pl_diff3": "f'{pl_diff3:.0e}'",
}
CHECKS["3"] = ["rmse_q[2] < rmse_q[1]", "rmse_q[4] < rmse_q[2]", "all(rmse_q[L] >= rmse_f[L] - 1e-6 for L in rmse_q)",
               "all(rmse_q[L] - rmse_f[L] < 0.1 for L in rmse_q)", "pl_diff3 < 1e-6"]

# ======================================================================================================== NB4
NOTEBOOKS["4"] = dict(
    file="NB4_Single_Qubit_Classifier", title="A single-qubit neural network for classification",
    parts="≈ 25 min · re-uploading classifier, the circle test, rice vs jute from weather, honest baselines",
    intro="""
Now the single qubit must **decide**: is this point inside the circle or outside? Is this field more suited to **rice or jute**?
The classifier of Pérez-Salinas et al. (2020) uploads the features into one qubit layer after layer, U(w ⊙ x + b), and reads
the class from the final state: close to |0⟩ means class 0, close to |1⟩ means class 1. We train it with the parameter-shift
rule, watch its decision boundary grow with the number of layers, and compare it honestly with classical classifiers on real
crop data.
""",
    cells=[
        SETUP("\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.preprocessing import StandardScaler\n"
              "from sklearn.linear_model import LogisticRegression\nfrom sklearn.svm import SVC\nfrom sklearn.ensemble import RandomForestClassifier"),
        M("""
## 1 · The model

Each layer applies one general rotation U3(θ, φ, λ) whose three angles are **a = w ⊙ x + b**: weights w scale the features and
biases b shift them, like a neuron's pre-activation. Up to 3 features fit in one layer (we pad with zeros). After L layers the
probability of class 1 is p = |⟨1|ψ⟩|² (the *fidelity* with the class-1 state).

Gradients: for the bias b the parameter-shift rule holds directly; for a weight w the angle is w·x, so by the chain rule
∂p/∂w = x · ∂p/∂a, the same shifted runs multiplied by x.
"""),
        FLOW("classify", "Single-qubit classifier: features in, layers of U3(w·x + b), fidelity out, decision"),
        C('''
def u3(t, f, l):
    t, f, l = (np.asarray(a, float) for a in (t, f, l))
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.stack([np.stack([c + 0j, -np.exp(1j * l) * s], -1),
                     np.stack([np.exp(1j * f) * s, np.exp(1j * (f + l)) * c], -1)], -2)

def pad3(X):
    Xp = np.zeros((len(X), 3)); Xp[:, :X.shape[1]] = X
    return Xp

def p_class1(X, W, B, shift=None):
    """Probability of class 1 after len(W) re-uploading layers. shift = (layer, angle, amount) for the parameter-shift rule."""
    Xp = pad3(X)
    psi = np.zeros((len(X), 2), complex); psi[:, 0] = 1
    for l, (w, b) in enumerate(zip(W, B)):
        a = Xp * w + b
        if shift is not None and shift[0] == l:
            a = a.copy(); a[:, shift[1]] += shift[2]
        psi = np.einsum("bij,bj->bi", u3(a[:, 0], a[:, 1], a[:, 2]), psi)
    return np.abs(psi[:, 1]) ** 2

def train_classifier(X, y, L, steps=300, lr=0.1, seed=0):
    rng = np.random.default_rng(seed)
    W, B = rng.normal(1, 0.3, (L, 3)), rng.normal(0, 0.3, (L, 3))
    mW = vW = mB = vB = 0
    Xp = pad3(X)
    for k in range(steps):
        p = np.clip(p_class1(X, W, B), 1e-6, 1 - 1e-6)
        dl = (p - y) / (p * (1 - p)) / len(y)                       # derivative of the cross-entropy
        gW, gB = np.zeros((L, 3)), np.zeros((L, 3))
        for l in range(L):
            for j in range(3):
                dpa = (p_class1(X, W, B, (l, j, np.pi / 2)) - p_class1(X, W, B, (l, j, -np.pi / 2))) / 2
                gB[l, j] = np.sum(dl * dpa)
                gW[l, j] = np.sum(dl * dpa * Xp[:, j])
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW ** 2
        mB = 0.9 * mB + 0.1 * gB; vB = 0.999 * vB + 0.001 * gB ** 2
        c1, c2 = 1 - 0.9 ** (k + 1), 1 - 0.999 ** (k + 1)
        W = W - lr * (mW / c1) / (np.sqrt(vW / c2) + 1e-8)
        B = B - lr * (mB / c1) / (np.sqrt(vB / c2) + 1e-8)
    return W, B

print("classifier ready")
'''),
        M("## 2 · The circle test"),
        C('''
rng = np.random.default_rng(0)
Xc = rng.uniform(-1, 1, (600, 2))
yc = (np.sum(Xc ** 2, 1) < 2 / np.pi).astype(int)          # radius chosen so that half the square is inside
Xc_tr, Xc_te, yc_tr, yc_te = Xc[:400], Xc[400:], yc[:400], yc[400:]
circle, models = [], {}
for L in [1, 2, 3, 4, 6]:
    W, B = train_classifier(Xc_tr, yc_tr, L)
    models[L] = (W, B)
    circle.append({"layers L": L, "parameters": 6 * L, "test accuracy": np.mean((p_class1(Xc_te, W, B) > 0.5) == yc_te)})
svm_circle = SVC().fit(Xc_tr, yc_tr).score(Xc_te, yc_te)
circle.append({"layers L": "SVM (RBF)", "parameters": None, "test accuracy": svm_circle})
circle_table = pd.DataFrame(circle)
display(circle_table.round(3))
circ_acc = {r["layers L"]: r["test accuracy"] for r in circle}
'''),
        C('''
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
gx, gy = np.meshgrid(np.linspace(-1, 1, 90), np.linspace(-1, 1, 90))
grid = np.c_[gx.ravel(), gy.ravel()]
for a, L in zip(ax, [1, 2, 6]):
    pg = p_class1(grid, *models[L]).reshape(gx.shape)
    a.contourf(gx, gy, pg, levels=20, cmap="PuOr_r", alpha=0.75)
    a.contour(gx, gy, pg, levels=[0.5], colors="k", linewidths=1)
    a.add_patch(plt.Circle((0, 0), np.sqrt(2 / np.pi), fill=False, ls="--", color="g"))
    a.set_aspect("equal"); a.set_xlabel(f"L = {L} layer(s): test accuracy {circ_acc[L]:.2f}")
plt.tight_layout(); plt.show()
'''),
        I("""
One layer cannot classify the circle at all (test accuracy {{c1}}, worse than a coin toss): starting from |0⟩, the phases φ and λ of a single U3 do not
change the probabilities, so the class depends only on the first feature, which gives a band, not a disc. Two layers give
{{c2}}, six layers {{c6}}. A classical RBF support vector machine gets {{csvm}} on the same points.
"""),
        M("## 3 · Real crop data: rice or jute?"),
        M("""
Rice and jute are both wet-season crops of eastern and southern India, so their climates overlap. We use three weather
features from the Crop Recommendation dataset (temperature, relative humidity, rainfall), standardised, and repeat a 70/30
train–test split five times.
"""),
        C('''
crops = pd.read_csv(data_path("Crop_recommendation.csv"))
d = crops[crops.label.isin(["rice", "jute"])]
feats = ["temperature", "humidity", "rainfall"]
Xr, yr = d[feats].values, (d.label == "jute").astype(int).values
print(d.groupby("label")[feats].mean().round(1))
rows = []
for seed in range(5):
    a, b_, c, e = train_test_split(Xr, yr, test_size=0.3, random_state=seed, stratify=yr)
    sc = StandardScaler().fit(a); a, b_ = sc.transform(a), sc.transform(b_)
    for L in [1, 2, 4]:
        W, B = train_classifier(a, c, L, seed=seed)
        rows.append({"model": f"single qubit, L = {L}", "seed": seed, "accuracy": np.mean((p_class1(b_, W, B) > 0.5) == e)})
    for name, mdl in [("Logistic regression", LogisticRegression()), ("SVM (RBF)", SVC()),
                      ("Random forest", RandomForestClassifier(300, random_state=0))]:
        rows.append({"model": name, "seed": seed, "accuracy": mdl.fit(a, c).score(b_, e)})
crop = pd.DataFrame(rows).groupby("model", sort=False)["accuracy"].agg(["mean", "std"]).round(3)
display(crop)
crop_acc = crop["mean"].to_dict()
'''),
        I("""
The two classes are equal in size, so guessing gives 0.5. The single qubit improves with depth, from {{r1}} (one layer,
again unable to use more than one feature, no better than guessing) to {{r4}} with four
layers (24 parameters). The classical models score {{rlr}} (logistic regression), {{rsvm}} (SVM) and {{rrf}} (random forest).
**One qubit learns a real agricultural decision, but it does not beat classical classifiers**, which are also cheaper:
no circuit runs, no shots.
"""),
        M("## 4 · The same classifier in PennyLane"),
        PIP_PL,
        HEAVY('''
import pennylane as qml
dev1 = qml.device("default.qubit", wires=1)

@qml.qnode(dev1)
def classifier_pl(xi, W, B):
    xp = np.zeros(3); xp[:len(xi)] = xi
    for w, b in zip(W, B):
        a = xp * w + b
        qml.U3(a[0], a[1], a[2], wires=0)
    return qml.probs(wires=0)

W6, B6 = models[6]
pl_p = np.array([classifier_pl(xi, W6, B6)[1] for xi in Xc_te[:25]])
pl_diff4 = float(np.abs(pl_p - p_class1(Xc_te[:25], W6, B6)).max())
print(f"PennyLane vs NumPy classifier: max difference {pl_diff4:.1e}")
print(qml.draw(classifier_pl)(Xc_te[0], W6[:2], B6[:2]))
'''),
        X("Exercise 1 · Two features only",
          "Train the 4-layer single-qubit classifier on rice vs jute with only humidity and rainfall (one split, seed 0) and compare with all three features.",
          '''
cols = [____, ____]
a, b_, c, e = train_test_split(d[cols].values, yr, test_size=0.3, random_state=0, stratify=yr)
sc = StandardScaler().fit(a); a, b_ = sc.transform(a), sc.transform(b_)
W, B = train_classifier(a, c, ____)
print("accuracy with", cols, ":", round(np.mean((p_class1(b_, W, B) > 0.5) == e), 3))
''',
          '''
cols = ["humidity", "rainfall"]
a, b_, c, e = train_test_split(d[cols].values, yr, test_size=0.3, random_state=0, stratify=yr)
sc = StandardScaler().fit(a); a, b_ = sc.transform(a), sc.transform(b_)
W, B = train_classifier(a, c, 4)
print("accuracy with", cols, ":", round(np.mean((p_class1(b_, W, B) > 0.5) == e), 3))
'''),
        M("""
## 5 · Take-home
- A single-qubit classifier is a stack of rotations U3(w ⊙ x + b): layers play the role of hidden layers.
- One layer is too weak (only one feature acts); depth gives curved decision boundaries.
- On real rice-vs-jute weather data four layers reach about 0.84, below logistic regression, SVM and random forest (0.92-0.94).
"""),
    ])
KEYS["4"] = {
    "c1": "f'{circ_acc[1]:.2f}'", "c2": "f'{circ_acc[2]:.2f}'", "c6": "f'{circ_acc[6]:.2f}'", "csvm": "f'{svm_circle:.2f}'",
    "r1": "f\"{crop_acc['single qubit, L = 1']:.3f}\"", "r4": "f\"{crop_acc['single qubit, L = 4']:.3f}\"",
    "rlr": "f\"{crop_acc['Logistic regression']:.3f}\"", "rsvm": "f\"{crop_acc['SVM (RBF)']:.3f}\"",
    "rrf": "f\"{crop_acc['Random forest']:.3f}\"", "pl_diff4": "f'{pl_diff4:.0e}'",
}
CHECKS["4"] = ["circ_acc[6] > circ_acc[1]", "circ_acc[2] > circ_acc[1]", "svm_circle > circ_acc[6]",
               "crop_acc['single qubit, L = 4'] > crop_acc['single qubit, L = 1']",
               "crop_acc['SVM (RBF)'] > crop_acc['single qubit, L = 4']", "pl_diff4 < 1e-6"]

# ======================================================================================================== NB5
NOTEBOOKS["5"] = dict(
    file="NB5_Hybrid_QNN_Molecular_Energy", title="Hybrid quantum-classical neural network for the energy of the H₂ molecule",
    parts="≈ 30 min · qubit Hamiltonians, VQE, a classical network that predicts circuit angles, the bond-breaking curve",
    intro="""
Every bag of nitrogen fertiliser begins with **hydrogen**: the Haber–Bosch process makes ammonia from N₂ and H₂, and the
chemistry of bonds is a quantum problem. Here we compute the energy of the H₂ molecule as its bond is stretched. First with
the **variational quantum eigensolver (VQE)**: a quantum circuit proposes a state, a classical optimiser lowers its energy.
Then with a **hybrid quantum-classical neural network**: a small classical network takes the bond length R and outputs the
circuit's angle, and is trained only through the energies the quantum circuit returns (the idea of meta-VQE, Cervera-Lierta,
Kottmann and Aspuru-Guzik 2021). One trained network then gives the whole energy curve, including bond lengths it never saw.
""",
    cells=[
        SETUP(),
        M("## 1 · The molecule as a sum of Pauli strings"),
        M("""
In the minimal STO-3G basis H₂ has 4 spin orbitals. The Jordan–Wigner mapping gives each orbital one qubit (1 = occupied)
and turns the electronic energy operator, the **Hamiltonian** (हैमिल्टनी), into a weighted sum of Pauli strings:
H = Σ cₖ Pₖ, e.g. −0.22·IIZI + 0.17·IIZZ + … The coefficients cₖ depend on the bond length R. We computed them with PennyLane's
quantum-chemistry module for 24 bond lengths and saved them in `h2_hamiltonians.json`.
"""),
        C('''
import urllib.request
path = data_path("h2_hamiltonians.json")
data = json.load(urllib.request.urlopen(path)) if path.startswith("http") else json.load(open(path))
points = data["points"]
PAULI = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1.0, -1.0])}

def pauli_matrix(word):
    M = np.array([[1.0]])
    for ch in word:
        M = np.kron(M, PAULI[ch])
    return M

def hamiltonian(point):
    return np.real(sum(c * pauli_matrix(w) for w, c in point["terms"]))

R = np.array([p["R"] for p in points])
Hs = [hamiltonian(p) for p in points]
E_exact = np.array([p["exact"] for p in points])
E_hf = np.array([p["hf"] for p in points])
i_eq = int(np.argmin(np.abs(R - 0.7414)))
print(f"{len(points)} bond lengths from {R.min()} to {R.max()} Å | {len(points[i_eq]['terms'])} Pauli terms at R = {R[i_eq]} Å")
print(pd.DataFrame(points[i_eq]["terms"], columns=["Pauli string", "coefficient (Ha)"]).round(4).head(8).to_string(index=False))
'''),
        M("""
## 2 · The circuit: one double excitation

The Hartree–Fock state |1100⟩ puts both electrons in the bonding orbital. The exact ground state of H₂ also mixes in |0011⟩
(both electrons in the antibonding orbital). One **double-excitation** gate G(θ) does exactly that:

  |ψ(θ)⟩ = cos(θ/2)|1100⟩ − sin(θ/2)|0011⟩,  E(θ) = ⟨ψ(θ)|H|ψ(θ)⟩.

On hardware G(θ) is compiled into CNOTs and single-qubit rotations; here we write its effect directly. Because E(θ) has the
form a + b·cos θ + c·sin θ, the parameter-shift rule gives its exact derivative.
"""),
        FLOW("hybrid", "Hybrid network: R into a classical network, θ into the circuit, energy back to the optimiser"),
        C('''
def ansatz(theta):
    psi = np.zeros(16)
    psi[0b1100] = np.cos(theta / 2)
    psi[0b0011] = -np.sin(theta / 2)
    return psi

def energy(theta, Hm):
    psi = ansatz(theta)
    return psi @ Hm @ psi

def d_energy(theta, Hm):                      # parameter-shift rule
    return (energy(theta + np.pi / 2, Hm) - energy(theta - np.pi / 2, Hm)) / 2

# VQE at every bond length: gradient descent on theta, starting from Hartree-Fock (theta = 0)
E_vqe, theta_vqe = [], []
for Hm in Hs:
    th = 0.0
    for k in range(100):
        th -= 0.4 * d_energy(th, Hm)
    E_vqe.append(energy(th, Hm)); theta_vqe.append(th)
E_vqe, theta_vqe = np.array(E_vqe), np.array(theta_vqe)
vqe_err = 1000 * np.abs(E_vqe - E_exact).max()
print(f"at R = 0.7414 Å: HF {E_hf[i_eq]:.6f} Ha, VQE {E_vqe[i_eq]:.6f} Ha, exact {E_exact[i_eq]:.6f} Ha (theta = {theta_vqe[i_eq]:.4f})")
print(f"largest |VQE - exact| over all 24 bond lengths: {vqe_err:.1e} mHa")
'''),
        I("""
At the normal bond length (0.7414 Å) Hartree–Fock gives {{hf_eq}} Ha and VQE {{vqe_eq}} Ha, equal to the exact {{ex_eq}} Ha.
The difference, {{corr_eq}} mHa, is the **correlation energy** that a mean-field method misses. VQE is exact here at every
bond length (largest error {{vqe_err}} mHa) because one double excitation is all H₂ needs in this basis; larger molecules need
many more gates.
"""),
        M("""
## 3 · The hybrid quantum-classical neural network

Running VQE separately at 24 bond lengths means 24 optimisations. Instead a classical neural network θ = NN(R) with one
hidden layer of 6 tanh units (19 weights) predicts the angle. Training minimises the mean energy over a few training bond
lengths; the gradient flows **through the quantum circuit** by the chain rule:

  ∂E/∂w = (∂E/∂θ from the parameter-shift rule) × (∂θ/∂w from back-propagation in the classical network).

We train on 9 bond lengths (0.5, 0.7, …, 2.1 Å) and test on all 24, including 15 the network never saw.
"""),
        C('''
train = np.isin(np.round(R, 2), [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1])
rng = np.random.default_rng(0)
W1, b1, W2, b2 = rng.normal(0, 1, 6), np.zeros(6), rng.normal(0, 0.1, 6), 0.0
params = [W1, b1, W2, b2]

def network(Rv, W1, b1, W2, b2):
    hidden = np.tanh(np.outer(Rv - 1.3, W1) + b1)          # centred input, 6 tanh units
    return hidden @ W2 + b2, hidden

m_ = [np.zeros_like(p, dtype=float) for p in params]
v_ = [np.zeros_like(p, dtype=float) for p in params]
H_train = [Hs[i] for i in np.where(train)[0]]
loss_history = []
for step in range(1500):
    th, hidden = network(R[train], *params)
    loss_history.append(np.mean([energy(t, Hm) for t, Hm in zip(th, H_train)]))
    dE = np.array([d_energy(t, Hm) for t, Hm in zip(th, H_train)]) / train.sum()      # quantum part
    gW2, gb2 = hidden.T @ dE, dE.sum()                                                 # classical back-propagation
    dh = np.outer(dE, params[2]) * (1 - hidden ** 2)
    gW1, gb1 = ((R[train] - 1.3)[:, None] * dh).sum(0), dh.sum(0)
    for i, g in enumerate([gW1, gb1, gW2, gb2]):                                       # Adam
        m_[i] = 0.9 * m_[i] + 0.1 * g; v_[i] = 0.999 * v_[i] + 0.001 * g * g
        params[i] = params[i] - 0.02 * (m_[i] / (1 - 0.9 ** (step + 1))) / (np.sqrt(v_[i] / (1 - 0.999 ** (step + 1))) + 1e-8)

theta_nn, _ = network(R, *params)
E_nn = np.array([energy(t, Hm) for t, Hm in zip(theta_nn, Hs)])
err_nn = 1000 * (E_nn - E_exact)
CHEM_ACC = 1.6                                                       # chemical accuracy, mHa (about 1 kcal/mol)
result = pd.DataFrame({"R (Å)": R, "set": np.where(train, "train", "unseen"), "HF error (mHa)": 1000 * (E_hf - E_exact),
                       "hybrid NN error (mHa)": err_nn, "theta NN": theta_nn, "theta VQE": theta_vqe})
display(result.round(4))
max_unseen = float(err_nn[~train].max())
n_within = int(np.sum(err_nn < CHEM_ACC))
'''),
        C('''
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(R, E_hf, "--", color="#B03A2E", label="Hartree–Fock (mean field)")
ax[0].plot(R, E_exact, color="0.4", lw=3, label="exact (full CI)")
ax[0].plot(R[~train], E_nn[~train], "o", mfc="white", color="#4B2A8C", label="hybrid NN, unseen R")
ax[0].plot(R[train], E_nn[train], "o", color="#E8711A", label="hybrid NN, training R")
ax[0].set_xlabel("bond length R (Å)"); ax[0].set_ylabel("energy (Ha)"); ax[0].legend(fontsize=8.5)
ax[1].plot(R, theta_vqe, color="0.4", lw=3, label="VQE angle at each R")
ax[1].plot(R, theta_nn, ":", color="#4B2A8C", lw=2, label="angle predicted by the network")
ax[1].set_xlabel("bond length R (Å)"); ax[1].set_ylabel("θ (radians)"); ax[1].legend(fontsize=9)
plt.tight_layout(); plt.show()
'''),
        I("""
The hybrid network learned the whole curve from 9 training bond lengths: on the 15 unseen bond lengths its largest error is
{{max_unseen}} mHa, and all {{n_within}} of 24 points are within **chemical accuracy** (1.6 mHa). Hartree–Fock, by contrast,
is off by {{hf_far}} mHa at 2.5 Å, where the bond is broken and two electrons sit on separate atoms. The angle θ grows from
{{th_short}} to {{th_long}} radians as the bond stretches: the stretched molecule needs more of the |0011⟩ configuration.
"""),
        TEACH("""
Stress what is *hybrid* here: the network's weights live on a classical computer; the energy and its derivative with respect to
θ come from the quantum circuit (here simulated); back-propagation glues the two. Then be honest: H₂ in a minimal basis is a
4-qubit, 1-parameter toy that a laptop solves exactly in a millisecond. The method matters for molecules like FeMoco, the
nitrogenase cofactor, estimated by Reiher et al. (2017) to need about 100 error-corrected logical qubits.
"""),
        M("## 4 · Check against PennyLane"),
        PIP_PL,
        HEAVY('''
import pennylane as qml
from pennylane import qchem
mol = qchem.Molecule(["H", "H"], np.array([[0, 0, 0], [0, 0, 0.7414]]) / 0.529177210903, unit="bohr")
H_pl, n_qubits = qchem.molecular_hamiltonian(mol)
H_pl_matrix = qml.matrix(H_pl, wire_order=range(n_qubits)).real
ham_diff = float(np.abs(H_pl_matrix - Hs[i_eq]).max())
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev)
def vqe_circuit(theta):
    qml.BasisState(np.array([1, 1, 0, 0]), wires=range(4))
    qml.DoubleExcitation(theta, wires=[0, 1, 2, 3])
    return qml.expval(H_pl)

pl_energy = float(vqe_circuit(theta_vqe[i_eq]))
print(f"PennyLane Hamiltonian vs saved file: max difference {ham_diff:.1e}")
print(f"PennyLane VQE energy at our angle: {pl_energy:.8f} Ha (ours {E_vqe[i_eq]:.8f})")
print(qml.draw(vqe_circuit, level="device")(0.2))
'''),
        X("Exercise 1 · Fewer training points",
          "Retrain the hybrid network on only 5 bond lengths (0.5, 0.9, 1.3, 1.7, 2.1 Å): copy the training cell, change the list, and report the largest error on the unseen points. Is it still within chemical accuracy?",
          '''
train = np.isin(np.round(R, 2), [____])
# ... then re-run the training cell above unchanged and print:
# print(f"largest unseen error: {err_nn[~train].max():.3f} mHa")
''',
          '''
train = np.isin(np.round(R, 2), [0.5, 0.9, 1.3, 1.7, 2.1])
rng = np.random.default_rng(0)
params = [rng.normal(0, 1, 6), np.zeros(6), rng.normal(0, 0.1, 6), 0.0]
m_ = [np.zeros_like(p, dtype=float) for p in params]; v_ = [np.zeros_like(p, dtype=float) for p in params]
H_train = [Hs[i] for i in np.where(train)[0]]
for step in range(1500):
    th, hidden = network(R[train], *params)
    dE = np.array([d_energy(t, Hm) for t, Hm in zip(th, H_train)]) / train.sum()
    dh = np.outer(dE, params[2]) * (1 - hidden ** 2)
    for i, g in enumerate([((R[train] - 1.3)[:, None] * dh).sum(0), dh.sum(0), hidden.T @ dE, dE.sum()]):
        m_[i] = 0.9 * m_[i] + 0.1 * g; v_[i] = 0.999 * v_[i] + 0.001 * g * g
        params[i] = params[i] - 0.02 * (m_[i] / (1 - 0.9 ** (step + 1))) / (np.sqrt(v_[i] / (1 - 0.999 ** (step + 1))) + 1e-8)
th5, _ = network(R, *params)
err5 = 1000 * (np.array([energy(t, Hm) for t, Hm in zip(th5, Hs)]) - E_exact)
print(f"largest unseen error with 5 training points: {err5[~train].max():.3f} mHa")
'''),
        M("""
## 5 · Take-home
- A molecule's energy becomes a sum of Pauli strings on qubits; VQE minimises ⟨ψ(θ)|H|ψ(θ)⟩ with a classical optimiser.
- A hybrid quantum-classical network puts a classical network in front of the circuit and learns θ(R) for a whole family of molecules.
- Gradients cross the quantum–classical boundary through the parameter-shift rule and the chain rule.
- H₂ is a toy; the payoff, if it comes, is in strongly correlated chemistry such as nitrogen fixation catalysts.
"""),
    ])
KEYS["5"] = {
    "hf_eq": "f'{E_hf[i_eq]:.4f}'", "vqe_eq": "f'{E_vqe[i_eq]:.4f}'", "ex_eq": "f'{E_exact[i_eq]:.4f}'",
    "corr_eq": "f'{1000 * (E_hf[i_eq] - E_exact[i_eq]):.1f}'", "vqe_err": "f'{vqe_err:.0e}'",
    "max_unseen": "f'{max_unseen:.3f}'", "n_within": "n_within", "hf_far": "f'{1000 * (E_hf[-1] - E_exact[-1]):.0f}'",
    "th_short": "f'{theta_vqe[0]:.2f}'", "th_long": "f'{theta_vqe[-1]:.2f}'", "ham_diff": "f'{ham_diff:.0e}'",
}
CHECKS["5"] = ["vqe_err < 1e-3", "max_unseen < 1.6", "n_within == 24", "ham_diff < 1e-6", "abs(pl_energy - E_vqe[i_eq]) < 1e-6"]
