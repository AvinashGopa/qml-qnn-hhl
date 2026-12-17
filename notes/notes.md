# 1 · Session on QML, QNN and HHL {#t-session}

This session explains how quantum computers are being used for machine learning (ML). It covers the
algorithms that started the field, such as the **HHL algorithm** for linear equations, and the models people actually run today:
**variational circuits** and **quantum neural networks (QNNs)**. We go all the way down to a neural network made of a
**single qubit** and finish with a **hybrid quantum-classical network** that computes the energy of a molecule. Every idea comes
with a notebook that you can run in Google Colab or in your browser.

<div class="flow-widget" data-flow="roadmap" data-caption="The ten topics of the session and how they connect"></div>

| No. | Topic | Practical |
|---|---|---|
| 1 | Session on QML, QNN, HHL (this overview) | |
| 2 | Introduction: qubits, gates, measurement | Notebook 1, sections 1–2 |
| 3 | Why quantum machine learning | Notebook 1, section 2 |
| 4 | Quantum models of ML algorithms (HHL, qPCA, QSVM) | Notebook 1, sections 3–6 |
| 5 | Variational quantum machine learning | Notebook 2 |
| 6 | Building neural networks in the quantum model | Notebook 2 |
| 7 | A single-qubit neural network | Notebook 3 |
| 8 | A single-qubit neural network for classification | Notebook 4 |
| 9 | Hybrid quantum-classical neural network for a molecular energy problem | Notebook 5 |
| 10 | Summary | all |

**What you will be able to do afterwards.** Write a qubit state and a gate as a vector and a matrix; explain why n qubits hold
$2^n$ amplitudes and why that does not automatically give faster learning; follow the five steps of HHL and state its conditions;
build, differentiate (parameter-shift rule) and train a variational circuit; show that a single-qubit re-uploading model is a
Fourier series; train a single-qubit classifier; and explain how a classical neural network and a quantum circuit are trained
together for a chemistry problem.

**A note on honesty.** Every quantum circuit in this session is **simulated** on an ordinary computer, without noise. Every
number quoted in these notes comes from the executed notebooks. Where a classical method does better, we say so.

# 2 · Introduction {#t-intro}

## 2.1 The qubit

A classical bit is 0 or 1. A **qubit** ([क्यूबिट]{.hi}) is a unit vector in a two-dimensional complex space,

$$|\psi\rangle = \alpha|0\rangle + \beta|1\rangle = \begin{pmatrix}\alpha\\ \beta\end{pmatrix}, \qquad |\alpha|^2 + |\beta|^2 = 1 .$$

The complex numbers $\alpha, \beta$ are **amplitudes** ([आयाम]{.hi}). A qubit that has both amplitudes non-zero is in a
**superposition** ([अध्यारोपण]{.hi}). Up to an unobservable global phase, every qubit state can be written with two angles,
$|\psi\rangle = \cos\frac{\theta}{2}|0\rangle + e^{i\phi}\sin\frac{\theta}{2}|1\rangle$, a point on the **Bloch sphere**: $|0\rangle$ at
the north pole, $|1\rangle$ at the south pole, equal superpositions on the equator.

## 2.2 Measurement

**Measurement** ([मापन]{.hi}) in the computational basis gives 0 with probability $|\alpha|^2$ and 1 with probability $|\beta|^2$
(the **Born rule**), and leaves the qubit in the state it reported. One run of a circuit is called a **shot**. To estimate a
probability we repeat the circuit many times; the estimate of an **expectation value** such as $\langle Z\rangle = P(0) - P(1)$ has
standard error $\sqrt{(1-\langle Z\rangle^2)/N_\text{shots}}$. Notebook 2 measures this directly: about {{2.sd100}} with 100
shots and {{2.sd10k}} with 10,000. Ten times the precision costs a hundred times the shots.

## 2.3 Gates

Gates are unitary matrices ($U^\dagger U = I$), so they preserve length and can be undone. The ones used in this session:

$$H = \frac{1}{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix},\quad
R_y(\theta) = \begin{pmatrix}\cos\frac\theta2 & -\sin\frac\theta2\\ \sin\frac\theta2 & \cos\frac\theta2\end{pmatrix},\quad
R_z(\theta) = \begin{pmatrix}e^{-i\theta/2} & 0\\ 0 & e^{i\theta/2}\end{pmatrix}.$$

$R_x, R_y, R_z$ rotate the Bloch vector by $\theta$ about the x, y and z axes; $R_\alpha(\theta) = e^{-i\theta\sigma_\alpha/2}$ where
$\sigma_\alpha$ is a Pauli matrix $X, Y$ or $Z$. A general single-qubit gate is $R_z(\omega)R_y(\theta)R_z(\phi)$ (three angles).

## 2.4 Many qubits and entanglement

n qubits are described by a vector of $2^n$ amplitudes, the tensor (Kronecker) product of the single-qubit spaces. The
two-qubit **CNOT** flips the target when the control is 1. A Hadamard followed by a CNOT turns $|00\rangle$ into the **Bell state**

$$|\Phi^+\rangle = \tfrac{1}{\sqrt2}\left(|00\rangle + |11\rangle\right),$$

which cannot be written as a product of two single-qubit states: it is **entangled** ([क्वांटम उलझाव]{.hi}). In Notebook 1, 1000
shots of this state gave {{1.n00}} × 00 and {{1.n11}} × 11 and never 01 or 10. Neither qubit has a definite value, yet their results
always agree.

## 2.5 Interference

Amplitudes, unlike probabilities, can cancel. $H|0\rangle = (|0\rangle + |1\rangle)/\sqrt2$ is a fair coin, but $HH|0\rangle = |0\rangle$:
the two routes to $|1\rangle$ have amplitudes $+\frac12$ and $-\frac12$ and cancel. **Interference** ([व्यतिकरण]{.hi}) is the engine of
every quantum algorithm: the circuit is arranged so that wrong answers cancel and right answers add up.

## 2.6 A short history

- **1981–82**: Feynman argues that nature, being quantum, should be simulated by quantum machines (published 1982, *Int. J. Theor. Phys.* 21:467).
- **1985**: Deutsch describes a universal quantum computer.
- **1994**: Shor's factoring algorithm; **1996**: Grover's search.
- **2009**: Harrow, Hassidim and Lloyd publish **HHL**, a quantum algorithm for linear systems. Quantum machine learning takes off.
- **2014**: the **variational quantum eigensolver** (Peruzzo et al.) and **QAOA** (Farhi et al.) start the variational era.
- **2017**: the review "Quantum machine learning" by Biamonte et al. in *Nature*; IBM and others offer cloud quantum processors.
- **2018**: Preskill names the **NISQ** era (noisy intermediate-scale quantum); McClean et al. describe **barren plateaus**.
- **2019**: Tang shows a classical "quantum-inspired" algorithm that matches a celebrated QML speed-up (dequantisation).
- **2024–25**: Google's Willow chip shows error rates falling below threshold as the code grows; error-corrected machines are still in the future.

# 3 · Why quantum machine learning? {#t-why}

## 3.1 Three hopes

1. **Huge state spaces.** n qubits carry $2^n$ amplitudes. 50 qubits already correspond to {{1.gb50}} GB of classical memory
   (Notebook 1), about 18 petabytes. A quantum computer might act on vectors that no classical computer can even store.
2. **Fast linear algebra.** Much of ML is linear algebra: solving $A\mathbf{x}=\mathbf{b}$ (regression), eigen-decomposition (PCA),
   kernel matrices (SVM). HHL and its relatives promise these in time polynomial in $\log N$ instead of $N$, under conditions.
3. **Quantum data.** Some data are quantum to begin with: the states of molecules, materials and quantum sensors. A quantum model
   may read them without first converting them into ordinary numbers. Huang et al. (2021, 2022) showed rigorous advantages of this
   kind for learning from quantum experiments.

## 3.2 Four kinds of quantum machine learning

| | classical algorithm | quantum algorithm |
|---|---|---|
| **classical data** | ordinary ML | quantum algorithms on classical data (HHL regression, QSVM, QNN on images, crops, weather) |
| **quantum data** | ML that helps physics (classifying phases, controlling experiments) | quantum algorithms on quantum data (molecules, sensors) |

Most of this session is in the top-right box, which is also where advantage is hardest to prove.

## 3.3 The fine print

- **Loading.** Writing N classical numbers into amplitudes can itself take time of order N, which erases an exponential speed-up.
- **Readout.** The answer is a quantum state. Each measurement gives a few bits; learning all $2^n$ amplitudes needs exponentially
  many shots. Speed-ups survive only if you need a summary of the answer. Notebook 1 needed about {{1.runs_needed}} circuit runs to read
  two numbers to one decimal place.
- **Conditioning and sparsity.** HHL's cost grows with the condition number κ and the sparsity of A.
- **Dequantisation.** Tang (2019) and later work found classical sampling algorithms that match several claimed QML speed-ups
  when the classical computer has the same kind of data access.
- **Noise.** Today's NISQ machines have hundreds to a thousand-odd qubits but error rates that limit circuits to a few thousand
  gates. HHL on real problems needs error-corrected, fault-tolerant machines.
- **Trainability.** Variational models can suffer from barren plateaus (Section 5.5).

Aaronson's short essay "Read the fine print" (2015) lists these conditions for HHL-type algorithms, and they remain the test to apply to any QML claim.

> **Common misconception.** "A quantum computer tries all answers in parallel and picks the best." It does not. A measurement
> returns one random outcome. Advantage comes only from arranging interference so that useful outcomes become likely.

# 4 · Quantum models of ML algorithms {#t-models}

The first wave of QML (2009–2016) translated core ML subroutines into quantum algorithms that assume a large, error-corrected
quantum computer.

| Classical task | Quantum model | Key reference | Claimed speed-up (under conditions) |
|---|---|---|---|
| Linear systems, least squares | **HHL**; quantum data fitting | Harrow, Hassidim & Lloyd 2009; Wiebe, Braun & Lloyd 2012 | exponential in N |
| Principal component analysis | **quantum PCA** | Lloyd, Mohseni & Rebentrost 2014 | exponential in N |
| Support vector machine | **quantum SVM** | Rebentrost, Mohseni & Lloyd 2014 | exponential in N |
| Clustering, nearest neighbour | Grover-type distance estimation | Lloyd, Mohseni & Rebentrost 2013 | up to exponential |
| Kernel methods | **quantum kernels** (feature maps on circuits) | Havlíček et al. 2019 | not proven for classical data |
| Boltzmann machines | **quantum Boltzmann machine** | Amin et al. 2018 | sampling-based |

## 4.1 The HHL algorithm

**Problem.** Given a Hermitian $N\times N$ matrix $A$ and a vector $\mathbf b$, prepare the quantum state
$|x\rangle \propto A^{-1}|b\rangle$. (Non-Hermitian $A$ is handled by solving with
$\begin{pmatrix}0&A\\A^\dagger&0\end{pmatrix}$ instead.)

**Idea.** Expand $|b\rangle$ in the eigenvectors $|u_j\rangle$ of $A$ (eigenvalues $\lambda_j$):

$$|b\rangle = \sum_j \beta_j |u_j\rangle \quad\Longrightarrow\quad |x\rangle \propto A^{-1}|b\rangle = \sum_j \frac{\beta_j}{\lambda_j}|u_j\rangle .$$

HHL divides each component by its eigenvalue inside the amplitudes.

![The HHL circuit. Double line = the n-qubit clock register. The ancilla rotation carries the division by the eigenvalue.](fig/hhl_circuit.png){width=100%}

**The five steps.**

1. **Load** $|b\rangle$ into $\log_2 N$ qubits.
2. **Quantum phase estimation (QPE).** Hadamards on an n-qubit clock register, then controlled $U^{2^k}$ with $U = e^{iAt}$, then the
   inverse quantum Fourier transform. Because $U|u_j\rangle = e^{i\lambda_j t}|u_j\rangle$, the clock ends up holding the n-bit number
   $m_j \approx \lambda_j t\, 2^n / 2\pi$:
   $$\sum_j \beta_j |u_j\rangle|0\rangle_\text{clock} \;\to\; \sum_j \beta_j |u_j\rangle|\tilde\lambda_j\rangle_\text{clock}.$$
3. **Controlled rotation.** An ancilla qubit is rotated, conditioned on the clock, to
   $\sqrt{1 - C^2/\tilde\lambda_j^2}\,|0\rangle + \frac{C}{\tilde\lambda_j}|1\rangle$, where $C \le \min_j|\lambda_j|$ is a constant.
4. **Uncompute.** Inverse QPE returns the clock to $|0\cdots0\rangle$.
5. **Post-select.** Measure the ancilla. If it reads 1 (probability $\sum_j |C\beta_j/\lambda_j|^2$), the system register holds
   $\sum_j (\beta_j/\lambda_j)|u_j\rangle \propto |x\rangle$. Otherwise repeat.

**Cost.** For an s-sparse A with condition number $\kappa = |\lambda|_{\max}/|\lambda|_{\min}$ and target error ε, the original algorithm
runs in time about $O(\log N\, s^2\kappa^2/\varepsilon)$, against roughly $O(N s\kappa\log(1/\varepsilon))$ for the classical conjugate-gradient
method. Childs, Kothari and Somma (2017) improved the ε-dependence to polylogarithmic.

**Worked example (Notebook 1): a fertiliser blend.** Supply 100 kg N and 50 kg P₂O₅ per hectare from DAP (18-46-0) and urea (46-0-0):

$$\underbrace{\begin{pmatrix}0.18 & 0.46\\ 0.46 & 0\end{pmatrix}}_{A}
\begin{pmatrix}\text{DAP}\\ \text{urea}\end{pmatrix} = \begin{pmatrix}100\\ 50\end{pmatrix}.$$

A happens to be symmetric, with eigenvalues {{1.lam1}} and {{1.lam2}} (κ = {{1.kappa}}). The classical answer is {{1.dap}} kg DAP
and {{1.urea}} kg urea. Our NumPy HHL, checked against Qiskit to {{1.qiskit_diff}}, gives:

| clock qubits | fidelity with the true direction of x | success probability |
|---|---|---|
| 2 | {{1.fid2}} | {{1.p2}} |
| 4 | {{1.fid4}} | {{1.p4}} |
| 5 | {{1.fid5}} | {{1.p5}} |
| 9 | {{1.fid9}} | {{1.p9}} |

More clock qubits give a more precise eigenvalue but a smaller success probability, because $C$ must be as small as the smallest
eigenvalue the clock can represent. Even this 5-qubit instance needs {{1.n_cx}} CNOTs once compiled to hardware gates.

> **Common misconception.** "HHL solves linear equations exponentially faster, so quantum regression is exponentially faster."
> HHL returns $|x\rangle$, not x. Reading x out, loading b in, and a large κ can each remove the speed-up.

## 4.2 Quantum PCA, quantum SVM and quantum kernels

**Quantum PCA** (Lloyd, Mohseni & Rebentrost 2014) uses many copies of a density matrix ρ (the data's covariance, normalised)
to apply $e^{-i\rho t}$, then phase estimation to reveal ρ's largest eigenvalues and eigenvectors.

**Quantum SVM** (Rebentrost, Mohseni & Lloyd 2014) solves the least-squares SVM's linear system with HHL.

**Quantum kernels** (Havlíček et al. 2019) map a data point to a state $|\phi(\mathbf x)\rangle = U(\mathbf x)|0\rangle$ and
use the overlap $k(\mathbf x,\mathbf x') = |\langle\phi(\mathbf x')|\phi(\mathbf x)\rangle|^2$, estimated by running
$U^\dagger(\mathbf x')U(\mathbf x)$ and counting how often all qubits return to 0, as the kernel of an ordinary SVM.
Kernels like these can be run on today's machines; a provable advantage on classical data has not been shown.

# 5 · Variational quantum machine learning {#t-variational}

## 5.1 The idea

Algorithms like HHL need error-corrected machines. **Variational quantum algorithms** (Peruzzo et al. 2014; McClean et al. 2016;
review by Cerezo et al. 2021) are built for today's noisy ones: a short **parameterised quantum circuit** (PQC, also called an
**ansatz**) is run on the quantum computer, and a classical optimiser tunes its angles.

![The variational loop. Shaded boxes run on the quantum computer; the cost and the optimiser are classical.](fig/vqa_loop.png){width=92%}

A variational model is

$$f_{\boldsymbol\theta}(\mathbf x) = \langle 0|\, S(\mathbf x)^\dagger U(\boldsymbol\theta)^\dagger\, O\, U(\boldsymbol\theta) S(\mathbf x)\,|0\rangle ,$$

with an **encoding** circuit $S(\mathbf x)$, a **trainable** circuit $U(\boldsymbol\theta)$ and an observable $O$ (for example $Z$ on one
qubit). Training minimises a cost, e.g. $\mathcal L(\boldsymbol\theta) = \frac1n\sum_i \big(f_{\boldsymbol\theta}(\mathbf x_i) - y_i\big)^2$.
The same loop gives **VQE** (O = a molecule's Hamiltonian, no data), **QAOA** (O = a cost function of an optimisation problem) and
**variational classifiers** (Benedetti et al. 2019; Schuld et al. 2020).

## 5.2 Encoding data ([विशेषता कूटन]{.hi})

| Encoding | How | Qubits for d features | Note |
|---|---|---|---|
| Basis | bit string → $|x_1x_2\ldots\rangle$ | d (binary) | only for discrete data |
| Angle | $R_y(x_k)$ on qubit k | d | simplest; used in Notebooks 2–4 |
| Amplitude | the normalised vector as amplitudes | $\log_2 d$ | compact, but costly to prepare |
| Re-uploading | encode again in every layer | any | gives expressive power (Section 7) |

## 5.3 Gradients: the parameter-shift rule

A quantum computer does not let us see the amplitudes, so we cannot back-propagate through them. For a gate $e^{-i\theta P/2}$ with
a Pauli generator P (all of $R_x, R_y, R_z$), the expectation is a sinusoid, $f(\theta) = a + b\cos\theta + c\sin\theta$, and
therefore exactly

$$\frac{\partial f}{\partial\theta} = \frac{f(\theta + \frac\pi2) - f(\theta - \frac\pi2)}{2}$$

(Mitarai et al. 2018; Schuld et al. 2019). Two extra circuit runs per parameter give an exact derivative. In Notebook 2 it agreed
with a finite difference to {{2.shift_err}}. The price: a model with P parameters needs 2P circuit runs per data point per gradient step,
each estimated from many shots.

## 5.4 Training and an honest comparison

Notebook 2 trains a 2-qubit QNN with 1 to 4 layers on the two-moons data set (280 training, 120 test points):

| Model | Test accuracy |
|---|---|
| QNN, 1 layer (4 parameters) | {{2.acc1}} |
| QNN, 4 layers (16 parameters) | {{2.acc4}} |
| Logistic regression | {{2.acc_lr}} |
| Neural network, 4 hidden units | {{2.acc_mlp}} |
| SVM, RBF kernel | {{2.acc_svm}} |

![Left: training loss of the QNN with 1–4 layers. Right: decision regions of the 4-layer QNN on the test points.](fig/nb2_1.png){width=95%}

## 5.5 Barren plateaus ([बंजर पठार]{.hi})

McClean et al. (2018) proved that for random, deep enough circuits the gradient's variance shrinks exponentially with the number of
qubits. The landscape becomes flat almost everywhere and shot noise swamps the signal. Notebook 2 measures it for random RY + CNOT
circuits of depth 40: variance {{2.bp2}} at 2 qubits and {{2.bp10}} at 10 qubits, about {{2.bp_ratio}}× smaller for every two qubits
added.

![Variance of a gradient component over random circuits, against the number of qubits (log scale).](fig/nb2_2.png){width=55%}

Ways out: shallow, problem-inspired circuits; local rather than global cost functions; good initialisation; layer-wise training. The
same structure that avoids barren plateaus can also make a model easy to simulate classically (Cerezo et al. 2025), which is
an open debate.

# 6 · Building neural networks in the quantum model {#t-qnn}

## 6.1 The analogy

| Classical neural network | Quantum neural network |
|---|---|
| input vector x | encoding circuit $S(\mathbf x)$ (angles, amplitudes) |
| weights and biases | rotation angles θ (and data weights w) |
| layer: $\sigma(W\mathbf x + \mathbf b)$ | layer: encoding + trainable rotations + entangling gates |
| non-linear activation σ | none inside the circuit (unitary = linear); non-linearity in x comes from encoding and re-uploading, and from measurement |
| output neuron | expectation value $\langle O\rangle$ |
| back-propagation | parameter-shift rule (+ classical back-propagation in hybrid models) |
| millions of parameters | tens to hundreds (NISQ) |

Farhi and Neven (2018) proposed QNNs for classification on near-term processors; Cong, Choi and Lukin (2019) designed the
**quantum convolutional neural network** (QCNN), with convolution and pooling layers made of two-qubit gates.

## 6.2 Where does the non-linearity come from?

Quantum evolution is linear in the state, but the model is **not linear in the data**: $R_y(x)$ contains $\cos(x/2)$ and $\sin(x/2)$,
and the output is quadratic in the amplitudes. Each time the data are uploaded, more products of sines and cosines appear.
Schuld, Sweke and Meyer (2021) showed that any such model is a **Fourier series**:

$$f_{\boldsymbol\theta}(x) = \sum_{\omega\in\Omega} c_\omega(\boldsymbol\theta)\, e^{i\omega x},$$

where the frequency set Ω is fixed by the encoding (for $R_z(x)$ uploaded L times, $\Omega = \{-L,\ldots,L\}$) and the trainable
circuit only sets the coefficients $c_\omega$. Encoding decides *what* a QNN can represent; training decides *which* of those functions it picks.

## 6.3 Design choices

- **Width** (qubits) and **depth** (layers): more of either adds expressive power, but also noise and the risk of barren plateaus.
- **Entanglement**: needed to couple features, but not automatically useful (Exercise 2 of Notebook 2 removes it).
- **Observable**: one qubit's ⟨Z⟩ for binary classification; several qubits or a weighted sum for regression or many classes.
- **Hybrid layers**: QNN layers can sit inside a classical network (PennyLane's `qml.qnn`, Qiskit Machine Learning), as in Section 9.

> **Common misconception.** "More qubits make a QNN more powerful, so bigger is better." Beyond a point, more qubits and depth make
> it untrainable (barren plateaus) and noisier. Abbas et al. (2021) and others study when QNN capacity actually helps.

# 7 · A single-qubit neural network {#t-single}

## 7.1 Data re-uploading

A single qubit cannot hold more than two amplitudes, so how can it be a neural network? Pérez-Salinas, Cervera-Lierta, Gil-Fuster and
Latorre (2020) showed that **re-uploading** the data many times makes one qubit a universal approximator, just as one hidden
layer with enough neurons makes a classical network universal.

![The single-qubit neural network of Notebook 3: trainable rotations $W$ between repeated uploads $S(x) = R_z(x)$.](fig/reupload_circuit.png){width=95%}

$$f(x) = \langle 0|\,W_0^\dagger S(x)^\dagger W_1^\dagger \cdots W_L^\dagger\, Z\, W_L \cdots W_1 S(x) W_0\,|0\rangle ,\qquad
S(x) = R_z(x) = \mathrm{diag}\!\left(e^{-ix/2}, e^{ix/2}\right).$$

## 7.2 Why it is a Fourier series

Each upload multiplies an amplitude by $e^{\pm ix/2}$. After L uploads the amplitudes contain $e^{ikx/2}$ with
$k\in\{-L,\ldots,L\}$; ⟨Z⟩ multiplies an amplitude by a complex conjugate, so frequencies $(k-k')/2$ up to L appear, in whole
numbers. Hence

$$f(x) = c_0 + \sum_{k=1}^{L}\big(a_k\cos kx + b_k\sin kx\big),$$

a trigonometric polynomial of degree L whose coefficients are set (with constraints) by the $3(L+1)$ angles.

## 7.3 Worked example: Nagpur's year (Notebook 3)

Mean daily maximum temperature at Nagpur, 2001–2025 (NASA POWER), for each day of the year: from {{3.tmax_lo}} °C in winter to
{{3.tmax_hi}} °C around day {{3.hottest}}, with a dip when the monsoon arrives and a small bump in October. The day of the year is
encoded as $x = 2\pi(\text{day}-1)/365$.

![Nagpur mean Tmax (grey) and the single-qubit network with L = 1, 2 and 4 uploads.](fig/nb3_2.png){width=92%}

| Uploads L | Qubit parameters | Qubit RMSE (°C) | Best Fourier series of degree L (°C) |
|---|---|---|---|
| 1 | 6 | {{3.q1}} | {{3.f1}} |
| 2 | 9 | {{3.q2}} | {{3.f2}} |
| 4 | 15 | {{3.q4}} | {{3.f4}} |

One upload draws only the annual wave; two catch the monsoon dip; four reach {{3.q4}} °C. The qubit matches but never beats the
classical Fourier fit of the same degree, because it *is* such a fit, and it uses more parameters. Training can also stall: one of
four random starts with L = 4 stopped at {{3.w4}} °C.

# 8 · A single-qubit neural network for classification {#t-classify}

## 8.1 The model

For classification, each layer applies a general rotation whose angles depend linearly on the features, like a neuron's
pre-activation:

$$|\psi(\mathbf x)\rangle = \prod_{l=L}^{1} U_3\!\left(\mathbf w_l\odot\mathbf x + \mathbf b_l\right)|0\rangle ,\qquad
p(\text{class }1\mid\mathbf x) = |\langle 1|\psi(\mathbf x)\rangle|^2 ,$$

with $U_3(\theta,\phi,\lambda) = \begin{pmatrix}\cos\frac\theta2 & -e^{i\lambda}\sin\frac\theta2\\ e^{i\phi}\sin\frac\theta2 & e^{i(\phi+\lambda)}\cos\frac\theta2\end{pmatrix}$.
Up to three features fit in one layer; each layer has 6 parameters. The probability is the **fidelity** with the class-1 state
$|1\rangle$; Pérez-Salinas et al. (2020) also used more classes by placing target states far apart on the Bloch sphere.

**Training.** Cross-entropy loss. For a bias the parameter-shift rule applies directly. For a weight the angle is $a = wx + b$, so
$\partial p/\partial w = x\,\partial p/\partial a$: the same two shifted runs, multiplied by x.

**Why one layer is not enough.** From $|0\rangle$ a single $U_3(\theta,\phi,\lambda)$ gives $p_1 = \sin^2(\theta/2)$: the phases φ and λ do
not change the probabilities, so only the first feature matters. Depth is what lets the features interact.

## 8.2 Results (Notebook 4)

![Decision regions of the single-qubit classifier on the circle test with 1, 2 and 6 layers (dashed: the true circle).](fig/nb4_1.png){width=100%}

| Task | 1 layer | deeper | classical |
|---|---|---|---|
| Circle (inside vs outside) | {{4.c1}} | {{4.c2}} (L = 2), {{4.c6}} (L = 6) | SVM {{4.csvm}} |
| Rice vs jute (temperature, humidity, rainfall; 5 splits) | {{4.r1}} | {{4.r4}} (L = 4) | logistic {{4.rlr}}, SVM {{4.rsvm}}, random forest {{4.rrf}} |

A single qubit learns a real agricultural decision, but classical classifiers are better and need no circuit runs.

# 9 · Hybrid quantum-classical neural network for a molecular energy problem {#t-hybrid}

## 9.1 Why molecules?

Nitrogen fertiliser starts with the Haber–Bosch reaction $\mathrm{N_2 + 3H_2 \to 2NH_3}$, which runs at high temperature and
pressure on hydrogen made from natural gas. Nature does the same at room temperature with the nitrogenase enzyme, whose FeMoco cofactor is too strongly correlated
for exact classical methods; Reiher et al. (2017) estimated that a fault-tolerant quantum computer with about a hundred logical qubits
could study its reaction mechanism. Chemistry is where most researchers expect the first useful quantum advantage.

## 9.2 From molecule to qubits

1. **Born–Oppenheimer**: fix the nuclei (bond length R) and solve for the electrons.
2. **Basis set**: STO-3G gives H₂ two spatial orbitals, i.e. **4 spin orbitals**.
3. **Second quantisation and the Jordan–Wigner mapping**: one qubit per spin orbital (1 = occupied). The electronic Hamiltonian
   ([हैमिल्टनी]{.hi}) becomes a weighted sum of Pauli strings,
   $$H(R) = \sum_k c_k(R)\,P_k ,\qquad P_k \in \{I,X,Y,Z\}^{\otimes 4},$$
   15 terms for H₂ (computed with PennyLane for 24 bond lengths).
4. **Variational principle**: for any state, $E(\theta) = \langle\psi(\theta)|H|\psi(\theta)\rangle \ge E_0$, so minimising E approaches the ground state.

## 9.3 VQE for H₂

The Hartree–Fock state $|1100\rangle$ puts both electrons in the bonding orbital. One **double-excitation** gate gives

$$|\psi(\theta)\rangle = \cos\tfrac\theta2\,|1100\rangle - \sin\tfrac\theta2\,|0011\rangle ,$$

which contains the exact ground state of H₂ in this basis. At R = 0.7414 Å: Hartree–Fock {{5.hf_eq}} Ha, VQE {{5.vqe_eq}} Ha, exact
{{5.ex_eq}} Ha. The {{5.corr_eq}} mHa difference is the **correlation energy**. At 2.5 Å Hartree–Fock is off by {{5.hf_far}} mHa
because the broken bond leaves one electron on each atom, which a mean field cannot describe.

## 9.4 The hybrid network

Instead of a separate VQE at every bond length, a classical network predicts the circuit's angle from the geometry (the idea of
**meta-VQE**, Cervera-Lierta, Kottmann & Aspuru-Guzik 2021):

![The hybrid quantum-classical network. Shaded: quantum computer; white: classical computer.](fig/hybrid_loop.png){width=92%}

$$\theta(R) = \mathbf w_2^\top \tanh\!\big(\mathbf w_1 (R - 1.3) + \mathbf b_1\big) + b_2 ,\qquad
\mathcal L(\mathbf w) = \frac{1}{|T|}\sum_{R\in T} E\big(\theta(R); R\big),$$

$$\frac{\partial\mathcal L}{\partial \mathbf w} = \frac{1}{|T|}\sum_{R\in T}
\underbrace{\frac{\partial E}{\partial\theta}}_{\text{parameter shift (quantum)}}\;
\underbrace{\frac{\partial\theta}{\partial\mathbf w}}_{\text{back-propagation (classical)}} .$$

Trained on 9 bond lengths (0.5, 0.7, …, 2.1 Å), the 19-weight network gave the whole curve: largest error on the 15 unseen bond
lengths {{5.max_unseen}} mHa, and {{5.n_within}} of 24 points within **chemical accuracy** (1.6 mHa ≈ 1 kcal/mol). The learned angle
grows from {{5.th_short}} rad at 0.3 Å to {{5.th_long}} rad at 2.5 Å: a stretched bond needs more of $|0011\rangle$.

![Left: energy of H₂ against bond length: Hartree–Fock, exact, and the hybrid network at training and unseen bond lengths. Right: the angle predicted by the network against the VQE angle.](fig/nb5_1.png){width=100%}

> **Keep it in proportion.** H₂ in a minimal basis is a 4-qubit, one-parameter problem that a laptop solves exactly in a
> millisecond. The value of the exercise is the method: how gradients flow across the quantum–classical boundary.

# 10 · Summary {#t-summary}

| Topic | Key idea | What the notebooks showed |
|---|---|---|
| Introduction | qubits = unit vectors; gates = unitaries; measurement = sampling | Bell state: only 00 and 11 |
| Why QML | $2^n$ amplitudes, fast linear algebra, quantum data; but loading, readout, noise | 50 qubits ≈ 18 PB of classical memory |
| Quantum ML algorithms | HHL divides by eigenvalues inside amplitudes | fertiliser blend solved; success probability falls as precision rises |
| Variational QML | PQC + classical optimiser; parameter-shift gradients | exact gradients; 4-layer QNN {{2.acc4}} vs SVM {{2.acc_svm}} |
| Building QNNs | layers of encoding + rotations + entanglement | barren plateau: variance falls with qubits |
| Single-qubit NN | re-uploading = Fourier series | Nagpur Tmax: equals the best Fourier fit |
| Single-qubit classifier | $U_3(\mathbf w\odot\mathbf x+\mathbf b)$ layers, fidelity readout | rice vs jute {{4.r4}} vs SVM {{4.rsvm}} |
| Hybrid NN for molecules | classical network → circuit angle; chain rule across the boundary | H₂ within chemical accuracy at all 24 bond lengths |

**Take-home messages.**

1. Quantum machine learning has two families: **fault-tolerant algorithms** (HHL, qPCA, QSVM), with proven speed-ups under strict
   conditions, and **variational models** (QNNs, VQE), which run on today's machines and have no proven advantage on classical data.
2. A QNN is a parameterised circuit trained by a classical optimiser; its expressive power is set by the **encoding**, and its
   trainability is limited by **shot noise** and **barren plateaus**.
3. Even one qubit is a non-trivial model, and seeing it as a Fourier series removes much of the mystery.
4. The most promising near-term direction is **hybrid**: a classical network and a quantum circuit trained together, applied to
   problems that are quantum to begin with, such as chemistry.
5. Judge every claim with the same questions: simulated or hardware? noiseless or noisy? compared with a tuned classical baseline?
   how is the data loaded and the answer read out?

## English–Hindi glossary

| English | Hindi |
|---|---|
| Qubit | [क्यूबिट]{.hi} |
| Amplitude | [आयाम]{.hi} |
| Probability | [प्रायिकता]{.hi} |
| Superposition | [अध्यारोपण]{.hi} |
| Entanglement | [क्वांटम उलझाव]{.hi} |
| Interference | [व्यतिकरण]{.hi} |
| Measurement | [मापन]{.hi} |
| Quantum gate / circuit | [क्वांटम गेट / परिपथ]{.hi} |
| Noise | [रव (शोर)]{.hi} |
| Hamiltonian | [हैमिल्टनी]{.hi} |
| Hybrid quantum-classical | [संकर क्वांटम-शास्त्रीय]{.hi} |
| Feature encoding | [विशेषता कूटन]{.hi} |
| Variational circuit | [परिवर्तनशील परिपथ]{.hi} |
| Classifier | [वर्गीकारक]{.hi} |
| Barren plateau | [बंजर पठार]{.hi} |
| Quantum advantage | [क्वांटम लाभ]{.hi} |

## Check yourself

1. Write the state after $R_y(\pi/2)$ acts on $|0\rangle$. What are $P(0)$ and $\langle Z\rangle$?
2. Why does HHL need the ancilla measurement to give 1, and what sets the probability that it does?
3. Name three conditions under which HHL's exponential speed-up holds.
4. Derive the parameter-shift rule for $f(\theta) = \langle 0|R_y(\theta)^\dagger Z R_y(\theta)|0\rangle = \cos\theta$.
5. A single-qubit model uploads $R_z(x)$ three times. Which frequencies can its output contain?
6. Why can a one-layer single-qubit classifier starting from $|0\rangle$ use only one feature?
7. In the hybrid network for H₂, which part of the gradient comes from the quantum computer and which from the classical computer?

## References

- Aaronson S (2015) Read the fine print. *Nature Physics* 11:291–293.
- Abbas A, Sutter D, Zoufal C, Lucchi A, Figalli A, Woerner S (2021) The power of quantum neural networks. *Nature Computational Science* 1:403–409.
- Amin MH, Andriyash E, Rolfe J, Kulchytskyy B, Melko R (2018) Quantum Boltzmann machine. *Physical Review X* 8:021050.
- Benedetti M, Lloyd E, Sack S, Fiorentini M (2019) Parameterized quantum circuits as machine learning models. *Quantum Science and Technology* 4:043001.
- Biamonte J, Wittek P, Pancotti N, Rebentrost P, Wiebe N, Lloyd S (2017) Quantum machine learning. *Nature* 549:195–202.
- Cerezo M, Arrasmith A, Babbush R, Benjamin SC, et al. (2021) Variational quantum algorithms. *Nature Reviews Physics* 3:625–644.
- Cerezo M, et al. (2025) Does provable absence of barren plateaus imply classical simulability? *Nature Communications* 16:7907.
- Cervera-Lierta A, Kottmann JS, Aspuru-Guzik A (2021) Meta-variational quantum eigensolver: learning energy profiles of parameterized Hamiltonians for quantum simulation. *PRX Quantum* 2:020329.
- Childs AM, Kothari R, Somma RD (2017) Quantum algorithm for systems of linear equations with exponentially improved dependence on precision. *SIAM Journal on Computing* 46:1920–1950.
- Cong I, Choi S, Lukin MD (2019) Quantum convolutional neural networks. *Nature Physics* 15:1273–1278.
- Farhi E, Neven H (2018) Classification with quantum neural networks on near term processors. arXiv:1802.06002.
- Feynman RP (1982) Simulating physics with computers. *International Journal of Theoretical Physics* 21:467–488.
- Harrow AW, Hassidim A, Lloyd S (2009) Quantum algorithm for linear systems of equations. *Physical Review Letters* 103:150502.
- Havlíček V, Córcoles AD, Temme K, Harrow AW, Kandala A, Chow JM, Gambetta JM (2019) Supervised learning with quantum-enhanced feature spaces. *Nature* 567:209–212.
- Huang H-Y, Broughton M, Mohseni M, Babbush R, Boixo S, Neven H, McClean JR (2021) Power of data in quantum machine learning. *Nature Communications* 12:2631.
- Huang H-Y, Broughton M, Cotler J, Chen S, et al. (2022) Quantum advantage in learning from experiments. *Science* 376:1182–1186.
- Lloyd S, Mohseni M, Rebentrost P (2013) Quantum algorithms for supervised and unsupervised machine learning. arXiv:1307.0411.
- Lloyd S, Mohseni M, Rebentrost P (2014) Quantum principal component analysis. *Nature Physics* 10:631–633.
- McClean JR, Romero J, Babbush R, Aspuru-Guzik A (2016) The theory of variational hybrid quantum-classical algorithms. *New Journal of Physics* 18:023023.
- McClean JR, Boixo S, Smelyanskiy VN, Babbush R, Neven H (2018) Barren plateaus in quantum neural network training landscapes. *Nature Communications* 9:4812.
- Mitarai K, Negoro M, Kitagawa M, Fujii K (2018) Quantum circuit learning. *Physical Review A* 98:032309.
- Pérez-Salinas A, Cervera-Lierta A, Gil-Fuster E, Latorre JI (2020) Data re-uploading for a universal quantum classifier. *Quantum* 4:226.
- Peruzzo A, McClean J, Shadbolt P, Yung M-H, Zhou X-Q, Love PJ, Aspuru-Guzik A, O'Brien JL (2014) A variational eigenvalue solver on a photonic quantum processor. *Nature Communications* 5:4213.
- Preskill J (2018) Quantum computing in the NISQ era and beyond. *Quantum* 2:79.
- Rebentrost P, Mohseni M, Lloyd S (2014) Quantum support vector machine for big data classification. *Physical Review Letters* 113:130503.
- Reiher M, Wiebe N, Svore KM, Wecker D, Troyer M (2017) Elucidating reaction mechanisms on quantum computers. *Proceedings of the National Academy of Sciences* 114:7555–7560.
- Schuld M, Petruccione F (2018) *Supervised Learning with Quantum Computers*. Springer, Cham.
- Schuld M, Bergholm V, Gogolin C, Izaac J, Killoran N (2019) Evaluating analytic gradients on quantum hardware. *Physical Review A* 99:032331.
- Schuld M, Bocharov A, Svore KM, Wiebe N (2020) Circuit-centric quantum classifiers. *Physical Review A* 101:032308.
- Schuld M, Sweke R, Meyer JJ (2021) Effect of data encoding on the expressive power of variational quantum-machine-learning models. *Physical Review A* 103:032430.
- Tang E (2019) A quantum-inspired classical algorithm for recommendation systems. *Proceedings of the 51st Annual ACM SIGACT Symposium on Theory of Computing*, 217–228.
- Wiebe N, Braun D, Lloyd S (2012) Quantum algorithm for data fitting. *Physical Review Letters* 109:050505.

**Data.** NASA POWER daily weather for Nagpur (NASA Langley Research Center); Crop Recommendation dataset (Ingle 2020, Kaggle);
H₂ Hamiltonians computed with PennyLane quantum chemistry.
