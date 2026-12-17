"""Prepare the small data files the notebooks read (run once; outputs go to data/).

  data/h2_hamiltonians.json        qubit Hamiltonians of H2 (STO-3G, Jordan-Wigner, 4 qubits) at 23 bond lengths,
                                   computed with PennyLane quantum chemistry, with Hartree-Fock and exact (full CI) energies
  data/nagpur_tmax_seasonal.csv    mean daily maximum temperature at Nagpur for each day of the year, 2001-2025
                                   (NASA POWER daily data, copied from the speaker's case study 1)

    ../.venv/bin/python scripts/make_data.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml
from pennylane import qchem

ROOT = Path(__file__).resolve().parents[1]
Q = ROOT.parent
ANG2BOHR = 1 / 0.529177210903


def h2_terms(R):
    mol = qchem.Molecule(["H", "H"], np.array([[0, 0, 0], [0, 0, R]], dtype=float) * ANG2BOHR, unit="bohr")
    H, n = qchem.molecular_hamiltonian(mol)
    coeffs, ops = H.terms()
    terms = {}
    for c, op in zip(coeffs, ops):
        word = ["I"] * n
        pw = list(op.pauli_rep.keys())
        assert len(pw) == 1
        cc = complex(list(op.pauli_rep.values())[0]) * complex(c)
        for wire, letter in pw[0].items():
            word[wire] = letter
        key = "".join(word)
        terms[key] = terms.get(key, 0) + cc.real
        assert abs(cc.imag) < 1e-12
    M = H.sparse_matrix(wire_order=range(n)).toarray()
    exact = float(np.linalg.eigvalsh(M)[0])
    hf_state = np.zeros(2 ** n); hf_state[int("1100", 2)] = 1.0
    hf = float(hf_state @ M.real @ hf_state)
    return {"R": round(R, 4), "n_qubits": n, "terms": [[k, v] for k, v in sorted(terms.items()) if abs(v) > 1e-10],
            "hf": hf, "exact": exact}


def main():
    grid = sorted(set([round(x, 2) for x in np.arange(0.3, 2.51, 0.1)] + [0.7414]))
    data = [h2_terms(R) for R in grid]
    (ROOT / "data" / "h2_hamiltonians.json").write_text(json.dumps(
        {"source": "PennyLane %s qchem.molecular_hamiltonian, STO-3G basis, Jordan-Wigner mapping, H2 along z; "
                   "energies in Hartree, bond length R in angstrom. 'exact' = lowest eigenvalue (full CI in this basis)." % qml.__version__,
         "points": data}, indent=1))
    eq = [d for d in data if d["R"] == 0.7414][0]
    print(f"H2: {len(data)} bond lengths, {len(eq['terms'])} Pauli terms; at 0.7414 A HF {eq['hf']:.6f}, exact {eq['exact']:.6f}")

    w = pd.read_csv(Q / "CS_Quantum_Reservoir_Vidarbha" / "data" / "power_Nagpur.csv", parse_dates=["date"])
    w = w[(w.date.dt.year >= 2001) & (w.date.dt.year <= 2025)]
    w = w[~((w.date.dt.month == 2) & (w.date.dt.day == 29))]
    w["doy"] = w.date.dt.day_of_year - ((w.date.dt.is_leap_year) & (w.date.dt.month > 2)).astype(int)
    clim = w.groupby("doy")["T2M_MAX"].mean().round(2).reset_index().rename(columns={"T2M_MAX": "tmax_mean"})
    clim.to_csv(ROOT / "data" / "nagpur_tmax_seasonal.csv", index=False)
    print(f"Nagpur Tmax: {len(clim)} days, years {w.date.dt.year.min()}-{w.date.dt.year.max()}, "
          f"range {clim.tmax_mean.min()}-{clim.tmax_mean.max()} C, hottest day {int(clim.doy[clim.tmax_mean.idxmax()])}")


if __name__ == "__main__":
    main()
