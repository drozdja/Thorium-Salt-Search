#!/usr/bin/env python3
"""
Energy-of-mixing diagnostic: does the model capture composition-dependent
energetics (the physics behind eutectic depression), separately from the
trivial per-element energy reference (E0) offset?

Method:
  - Take frames in the Na-K-Cl chemistry (pure NaCl, pure KCl, Na-K mixtures).
  - Predict model energies + forces; read CP2K REF_energy / REF_forces.
  - The model uses a foundation E0 reference, CP2K uses absolute totals, so
    E_model - E_DFT has a large per-element offset that is *linear* in atom
    counts. Fit that offset globally (least squares on n_Na, n_K, n_Cl).
  - The RESIDUAL after removing the linear part is the configurational +
    mixing energy error. Compare its RMSE on MIXED frames vs PURE frames:
      * mixed ~ pure (both small)  -> model is consistent with resolving
        mixing; investigate the phase-behaviour test separately.
      * mixed >> pure              -> model is blind to mixing energetics
        (fix the MODEL: retrain, higher energy weight).

Usage:
  python scripts/energy_of_mixing_check.py --model <.model> --head head1 \
      --data <xyz> --device cuda
"""
import argparse

import numpy as np
from ase.io import read


def group_of(symbols):
    s = set(symbols) - {"Cl"}
    if s == {"Na"}:
        return "pure_NaCl"
    if s == {"K"}:
        return "pure_KCl"
    if s == {"Na", "K"}:
        return "mixed_NaK"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--head", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from mace.calculators import MACECalculator
    kw = dict(model_paths=args.model, device=args.device, default_dtype="float64")
    if args.head:
        kw["head"] = args.head
    calc = MACECalculator(**kw)

    frames = read(args.data, index=":")
    rows = []  # (group, n_Na, n_K, n_Cl, n_atoms, E_model, E_dft, frmse_meV)
    allowed = {"Na", "K", "Cl"}
    for fr in frames:
        syms = fr.get_chemical_symbols()
        if not set(syms).issubset(allowed):
            continue
        if "REF_energy" not in fr.info or "REF_forces" not in fr.arrays:
            continue
        g = group_of(syms)
        if g == "other":
            continue
        a = fr.copy()
        a.calc = calc
        Em = float(a.get_potential_energy())
        Fm = np.asarray(a.get_forces(), float)
        Ed = float(fr.info["REF_energy"])
        Fd = np.asarray(fr.arrays["REF_forces"], float)
        nNa = syms.count("Na")
        nK = syms.count("K")
        nCl = syms.count("Cl")
        frmse = float(np.sqrt(np.mean((Fm - Fd) ** 2))) * 1000.0
        rows.append((g, nNa, nK, nCl, len(syms), Em, Ed, frmse))

    if not rows:
        print("No Na-K-Cl frames found.")
        return
    groups = np.array([r[0] for r in rows])
    counts = np.array([[r[1], r[2], r[3]] for r in rows], float)  # nNa,nK,nCl
    natoms = np.array([r[4] for r in rows], float)
    Em = np.array([r[5] for r in rows], float)
    Ed = np.array([r[6] for r in rows], float)
    frmse = np.array([r[7] for r in rows], float)

    # Fit per-element E0 offset: (Em - Ed) ~ a*nNa + b*nK + c*nCl  (no intercept)
    diff = Em - Ed
    coef, *_ = np.linalg.lstsq(counts, diff, rcond=None)
    resid = diff - counts @ coef          # configurational + mixing residual (eV)
    resid_per_atom = resid / natoms

    def stats(mask):
        if mask.sum() == 0:
            return None
        r = resid_per_atom[mask] * 1000.0  # meV/atom
        return dict(n=int(mask.sum()),
                    E_resid_rmse=round(float(np.sqrt(np.mean(r ** 2))), 2),
                    E_resid_mae=round(float(np.mean(np.abs(r))), 2),
                    F_rmse=round(float(np.mean(frmse[mask])), 1))

    print(f"Frames: {len(rows)}  | fitted E0 offsets (eV/atom): "
          f"Na={coef[0]:.3f} K={coef[1]:.3f} Cl={coef[2]:.3f}")
    print(f"\n{'group':<12} {'n':>4} {'E_resid_RMSE':>13} {'E_resid_MAE':>12} {'F_RMSE meV/Å':>13}")
    overall = stats(np.ones(len(rows), bool))
    for g in ["pure_NaCl", "pure_KCl", "mixed_NaK"]:
        s = stats(groups == g)
        if s:
            print(f"{g:<12} {s['n']:>4} {s['E_resid_rmse']:>13} {s['E_resid_mae']:>12} {s['F_rmse']:>13}")
    print(
        f"{'ALL':<12} {overall['n']:>4} {overall['E_resid_rmse']:>13} "
        f"{overall['E_resid_mae']:>12} {overall['F_rmse']:>13}"
    )

    # Verdict heuristic
    sp = stats((groups == "pure_NaCl") | (groups == "pure_KCl"))
    sm = stats(groups == "mixed_NaK")
    print("\n--- interpretation ---")
    if sp and sm:
        ratio = sm["E_resid_rmse"] / max(sp["E_resid_rmse"], 1e-6)
        print(f"mixed/pure E-residual ratio = {ratio:.2f}  "
              f"(pure={sp['E_resid_rmse']} meV/atom, mixed={sm['E_resid_rmse']} meV/atom)")
        if ratio < 1.5 and sm["E_resid_rmse"] < 30:
            print("=> mixed and pure residuals are both small; this is consistent "
                  "with the model resolving mixing energetics.")
        elif ratio >= 1.5:
            print("=> mixed frames are substantially worse than pure frames; "
                  "the model or training set needs further investigation.")
        else:
            print(
                "=> ambiguous: both elevated; energies are broadly noisy "
                "(possibly due to a low energy weight in training)."
            )


if __name__ == "__main__":
    main()
