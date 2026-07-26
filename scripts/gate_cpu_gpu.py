#!/usr/bin/env python3
"""Rattled-configuration CPU-vs-accelerator MACE trust gate.

The acceptance test for any (box size, composition, dtype, BLAS library)
combination before production GPU MD: forces AND stress on *rattled* configs
must match the CPU reference. The pristine-crystal Fmax=0 oracle is NOT
sufficient — it passed at 1024 atoms while rattled forces were off by >2 eV/A.

Run under the same library and environment configuration intended for
production:
  python scripts/gate_cpu_gpu.py --model model.model \
      --cases NaCl:3,6 NaCl:4,8 --dtype float64

Case syntax: SYSTEM:nx,nz (rocksalt conventional cells, atoms = 8*nx*nx*nz):
  3,6 = 432    4,8 = 1024    4,12 = 1536
SYSTEM in {NaCl, KCl, LiCl, NaCl-KCl} (NaCl-KCl = 50:50 random solid solution).
--expect-fail cases are positive controls (e.g. stock lib above the known
gfx1201 bug threshold); they don't affect the exit code but are reported.
Exit 0 iff every non-expect-fail case passes.
"""

import argparse
import sys
import time

import numpy as np
from ase.build import bulk

CRYSTAL_A = {"NaCl": 5.64, "KCl": 6.29, "LiCl": 5.13}
# max|dF| (eV/A) and max|dS| (eV/A^3) vs CPU; bug signatures are orders larger
TOL = {"float32": (5e-3, 5e-4), "float64": (1e-7, 1e-8)}
N_CONFIGS = 2
RATTLE = 0.15  # A


def build_case(system: str, nx: int, nz: int):
    if system == "NaCl-KCl":
        at = bulk("NaCl", "rocksalt", a=CRYSTAL_A["NaCl"], cubic=True).repeat((nx, nx, nz))
        syms = at.get_chemical_symbols()
        na = [i for i, s in enumerate(syms) if s == "Na"]
        rng = np.random.default_rng(42)
        for i in rng.choice(na, size=len(na) // 2, replace=False):
            syms[i] = "K"
        at.set_chemical_symbols(syms)
        a_mix = 0.5 * (CRYSTAL_A["NaCl"] + CRYSTAL_A["KCl"])
        at.set_cell(at.get_cell() * (a_mix / CRYSTAL_A["NaCl"]), scale_atoms=True)
        return at
    return bulk(system, "rocksalt", a=CRYSTAL_A[system], cubic=True).repeat((nx, nx, nz))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--head", default=None)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--gpu-device", default="cuda")
    ap.add_argument("--cases", nargs="+", required=True, help="SYSTEM:nx,nz ...")
    ap.add_argument("--expect-fail", nargs="*", default=[], help="positive-control cases")
    args = ap.parse_args()

    ftol, stol = TOL[args.dtype]
    from mace.calculators import MACECalculator
    print(f"gate: dtype={args.dtype} ftol={ftol:g} stol={stol:g} model={args.model}", flush=True)
    kwargs = {"model_paths": args.model, "default_dtype": args.dtype}
    if args.head is not None:
        kwargs["head"] = args.head
    calc_cpu = MACECalculator(device="cpu", **kwargs)
    calc_gpu = MACECalculator(device=args.gpu_device, **kwargs)
    print("both calculators loaded", flush=True)

    n_bad = 0
    for case in args.cases:
        system, dims = case.split(":")
        nx, nz = (int(x) for x in dims.split(","))
        expect_fail = case in args.expect_fail
        base = build_case(system, nx, nz)
        dfmax, dsmax = 0.0, 0.0
        t0 = time.time()
        for cfg in range(N_CONFIGS):
            at = base.copy()
            at.rattle(stdev=RATTLE, seed=cfg)
            at.calc = calc_cpu
            f_cpu, s_cpu = at.get_forces(), at.get_stress()
            at2 = at.copy()
            at2.calc = calc_gpu
            f_gpu, s_gpu = at2.get_forces(), at2.get_stress()
            dfmax = max(dfmax, float(np.abs(f_gpu - f_cpu).max()))
            dsmax = max(dsmax, float(np.abs(s_gpu - s_cpu).max()))
        ok = dfmax < ftol and dsmax < stol
        tagbits = []
        if not np.isfinite(dfmax) or not np.isfinite(dsmax):
            ok = False
            tagbits.append("NaN")
        verdict = "PASS" if ok else "FAIL"
        if expect_fail:
            verdict += " (expected failure was " + \
                       ("detected)" if not ok else "not detected)")
        elif not ok:
            n_bad += 1
        print(f"  {case:14s} nat={len(base):5d} | max|dF|={dfmax:.3e} eV/A "
              f"max|dS|={dsmax:.3e} eV/A^3 {' '.join(tagbits)}| {verdict} "
              f"({time.time()-t0:.0f}s)", flush=True)

    print(f"GATE_{'PASS' if n_bad == 0 else 'FAIL'} ({n_bad} unexpected failures)", flush=True)
    sys.exit(0 if n_bad == 0 else 1)


if __name__ == "__main__":
    main()
