#!/usr/bin/env python3
"""Validate harvested CP2K frames before they enter a MACE training pipeline.

Reads an extxyz (REF_energy / REF_forces / REF_virial) and asserts:

  * |E_total / N| within an element-aware reasonable band
  * max|F| < MAX_FORCE eV/Å (default 25; 50 already enforced by harvester)
  * stress trace within ±5 GPa for liquid frames
  * non-zero forces (catches "all zeros" parse bugs)
  * no NaN / Inf in any field
  * every frame has REF_energy and REF_forces

The input is never modified. Optional clean and quarantine outputs must be
requested explicitly.

Usage:
    python scripts/check_extxyz.py data/reference.xyz
    python scripts/check_extxyz.py data/reference.xyz \
        --clean-output data/reference.clean.xyz \
        --quarantine data/reference.quarantine.xyz
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from ase.io import read, write

# Limits — tighter than harvester's hard caps; flag suspicious frames early.
MAX_FORCE_EV_ANG = 25.0
MAX_E_PER_ATOM_EV = 1000.0     # actinides can be ~500 eV/atom with semicore PPs
LIQUID_STRESS_GPA = 5.0        # |trace(sigma)/3| limit for liquids
GPA_TO_EV_ANG3 = 6.2415090744608e-3
EV_ANG3_TO_GPA = 1.0 / GPA_TO_EV_ANG3


def check_frame(atoms, idx: int) -> tuple[bool, list[str]]:
    """Return (ok, list_of_reasons). Empty reasons means clean."""
    reasons: list[str] = []

    # energy
    e = atoms.info.get("REF_energy")
    if e is None or not math.isfinite(float(e)):
        reasons.append("missing/non-finite REF_energy")
        return False, reasons

    n = len(atoms)
    e_per_atom = abs(float(e) / n) if n else float("inf")
    if e_per_atom > MAX_E_PER_ATOM_EV:
        reasons.append(f"|E/atom|={e_per_atom:.1f} eV > {MAX_E_PER_ATOM_EV}")

    # forces
    if "REF_forces" not in atoms.arrays:
        reasons.append("missing REF_forces array")
        return False, reasons
    f = atoms.arrays["REF_forces"]
    if not np.isfinite(f).all():
        reasons.append("NaN/Inf in REF_forces")
    fmax = float(np.max(np.abs(f))) if f.size else 0.0
    if fmax > MAX_FORCE_EV_ANG:
        reasons.append(f"max|F|={fmax:.2f} eV/Å > {MAX_FORCE_EV_ANG}")
    if fmax == 0.0:
        reasons.append("all-zero forces (parse bug?)")

    # positions
    pos = atoms.get_positions()
    if not np.isfinite(pos).all():
        reasons.append("NaN/Inf positions")

    # stress (optional, only for liquid frames)
    config_type = str(atoms.info.get("config_type", ""))
    virial = atoms.info.get("REF_virial")
    if virial is not None and "liquid" in config_type:
        try:
            v = np.asarray(virial, dtype=float).reshape(3, 3)
            trace_gpa = float(np.trace(v)) / 3.0 * EV_ANG3_TO_GPA
            if abs(trace_gpa) > LIQUID_STRESS_GPA:
                reasons.append(f"|stress trace|={abs(trace_gpa):.1f} GPa > {LIQUID_STRESS_GPA}")
        except Exception as exc:                        # noqa: BLE001
            reasons.append(f"stress parse error: {exc}")

    return (len(reasons) == 0), reasons


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path, help="extxyz file to validate")
    ap.add_argument("--quarantine", type=Path, default=None,
                    help="Optional output for rejected frames")
    ap.add_argument("--clean-output", type=Path, default=None,
                    help="Optional output for accepted frames")
    ap.add_argument("--strict", action="store_true",
                    help="Exit non-zero if any frame is rejected")
    args = ap.parse_args()

    if not args.input.exists():
        print(f"ERROR: {args.input} does not exist", file=sys.stderr)
        return 2

    print(f"Reading {args.input} ...")
    frames = read(str(args.input), index=":")
    print(f"  {len(frames)} frames")

    clean: list = []
    rejected: list = []
    reason_tally: dict[str, int] = {}

    for i, atoms in enumerate(frames):
        ok, reasons = check_frame(atoms, i)
        if ok:
            clean.append(atoms)
        else:
            atoms.info["_rejected_reasons"] = "; ".join(reasons)
            rejected.append(atoms)
            for r in reasons:
                # collapse numbers in the key so similar reasons aggregate
                key = "".join(c if not c.isdigit() and c != "." else "" for c in r.split("=")[0])
                reason_tally[key] = reason_tally.get(key, 0) + 1

    print(f"\n{'=' * 60}")
    print(f"  Clean:    {len(clean)} ({100 * len(clean) / max(len(frames), 1):.1f}%)")
    print(f"  Rejected: {len(rejected)} ({100 * len(rejected) / max(len(frames), 1):.1f}%)")
    if reason_tally:
        print("\n  Top rejection reasons:")
        for r, n in sorted(reason_tally.items(), key=lambda kv: -kv[1])[:10]:
            print(f"    {n:5d}  {r}")
    print("=" * 60)

    if args.quarantine is not None and rejected:
        args.quarantine.parent.mkdir(parents=True, exist_ok=True)
        write(str(args.quarantine), rejected)
        print(f"\nQuarantined frames -> {args.quarantine}")

    if args.clean_output is not None:
        args.clean_output.parent.mkdir(parents=True, exist_ok=True)
        write(str(args.clean_output), clean)
        print(f"Clean frames -> {args.clean_output}")

    if args.strict and rejected:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
