from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from ase import Atoms


def load_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_extxyz.py"
    spec = importlib.util.spec_from_file_location("check_extxyz", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


module = load_module()


def labelled_frame() -> Atoms:
    atoms = Atoms("NaCl", positions=[[0, 0, 0], [2.8, 0, 0]], cell=[6, 6, 6], pbc=True)
    atoms.info["REF_energy"] = -10.0
    atoms.arrays["REF_forces"] = np.array([[0.1, 0.0, 0.0], [-0.1, 0.0, 0.0]])
    return atoms


def test_accepts_finite_labelled_frame() -> None:
    ok, reasons = module.check_frame(labelled_frame(), 0)
    assert ok
    assert reasons == []


def test_rejects_missing_force_labels() -> None:
    atoms = labelled_frame()
    del atoms.arrays["REF_forces"]
    ok, reasons = module.check_frame(atoms, 0)
    assert not ok
    assert reasons == ["missing REF_forces array"]
