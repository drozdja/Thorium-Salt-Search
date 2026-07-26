from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def load_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "two_phase_melting.py"
    spec = importlib.util.spec_from_file_location("two_phase_melting", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


module = load_module()


def test_perfect_crystal_has_unit_in_plane_order() -> None:
    atoms = module.build_pure_block("NaCl", nx=2, nz=2)
    assert module.cl_inplane_order(atoms, nx=2) == pytest.approx(1.0)


def test_binary_block_has_balanced_cations() -> None:
    atoms = module.build_mixture_block(nx=2, nz=2, x_nacl=0.5)
    symbols = atoms.get_chemical_symbols()
    assert symbols.count("Na") == symbols.count("K")
    assert symbols.count("Cl") == symbols.count("Na") + symbols.count("K")


def test_tm_estimate_interpolates_sign_change() -> None:
    low = module.CoexRun(T=850, slope_phi_per_ps=0.01)
    high = module.CoexRun(T=900, slope_phi_per_ps=-0.01)
    result = module.estimate_tm([low, high])
    assert result["Tm_K"] == pytest.approx(875.0)
    assert result["bracket"] == [850.0, 900.0]
