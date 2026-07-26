from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def load_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "gate_cpu_gpu.py"
    spec = importlib.util.spec_from_file_location("gate_cpu_gpu", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


module = load_module()


def test_case_size_matches_rocksalt_cell() -> None:
    atoms = module.build_case("NaCl", nx=3, nz=6)
    assert len(atoms) == 432


def test_mixture_has_equal_na_and_k_counts() -> None:
    atoms = module.build_case("NaCl-KCl", nx=3, nz=6)
    symbols = atoms.get_chemical_symbols()
    assert symbols.count("Na") == symbols.count("K")
