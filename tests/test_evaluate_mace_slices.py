from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def load_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_mace_slices.py"
    spec = importlib.util.spec_from_file_location("evaluate_mace_slices", script_path)
    loaded_module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = loaded_module
    spec.loader.exec_module(loaded_module)
    return loaded_module


module = load_module()


def test_structure_bucket_prefers_high_force_slice() -> None:
    info = {"source_job": "campaign_KCl-ThCl4_65-35_T900_s03", "temperature_k": 900}
    bucket = module.infer_structure_bucket(
        info,
        max_force_norm_eV_A=12.5,
        high_force_threshold_eV_A=10.0,
    )
    assert bucket == "random_packed_high_force"


def test_structure_bucket_detects_crystal_configs() -> None:
    info = {"source_job": "NaCl_config_0010"}
    bucket = module.infer_structure_bucket(
        info,
        max_force_norm_eV_A=0.2,
        high_force_threshold_eV_A=10.0,
    )
    assert bucket == "crystal"


def test_structure_bucket_detects_finite_temperature_liquids() -> None:
    info = {"source_job": "campaign_LiCl-KCl_60-40_T1300_s02", "temperature_k": 1300}
    bucket = module.infer_structure_bucket(
        info,
        max_force_norm_eV_A=1.4,
        high_force_threshold_eV_A=10.0,
    )
    assert bucket == "equilibrated_liquid"


def test_component_bucket_counts_non_chlorine_species() -> None:
    bucket = module.component_bucket(["Na", "Cl", "Th", "Cl"])
    assert bucket == "binary"


def test_composition_label_prefers_fraction_keys() -> None:
    label = module.infer_composition_label(
        {"KCl": 0.65, "ThCl4": 0.35, "temperature_k": 900},
        ["K", "Cl", "Th", "Cl"],
    )
    assert label == "KCl=0.65,ThCl4=0.35"
