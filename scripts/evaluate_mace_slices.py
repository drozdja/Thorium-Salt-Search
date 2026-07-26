#!/usr/bin/env python3
"""Evaluate MACE models on extxyz datasets and slice the error metrics.

The report separates composition, structure and force-regime slices. This is
useful when an acceptable aggregate validation error hides a weak chemistry or
high-force tail.

Examples:
    python scripts/evaluate_mace_slices.py \
        --model candidate=models/candidate.model \
        --dataset validation=data/validation.xyz \
        --device cpu --out results/generated/diagnostics

Notes:
  - `.model` files are loaded directly by MACECalculator.
  - `.pt` checkpoints are loaded into a foundation calculator specified by
    `--checkpoint-foundation` (defaults to `mace-mpa-0`).
  - The `structure_bucket` classifier is intentionally simple and transparent:
    crystal vs equilibrated_liquid vs random_packed_high_force vs other.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHLORIDE_KEY_RE = re.compile(r"^(?:[A-Z][a-z]?\d*)+Cl\d*$")
TEMPERATURE_TOKEN_RE = re.compile(r"_T\d{3,4}\b", re.IGNORECASE)
CRYSTAL_TOKEN_RE = re.compile(r"(?:^|_)(?:config|crystal|torture)(?:_|$)", re.IGNORECASE)


@dataclass(frozen=True)
class NamedSpec:
    name: str
    value: str


@dataclass
class MetricAccumulator:
    n_frames: int = 0
    n_atoms: int = 0
    n_force_components: int = 0
    force_sq_error: float = 0.0
    force_abs_error: float = 0.0
    energy_sq_error_per_atom: float = 0.0
    energy_abs_error_per_atom: float = 0.0
    max_ref_force_norms: list[float] = field(default_factory=list)
    source_families: Counter = field(default_factory=Counter)

    def update(
        self,
        *,
        n_atoms: int,
        force_error: Any,
        energy_error_per_atom: float,
        max_ref_force_norm: float,
        source_family: str,
    ) -> None:
        flat = [float(value) for row in force_error for value in row]
        self.n_frames += 1
        self.n_atoms += n_atoms
        self.n_force_components += len(flat)
        self.force_sq_error += sum(value * value for value in flat)
        self.force_abs_error += sum(abs(value) for value in flat)
        self.energy_sq_error_per_atom += float(energy_error_per_atom**2)
        self.energy_abs_error_per_atom += float(abs(energy_error_per_atom))
        self.max_ref_force_norms.append(float(max_ref_force_norm))
        self.source_families[source_family] += 1

    def to_dict(self) -> dict[str, Any]:
        if self.n_frames == 0 or self.n_force_components == 0:
            return {
                "n_frames": 0,
                "n_atoms": 0,
                "force_rmse_meV_A": None,
                "force_mae_meV_A": None,
                "energy_rmse_meV_atom": None,
                "energy_mae_meV_atom": None,
                "mean_max_ref_force_eV_A": None,
                "p95_max_ref_force_eV_A": None,
                "top_source_families": [],
            }

        force_rmse = math.sqrt(self.force_sq_error / self.n_force_components) * 1000.0
        force_mae = (self.force_abs_error / self.n_force_components) * 1000.0
        energy_rmse = math.sqrt(self.energy_sq_error_per_atom / self.n_frames) * 1000.0
        energy_mae = (self.energy_abs_error_per_atom / self.n_frames) * 1000.0
        sorted_force_norms = sorted(self.max_ref_force_norms)
        p95_index = max(0, math.ceil(0.95 * len(sorted_force_norms)) - 1)

        return {
            "n_frames": self.n_frames,
            "n_atoms": self.n_atoms,
            "force_rmse_meV_A": round(force_rmse, 4),
            "force_mae_meV_A": round(force_mae, 4),
            "energy_rmse_meV_atom": round(energy_rmse, 4),
            "energy_mae_meV_atom": round(energy_mae, 4),
            "mean_max_ref_force_eV_A": round(
                sum(self.max_ref_force_norms) / len(self.max_ref_force_norms), 4
            ),
            "p95_max_ref_force_eV_A": round(sorted_force_norms[p95_index], 4),
            "top_source_families": self.source_families.most_common(5),
        }


def parse_named_specs(values: Iterable[str]) -> list[NamedSpec]:
    specs: list[NamedSpec] = []
    for raw in values:
        if "=" in raw:
            name, value = raw.split("=", 1)
        else:
            value = raw
            name = Path(raw).stem or raw
        specs.append(NamedSpec(name=name.strip(), value=value.strip()))
    return specs


def parse_args() -> argparse.Namespace:
    default_device = "cpu"
    try:
        import torch

        default_device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        default_device = "cpu"

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="Model spec as name=path_or_alias. Repeat for multiple models.",
    )
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="Dataset spec as name=path. Repeat for multiple datasets.",
    )
    parser.add_argument(
        "--checkpoint-foundation",
        default="mace-mpa-0",
        help="Foundation model alias/path used when loading .pt checkpoints.",
    )
    parser.add_argument(
        "--head",
        default=None,
        help="Head name to evaluate for a multi-head model. Default: model default.",
    )
    parser.add_argument(
        "--device",
        default=default_device,
        help="Inference device for MACECalculator (default: auto).",
    )
    parser.add_argument(
        "--default-dtype",
        default="float32",
        choices=["float32", "float64"],
        help="Default dtype for MACECalculator.",
    )
    parser.add_argument(
        "--high-force-threshold",
        type=float,
        default=10.0,
        help="Max per-atom reference force norm above which a frame is tagged as random_packed_high_force.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on frames per dataset for quick smoke tests.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Progress log frequency in frames.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "results" / "generated" / datetime.now().strftime("diag_%Y%m%d_%H%M%S"),
        help="Output directory for JSON/CSV reports.",
    )
    return parser.parse_args()


def parse_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(str(value))
    except ValueError:
        return None


def parse_source_family(source_job: str | None) -> str:
    if not source_job:
        return "unknown"
    return source_job.split("_", 1)[0]


def component_count(symbols: Iterable[str]) -> int:
    return len(set(symbols) - {"Cl"})


def component_bucket(symbols: Iterable[str]) -> str:
    count = component_count(symbols)
    if count <= 0:
        return "unknown"
    if count == 1:
        return "pure"
    if count == 2:
        return "binary"
    if count == 3:
        return "ternary"
    if count == 4:
        return "quaternary"
    return "quinary_plus"


def infer_composition_label(info: dict[str, Any], symbols: Iterable[str]) -> str:
    frac_items: list[tuple[str, float]] = []
    for key, value in info.items():
        if CHLORIDE_KEY_RE.match(str(key)):
            parsed = parse_float(value)
            if parsed is not None:
                frac_items.append((str(key), parsed))

    if frac_items:
        frac_items.sort(key=lambda item: (-item[1], item[0]))
        return ",".join(f"{name}={value:.2f}" for name, value in frac_items)

    counts = Counter(symbols)
    ordered = sorted(counts.items(), key=lambda item: (item[0] != "Cl", item[0]))
    return "".join(f"{element}{count}" for element, count in ordered)


def infer_structure_bucket(
    info: dict[str, Any],
    *,
    max_force_norm_eV_A: float,
    high_force_threshold_eV_A: float,
) -> str:
    source_job = str(info.get("source_job", ""))
    source_job_lower = source_job.lower()
    config_type = str(info.get("config_type", "")).lower()
    temperature_k = parse_float(info.get("temperature_k"))
    has_temperature = temperature_k is not None or bool(TEMPERATURE_TOKEN_RE.search(source_job))

    if max_force_norm_eV_A >= high_force_threshold_eV_A:
        return "random_packed_high_force"
    if CRYSTAL_TOKEN_RE.search(source_job_lower) or "crystal" in config_type:
        return "crystal"
    if has_temperature or "liquid" in config_type or "snap" in source_job_lower:
        return "equilibrated_liquid"
    return "other"


def load_frames(path: Path, limit: int | None = None) -> list[Any]:
    from ase.io import read as ase_read

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    frames = list(ase_read(str(path), index=":"))
    if limit is not None:
        frames = frames[:limit]
    return frames


def build_calculator(
    model_value: str,
    *,
    checkpoint_foundation: str,
    device: str,
    default_dtype: str,
    head: str | None = None,
):
    import torch
    from mace.calculators import MACECalculator

    # The `.pt` branch assumes the checkpoint has the same architecture as
    # `checkpoint_foundation`. Otherwise export a compiled `.model` first.
    if model_value.endswith(".pt"):
        calc = MACECalculator(
            model_paths=checkpoint_foundation,
            device=device,
            default_dtype=default_dtype,
        )
        checkpoint = torch.load(model_value, map_location=device, weights_only=False)
        if not isinstance(checkpoint, dict) or "model" not in checkpoint:
            raise ValueError(f"Checkpoint format not recognized for {model_value}")
        calc.models[0].load_state_dict(checkpoint["model"])
        return calc

    kwargs = dict(model_paths=model_value, device=device, default_dtype=default_dtype)
    if head is not None:
        kwargs["head"] = head
    return MACECalculator(**kwargs)


def evaluate_dataset(
    *,
    model_name: str,
    dataset_name: str,
    frames: list[Any],
    calc,
    high_force_threshold: float,
    progress_every: int,
    allowed_z: set[int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    import numpy as np

    # Element-filtered fine-tunes have a restricted z-table. Treat unsupported
    # elements as out-of-domain instead of crashing the evaluation.
    n_skipped_ood = 0

    overall = MetricAccumulator()
    slice_accumulators: dict[str, defaultdict[str, MetricAccumulator]] = {
        "has_thorium": defaultdict(MetricAccumulator),
        "structure_bucket": defaultdict(MetricAccumulator),
        "component_bucket": defaultdict(MetricAccumulator),
        "config_type": defaultdict(MetricAccumulator),
        "source_family": defaultdict(MetricAccumulator),
        "composition_label": defaultdict(MetricAccumulator),
    }

    per_frame_rows: list[dict[str, Any]] = []

    total_frames = len(frames)
    for index, frame in enumerate(frames, start=1):
        if "REF_energy" not in frame.info or "REF_forces" not in frame.arrays:
            continue

        atoms = frame.copy()
        if allowed_z is not None and not set(atoms.get_atomic_numbers().tolist()).issubset(allowed_z):
            n_skipped_ood += 1
            continue
        atoms.calc = calc

        predicted_energy = float(atoms.get_potential_energy())
        predicted_forces = np.asarray(atoms.get_forces(), dtype=float)
        reference_energy = float(frame.info["REF_energy"])
        reference_forces = np.asarray(frame.arrays["REF_forces"], dtype=float)
        force_error = predicted_forces - reference_forces
        energy_error_per_atom = (predicted_energy - reference_energy) / len(atoms)
        frame_force_rmse = float(np.sqrt(np.mean(force_error**2)))
        max_ref_force_norm = float(np.linalg.norm(reference_forces, axis=1).max())

        symbols = atoms.get_chemical_symbols()
        info = dict(frame.info)
        source_job = str(info.get("source_job", ""))
        source_family = parse_source_family(source_job)
        structure_bucket = infer_structure_bucket(
            info,
            max_force_norm_eV_A=max_ref_force_norm,
            high_force_threshold_eV_A=high_force_threshold,
        )
        c_bucket = component_bucket(symbols)
        composition_label = infer_composition_label(info, symbols)
        has_thorium = "th_containing" if "Th" in set(symbols) else "non_th"
        config_type = str(info.get("config_type", "unspecified"))

        overall.update(
            n_atoms=len(atoms),
            force_error=force_error,
            energy_error_per_atom=energy_error_per_atom,
            max_ref_force_norm=max_ref_force_norm,
            source_family=source_family,
        )

        grouping_values = {
            "has_thorium": has_thorium,
            "structure_bucket": structure_bucket,
            "component_bucket": c_bucket,
            "config_type": config_type,
            "source_family": source_family,
            "composition_label": composition_label,
        }
        for slice_name, slice_value in grouping_values.items():
            slice_accumulators[slice_name][slice_value].update(
                n_atoms=len(atoms),
                force_error=force_error,
                energy_error_per_atom=energy_error_per_atom,
                max_ref_force_norm=max_ref_force_norm,
                source_family=source_family,
            )

        per_frame_rows.append(
            {
                "model": model_name,
                "dataset": dataset_name,
                "frame_index": index - 1,
                "n_atoms": len(atoms),
                "source_job": source_job,
                "source_family": source_family,
                "config_type": config_type,
                "composition_label": composition_label,
                "has_thorium": has_thorium,
                "component_bucket": c_bucket,
                "structure_bucket": structure_bucket,
                "frame_force_rmse_meV_A": round(frame_force_rmse * 1000.0, 4),
                "frame_energy_error_meV_atom": round(energy_error_per_atom * 1000.0, 4),
                "max_ref_force_eV_A": round(max_ref_force_norm, 4),
            }
        )

        if progress_every > 0 and (index % progress_every == 0 or index == total_frames):
            print(
                f"[{model_name} | {dataset_name}] {index}/{total_frames} frames | "
                f"running force RMSE={overall.to_dict()['force_rmse_meV_A']:.2f} meV/A"
            )

    if n_skipped_ood:
        print(
            f"[{model_name} | {dataset_name}] skipped {n_skipped_ood} out-of-domain "
            f"frame(s) (element(s) not in this model's z-table)"
        )

    metrics_rows: list[dict[str, Any]] = []
    overall_metrics = overall.to_dict()
    overall_metrics = {**overall_metrics, "n_skipped_out_of_domain": n_skipped_ood}
    metrics_rows.append(
        {
            "model": model_name,
            "dataset": dataset_name,
            "slice_name": "overall",
            "slice_value": "overall",
            **overall_metrics,
        }
    )

    by_slice: dict[str, list[dict[str, Any]]] = {}
    for slice_name, grouped in slice_accumulators.items():
        entries: list[dict[str, Any]] = []
        for slice_value, accumulator in grouped.items():
            metrics = accumulator.to_dict()
            entry = {
                "slice_value": slice_value,
                **metrics,
            }
            entries.append(entry)
            metrics_rows.append(
                {
                    "model": model_name,
                    "dataset": dataset_name,
                    "slice_name": slice_name,
                    "slice_value": slice_value,
                    **metrics,
                }
            )
        entries.sort(
            key=lambda entry: (
                entry.get("force_rmse_meV_A") is None,
                -(entry.get("force_rmse_meV_A") or -1.0),
                entry["slice_value"],
            )
        )
        by_slice[slice_name] = entries

    return {
        "overall": overall_metrics,
        "by_slice": by_slice,
    }, metrics_rows, per_frame_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    try:
        import torch
    except ImportError:
        torch = None

    args = parse_args()

    model_specs = parse_named_specs(args.model)
    dataset_specs = parse_named_specs(args.dataset)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("MACE Sliced Diagnostics")
    print(f"  Device: {args.device}")
    print(f"  Checkpoint foundation: {args.checkpoint_foundation}")
    print(f"  High-force threshold: {args.high_force_threshold:.2f} eV/A")
    print(f"  Output: {out_dir}")
    print("=" * 72)

    frames_by_dataset: dict[str, list[Any]] = {}
    dataset_paths: dict[str, str] = {}
    for spec in dataset_specs:
        dataset_path = Path(spec.value)
        frames = load_frames(dataset_path, args.limit)
        frames_by_dataset[spec.name] = frames
        dataset_paths[spec.name] = dataset_path.name
        print(f"Loaded {len(frames):,} frames for dataset {spec.name}: {dataset_path}")

    results: dict[str, dict[str, Any]] = {}
    all_metrics_rows: list[dict[str, Any]] = []
    all_per_frame_rows: list[dict[str, Any]] = []

    for model_spec in model_specs:
        print(f"\nLoading model {model_spec.name}: {model_spec.value}")
        calc = build_calculator(
            model_spec.value,
            checkpoint_foundation=args.checkpoint_foundation,
            device=args.device,
            default_dtype=args.default_dtype,
            head=args.head,
        )
        try:
            allowed_z = set(int(z) for z in calc.models[0].atomic_numbers.cpu().tolist())
        except Exception:
            allowed_z = None
        model_result: dict[str, Any] = {}
        for dataset_spec in dataset_specs:
            dataset_name = dataset_spec.name
            dataset_result, metrics_rows, per_frame_rows = evaluate_dataset(
                model_name=model_spec.name,
                dataset_name=dataset_name,
                frames=frames_by_dataset[dataset_name],
                calc=calc,
                high_force_threshold=args.high_force_threshold,
                progress_every=args.progress_every,
                allowed_z=allowed_z,
            )
            model_result[dataset_name] = dataset_result
            all_metrics_rows.extend(metrics_rows)
            all_per_frame_rows.extend(per_frame_rows)

        results[model_spec.name] = model_result
        del calc
        if torch is not None and torch.cuda.is_available() and args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    summary = {
        "created": datetime.now().isoformat(),
        "device": args.device,
        "checkpoint_foundation": args.checkpoint_foundation,
        "high_force_threshold_eV_A": args.high_force_threshold,
        "models": [
            {"name": spec.name, "artifact": Path(spec.value).name}
            for spec in model_specs
        ],
        "datasets": [
            {
                "name": name,
                "path": path,
                "n_frames": len(frames_by_dataset[name]),
            }
            for name, path in dataset_paths.items()
        ],
        "results": results,
    }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    write_csv(out_dir / "metrics.csv", all_metrics_rows)
    write_csv(out_dir / "per_frame.csv", all_per_frame_rows)

    print("\nWrote diagnostics artifacts:")
    print(f"  {out_dir / 'summary.json'}")
    print(f"  {out_dir / 'metrics.csv'}")
    print(f"  {out_dir / 'per_frame.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
