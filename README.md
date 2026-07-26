# Thorium Salt Search

An active research project exploring computational discovery of low-melting,
thorium-bearing molten-salt compositions. The intended outcome is a map of
candidate compositions and predicted phase behaviour that can prioritize
future experimental work. A machine-learning interatomic potential is an
accelerator for that search, not the end product.

> **Status: reference-data and model-development stage.** CP2K data preparation,
> MACE fine-tuning and several validation tools are implemented. The present
> potential is not yet trusted for thorium-chloride screening, and no candidate
> thorium salt is claimed.

## Scientific objective

The initial scope is multicomponent chloride salts containing ThCl4. The main
targets are:

- low liquidus or melting temperature;
- useful solubility ranges for thorium and, eventually, protactinium;
- enough compositional flexibility to accommodate neutronic and
  thermohydraulic constraints.

Corrosion and compatibility with less expensive structural alloys are possible
later objectives, but they are not modelled here. A computationally promising
composition would still require experimental phase-equilibrium, solubility,
impurity, redox, corrosion and irradiation studies before any engineering
conclusion.

Thorium-bearing chloride systems are not wholly unexplored: binary measurements
and focused thermodynamic assessments exist. The higher-order design space is,
however, sparsely characterized. One relevant example is the CALPHAD assessment
of NaCl-ThCl4-PuCl3 by
[Dumaire et al. (2022)](https://doi.org/10.1016/j.calphad.2022.102496).

## Intended workflow

1. Generate reference configurations and energies, forces and stresses with
   CP2K.
2. Fine-tune a permissively licensed MACE foundation model.
3. Test the potential by chemistry and structure class, including properties
   that were not optimized directly.
4. Once the model is trustworthy for Th-Cl chemistry, use LAMMPS to screen
   multicomponent compositions and estimate phase behaviour.
5. Select uncertain or poorly covered configurations for new CP2K calculations,
   add them to the reference set and repeat.

This is an active-learning opportunity, but the automated CP2K feedback loop has
not yet been implemented.

## Current status

NaCl, KCl and NaCl-KCl calculations were used as a baseline for how fine-tuning
changed simpler chloride chemistry. The current melting tests are not
sufficient to validate the model: the KCl bracket is incomplete and the LiCl
two-phase construction fails its interface check. These runs are retained as a
diagnostic record, not presented as the scientific result of the project. See
[docs/results.md](docs/results.md) and the
[machine-readable summary](results/two_phase_campaign.v1.json).

The immediate milestone is a better targeted CP2K reference set covering
relevant crystalline, liquid, mixed and distorted configurations, including
thorium-bearing chemistry. LAMMPS compositional screening should begin only
after that dataset supports a convincing validation campaign.

## Repository contents

This public release currently contains the reusable validation subset:

- `check_extxyz.py`: checks harvested CP2K-labelled configurations;
- `evaluate_mace_slices.py`: reports errors by chemistry and structure class;
- `energy_of_mixing.py`: separates composition-dependent residuals from
  per-element energy offsets;
- `gate_cpu_gpu.py`: compares accelerator forces and stresses with CPU;
- `two_phase_melting.py`: direct-coexistence tests with a seed-order criterion.

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
```

Install the optional ML dependencies to evaluate MACE models:

```bash
python -m pip install -e ".[ml]"
```

## Examples

Check a labelled extxyz file without modifying it:

```bash
python scripts/check_extxyz.py data/reference.xyz --strict
```

Compare model errors across composition and structure slices:

```bash
python scripts/evaluate_mace_slices.py \
  --model candidate=models/candidate.model \
  --dataset validation=data/validation.xyz \
  --device cpu \
  --out results/generated/diagnostics
```

Gate an accelerator configuration against CPU forces and stress:

```bash
python scripts/gate_cpu_gpu.py \
  --model models/candidate.model \
  --cases NaCl:3,6 NaCl-KCl:3,6 \
  --dtype float32
```

Run a two-phase temperature grid:

```bash
python scripts/two_phase_melting.py \
  --model models/candidate.model \
  --system NaCl-KCl \
  --temps 850,875,900 \
  --prod-ps 14
```

The diagnostic result included here cannot be reproduced from this repository
alone because the current reference data and model weights are not distributed.
The CP2K dataset is intended for a separate versioned release, likely through
Zenodo, after it has been expanded and audited.

## Scope

This is a compact release extracted from a larger experimental workspace.
Training data, model checkpoints, scheduler scripts, logs and machine-specific
configuration are deliberately excluded.

The project searches chemical composition space; it does not implement reactor
design, neutronics, fuel-cycle analysis, economic modelling or materials
qualification. Its predictions cannot establish reactor feasibility.

## License

MIT. See [LICENSE](LICENSE).
