# Method

These checks support the development of a potential for composition screening;
they are not the scientific objective by themselves.

## Reference-data check

`check_extxyz.py` requires finite `REF_energy` and `REF_forces` fields. It also
flags non-finite positions, all-zero force arrays, force components above
25 eV/Å, and liquid-frame mean stress above 5 GPa when `REF_virial` is present.
These are screening limits, not universal physical constants. The input file is
never modified.

## Sliced model metrics

`evaluate_mace_slices.py` reports force RMSE/MAE and per-atom energy RMSE/MAE.
Frames are grouped by:

- number of non-chlorine components;
- inferred composition;
- source and configuration labels;
- crystal, finite-temperature liquid, high-force or other structure bucket;
- presence of thorium.

Unsupported elements are counted as out of domain rather than silently included
in an aggregate metric.

## Mixing residual

Absolute model and CP2K energies can use different per-element reference
energies. `energy_of_mixing.py` first fits the linear offset

`E_model - E_DFT = a*N_Na + b*N_K + c*N_Cl`

and compares the remaining per-atom residual for pure and mixed Na-K-Cl frames.
A high mixed-to-pure residual ratio is a diagnostic, not by itself proof of the
cause.

## Accelerator gate

`gate_cpu_gpu.py` compares forces and stress on randomly displaced crystals.
Testing only a pristine crystal is insufficient because near-zero forces can
hide numerical failures. The gate must be rerun for each relevant combination
of model, composition, system size, dtype and numerical-library environment.

## Direct coexistence

`two_phase_melting.py` stacks separately prepared solid and liquid blocks. The
in-plane chlorine-sublattice order parameter is

`phi = mean_G |sum_j exp(i G.r_j)|^2 / N_Cl^2`.

Production starts only when `phi_seed >= 0.15` by default. Order is measured
again after equilibration; a collapse at this stage provides only directional
evidence that the interface did not survive. Near the transition, multiple
velocity replicas are necessary. A quantitative bracket should contain both a
stable/freezing run and a melting run with a surviving interface.

## Planned data loop

The next stage is to use validation errors, model disagreement or another
uncertainty proxy to choose new configurations for CP2K labelling. The resulting
reference frames would be added to a versioned dataset before retraining. This
selection loop and the subsequent LAMMPS composition search are not implemented
in the public release.
