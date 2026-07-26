# Current chloride-baseline diagnostic

The retained campaign used a fine-tuned MACE model, 432-atom cells, validated
float32 accelerator inference, 3 ps equilibration and 14 ps production. The
model weights and reference dataset are not part of this release.

This experiment was intended to test whether fine-tuning preserved useful
behaviour in simpler chloride systems before moving to thorium-bearing
compositions. It is not the objective of Thorium Salt Search, and its present
result is not strong enough to clear that validation stage.

## Retained observations

| System | Temperature | Seed order | Order after equilibration | Observation |
|---|---:|---:|---:|---|
| NaCl | 1025 K | 0.206 | 0.107 | ordered region grew |
| KCl | 1000 K | 0.163 | 0.014 | interface collapsed |
| KCl | 1050 K | 0.163 | 0.002 | interface collapsed |
| NaCl-KCl 50:50 | 850 K, replica 1 | 0.175 | 0.133 | ordered region grew |
| NaCl-KCl 50:50 | 850 K, replica 2 | 0.175 | 0.046 | interface collapsed |
| NaCl-KCl 50:50 | 875 K | 0.175 | 0.115 | nearly stationary |
| NaCl-KCl 50:50 | 900 K, two replicas | 0.175 | 0.002 / 0.008 | interface collapsed |

The mixture runs are consistent with a transition around 875-900 K and below
the NaCl result, but the evidence is incomplete. A clean KCl
freezing/lower-bracket run is missing from this campaign. An older 950 K run
retained some order but did not meet the final seed criterion, so it is not
used as primary evidence.

LiCl is excluded from the comparison. Its two-phase seed collapsed during
equilibration from 650 to 950 K, while a separate bulk LiCl crystal remained
ordered at 650 K. This points to a problem in the interface construction rather
than a defensible LiCl melting-point prediction.

## What was learned

An earlier campaign accepted seeds whose nominal solid halves were already
disordered. The resulting low-slope trajectories looked numerical but did not
measure interface motion. Requiring the seed order parameter before production,
and recording it after equilibration, changed the interpretation of those runs.

The useful outcome is methodological: aggregate test errors and visually
plausible trajectories were not enough. A seed-validity gate and hardware
agreement check prevented an invalid phase-behaviour claim. This does not show
that the potential is ready for thorium chemistry or composition screening.

## Next milestone

1. Design a targeted CP2K sampling plan spanning crystals, liquids, mixed
   compositions, distorted structures and relevant interfaces.
2. Expand the reference set with thorium-bearing chloride configurations.
3. Retrain and repeat sliced force, energy and stability checks on frozen
   holdouts.
4. Repair the two-phase protocol and obtain replicated brackets for the simple
   chloride controls.
5. Start LAMMPS composition screening only after those gates pass.
