#!/usr/bin/env python3
"""Two-phase solid-liquid direct-coexistence melting-point test.

Direct coexistence avoids the superheating bias of heating a defect-free
crystal. Below the melting point the liquid region grows more ordered; above
it the crystalline region loses order. The transition is estimated from the
temperature at which the interface is approximately stationary.

A run is accepted only if a crystalline half survives seed preparation:
``phi(seed) >= --phi0-min`` (default 0.15; an ideal half-solid box is about
0.25). The script retries seed construction once with a colder, longer solid
equilibration and exits with code 3 if the order check still fails.

Construction (no FixAtoms, no overcompression):
  - solid half : nx x nx x (nz/2) rocksalt cells, equilibrated solid.
  - liquid half: nx x nx x (nz/2) cells, z-stretched ~1.3x (so it relaxes to
    ~liquid density instead of being crushed), melted at ~1.6x Tm, cooled.
  - stack the two along z (identical x,y cross-section) -> one box with a
    solid-liquid interface (two interfaces under PBC). NPT production relaxes it.

Order parameter (interface is perpendicular to z, so measure IN-PLANE order):
  phi = mean over the x,y (200)-type Bragg vectors of |sum_Cl exp(iG.r)|^2/N_Cl^2
  on the chlorine FCC sublattice (ordered in the solid half, disordered in the
  melt, and well-defined even for a disordered NaCl-KCl solid solution). The z
  Bragg vector is dropped because the stacked box length is not commensurate with
  the solid's z spacing. phi rises when the system freezes, falls when it melts.
  Tm = zero crossing of d(phi)/dt vs T. PE/atom slope is the cross-check.

For a relative melting-point comparison, run the pure salts and the mixture on
the same temperature grid and with multiple independent replicas near the
transition. A collapsed seed is directional evidence, not an interface-velocity
measurement.

Usage (one system; run 3 in parallel, OMP_NUM_THREADS=16 each):
  OMP_NUM_THREADS=16 python scripts/twophase_melting.py \
      --model <.model> --head head1 --system NaCl \
      --temps 960,1040,1120 --device cpu --dtype float32
"""

import argparse
import json
import logging
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.build import bulk
from ase.io import read as ase_read
from ase.io import write as ase_write
from ase.md.langevin import Langevin
from ase.md.nptberendsen import NPTBerendsen
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results" / "generated" / "two_phase"

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

EXPERIMENTAL_TM = {"NaCl": 1074, "KCl": 1044, "LiCl": 883}  # K
CRYSTAL_A = {"NaCl": 5.64, "KCl": 6.29, "LiCl": 5.13}       # rocksalt cubic a


# =============================================================================
# Block builders (nx x nx x nz conventional rocksalt cells)
# =============================================================================

def build_pure_block(salt: str, nx: int, nz: int) -> Atoms:
    a = CRYSTAL_A[salt]
    at = bulk(salt, "rocksalt", a=a, cubic=True).repeat((nx, nx, nz))
    return at


def build_mixture_block(nx: int, nz: int, x_nacl: float = 0.50, seed: int = 42) -> Atoms:
    a_nacl = CRYSTAL_A["NaCl"]
    at = bulk("NaCl", "rocksalt", a=a_nacl, cubic=True).repeat((nx, nx, nz))
    syms = at.get_chemical_symbols()
    na_idx = [i for i, s in enumerate(syms) if s == "Na"]
    n_swap = int(round(len(na_idx) * (1.0 - x_nacl)))
    rng = np.random.default_rng(seed)
    for i in rng.choice(na_idx, size=n_swap, replace=False):
        syms[i] = "K"
    at.set_chemical_symbols(syms)
    a_mix = x_nacl * CRYSTAL_A["NaCl"] + (1 - x_nacl) * CRYSTAL_A["KCl"]
    at.set_cell(at.get_cell() * (a_mix / a_nacl), scale_atoms=True)
    return at


def make_block(system: str, nx: int, nz: int) -> Atoms:
    if system in ("NaCl-KCl", "NaClKCl"):
        return build_mixture_block(nx, nz, 0.50)
    return build_pure_block(system, nx, nz)


# =============================================================================
# Order parameter: in-plane S(G) on the Cl sublattice
# =============================================================================

def cl_inplane_order(atoms: Atoms, nx: int) -> float:
    """Mean of |sum_Cl exp(iG.r)|^2 / N_Cl^2 over the x and y (200)-type Bragg
    vectors (G = 2*pi*(2 nx)/L). ~1 perfect crystal cross-section, ~0 melt.
    Translation invariant; box-rescale invariant (G tracks the instantaneous L)."""
    syms = np.asarray(atoms.get_chemical_symbols())
    cl = syms == "Cl"
    r = atoms.get_positions()[cl]
    L = atoms.cell.lengths()
    n = int(cl.sum())
    if n == 0:
        return float("nan")
    vals = []
    for ax in (0, 1):
        phase = (2.0 * np.pi * (2 * nx) / L[ax]) * r[:, ax]
        s = np.exp(1j * phase).sum()
        vals.append((s.real ** 2 + s.imag ** 2) / (n * n))
    return float(np.mean(vals))


# =============================================================================
# Two-phase seed construction (solid block + separately-melted liquid block)
# =============================================================================

def _run_langevin(atoms, T, dt_fs, n_steps, friction=0.01):
    if n_steps <= 0:
        return
    dyn = Langevin(atoms, dt_fs * units.fs, temperature_K=T,
                   friction=friction / units.fs)
    dyn.run(n_steps)


def build_twophase_seed(system: str, nx: int, nz: int, calc, T_seed: float,
                        melt_T: float, dt_fs: float, solid_equil_ps: float,
                        melt_ps: float, cool_ps: float, z_expand: float = 1.30,
                        gap: float = 0.4, solid_equil_T: float = None):
    """Return a half-solid / half-liquid Atoms with the interface normal to z."""
    assert nz % 2 == 0, "nz must be even (half solid, half liquid)"
    nz_half = nz // 2
    ps = 1000.0 / dt_fs
    # Prep the solid half well below Tm so it stays crystalline even when the
    # coexistence target T (== T_seed for single-T runs) is above the model's Tm.
    solid_T = solid_equil_T if solid_equil_T else 0.85 * T_seed

    # --- solid half: equilibrate below Tm so it stays crystalline ---
    solid = make_block(system, nx, nz_half)
    solid.calc = calc
    MaxwellBoltzmannDistribution(solid, temperature_K=solid_T)
    Stationary(solid)
    _run_langevin(solid, solid_T, dt_fs, int(solid_equil_ps * ps))
    Ls = solid.cell.lengths()

    # --- liquid half: z-stretched so melting does not overcompress it ---
    liq = make_block(system, nx, nz_half)
    c0 = liq.cell.lengths()
    liq.set_cell([c0[0], c0[1], c0[2] * z_expand], scale_atoms=True)
    liq.calc = calc
    MaxwellBoltzmannDistribution(liq, temperature_K=melt_T)
    Stationary(liq)
    _run_langevin(liq, melt_T, dt_fs, int(melt_ps * ps))           # melt
    _run_langevin(liq, T_seed, dt_fs, int(cool_ps * ps), friction=0.03)  # cool
    Ll = liq.cell.lengths()

    # --- stack along z (identical x,y cross-section) ---
    sp = solid.get_positions()
    lp = liq.get_positions()
    lp = lp + np.array([0.0, 0.0, Ls[2] + gap])
    pos = np.vstack([sp, lp])
    syms = list(solid.get_chemical_symbols()) + list(liq.get_chemical_symbols())
    Lz = Ls[2] + Ll[2] + 2 * gap
    seed = Atoms(symbols=syms, positions=pos,
                 cell=[Ls[0], Ls[1], Lz], pbc=True)
    phi = cl_inplane_order(seed, nx)
    logger.info(f"    seed: {len(seed)} atoms, box z={Lz:.1f}A, in-plane phi={phi:.3f} "
                f"(solid half ~0.6-1.0, melt half ~0)")
    return seed


# =============================================================================
# Single-temperature coexistence run (NPT)
# =============================================================================

@dataclass
class CoexRun:
    T: float
    times_ps: list = field(default_factory=list)
    phi: list = field(default_factory=list)
    pe_per_atom: list = field(default_factory=list)
    temp_inst: list = field(default_factory=list)
    volume: list = field(default_factory=list)
    slope_phi_per_ps: float = 0.0
    slope_pe_per_ps: float = 0.0
    phi_start: float = 0.0
    phi_end: float = 0.0
    phi_post_equil: float = 0.0
    verdict: str = ""


def run_coexistence(seed: Atoms, calc, T: float, nx: int, dt_fs: float,
                    equil_ps: float, prod_ps: float, sample_ps: float,
                    taut_ps: float = 0.2, taup_ps: float = 2.0) -> CoexRun:
    atoms = seed.copy()
    atoms.calc = calc
    ps = 1000.0 / dt_fs
    n_atoms = len(atoms)
    MaxwellBoltzmannDistribution(atoms, temperature_K=T)
    Stationary(atoms)
    dyn = NPTBerendsen(
        atoms, timestep=dt_fs * units.fs, temperature_K=T,
        pressure_au=1.01325e5 * units.Pascal,
        compressibility_au=4.0e-11 / units.Pascal,
        taut=taut_ps * 1000 * units.fs, taup=taup_ps * 1000 * units.fs,
        fixcm=True,
    )
    dyn.run(int(equil_ps * ps))  # settle interface + density (discarded)

    run = CoexRun(T=float(T))
    run.phi_post_equil = round(cl_inplane_order(atoms, nx), 5)
    logger.info(f"    T={T:6.0f}K | phi after {equil_ps}ps equil = {run.phi_post_equil:.3f} "
                f"(seed was asserted crystalline; a crash here already means melting)")
    interval = max(1, int(sample_ps * ps))
    n_prod = int(prod_ps * ps)
    t0 = time.time()
    done_ps = 0.0
    for _ in range(0, n_prod, interval):
        dyn.run(interval)
        done_ps += interval / ps
        run.times_ps.append(round(done_ps, 4))
        run.phi.append(round(cl_inplane_order(atoms, nx), 5))
        run.pe_per_atom.append(round(atoms.get_potential_energy() / n_atoms, 5))
        run.temp_inst.append(round(atoms.get_temperature(), 1))
        run.volume.append(round(atoms.get_volume(), 1))

    t = np.array(run.times_ps)
    phi = np.array(run.phi)
    pe = np.array(run.pe_per_atom)
    if len(t) >= 2:
        run.slope_phi_per_ps = float(np.polyfit(t, phi, 1)[0])
        run.slope_pe_per_ps = float(np.polyfit(t, pe, 1)[0])
    run.phi_start = float(phi[0])
    run.phi_end = float(phi[-1])
    run.verdict = ("freezing (T<Tm)" if run.slope_phi_per_ps > 0 else
                   "melting (T>Tm)" if run.slope_phi_per_ps < 0 else "stationary")
    logger.info(f"    T={T:6.0f}K | phi {run.phi_start:.3f}->{run.phi_end:.3f} "
                f"| dphi/dt={run.slope_phi_per_ps:+.4f}/ps "
                f"| dPE/dt={run.slope_pe_per_ps*1000:+.2f} meV/at/ps "
                f"| {run.verdict:16s} | <T>={np.mean(run.temp_inst):.0f}K | {time.time()-t0:.0f}s")
    return run


def estimate_tm(runs) -> dict:
    runs = sorted(runs, key=lambda r: r.T)
    Ts = np.array([r.T for r in runs])
    sl = np.array([r.slope_phi_per_ps for r in runs])
    out = {"T_list": Ts.tolist(), "slope_phi": sl.tolist(),
           "Tm_K": None, "method": None, "bracket": None}
    if len(runs) < 2:
        return out
    for i in range(len(runs) - 1):
        s0, s1 = sl[i], sl[i + 1]
        if s0 > 0 >= s1 or (s0 >= 0 > s1):
            frac = s0 / (s0 - s1) if (s0 - s1) else 0.5
            out["Tm_K"] = float(Ts[i] + frac * (Ts[i + 1] - Ts[i]))
            out["method"] = "sign-change bracket"
            out["bracket"] = [float(Ts[i]), float(Ts[i + 1])]
            return out
    coef = np.polyfit(Ts, sl, 1)
    if coef[0] < 0:
        out["Tm_K"] = float(-coef[1] / coef[0])
        out["method"] = "regression root (NO bracket - extrapolated)"
    else:
        out["method"] = "indeterminate (all same sign)"
    return out


# =============================================================================
# Main
# =============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--head", default=None, help="optional head for a multi-head model")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--system", default="NaCl", help="NaCl | KCl | LiCl | NaCl-KCl")
    ap.add_argument("--nx", type=int, default=3, help="cross-section cells (>=3 for min image)")
    ap.add_argument("--nz", type=int, default=6, help="total long-axis cells (even)")
    ap.add_argument("--temps", default="960,1040,1120", help="comma list of T (K)")
    ap.add_argument("--dt", type=float, default=2.0)
    ap.add_argument("--equil-ps", type=float, default=2.0)
    ap.add_argument("--prod-ps", type=float, default=6.0)
    ap.add_argument("--sample-ps", type=float, default=0.1)
    ap.add_argument("--solid-equil-ps", type=float, default=2.0)
    ap.add_argument("--melt-ps", type=float, default=4.0)
    ap.add_argument("--cool-ps", type=float, default=2.0)
    ap.add_argument("--melt-T", type=float, default=None, help="default 1.6*Tm_ref")
    ap.add_argument("--solid-equil-T", type=float, default=None,
                    help="solid-half equilibration T (default 0.85*min(temps))")
    ap.add_argument("--phi0-min", type=float, default=0.15,
                    help="reject seeds with in-plane phi below this; "
                         "one auto-retry (colder+longer solid equil), then exit 3")
    ap.add_argument("--build-seed-only", action="store_true",
                    help="build+assert+save the seed (--seed-out required), then exit")
    ap.add_argument("--save-seed", action="store_true")
    ap.add_argument("--seed-out", default=None,
                    help="write the built two-phase seed to this path (.xyz) for reuse")
    ap.add_argument("--load-seed", default=None,
                    help="load a pre-built seed from this path (.xyz) and skip the build; "
                         "lets one seed feed many single-temp production jobs")
    ap.add_argument("--tag", default="")
    ap.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = ap.parse_args()

    temps = [float(x) for x in args.temps.split(",")]
    sysname = "NaCl-KCl" if args.system in ("NaCl-KCl", "NaClKCl") else args.system
    Tm_ref = EXPERIMENTAL_TM["KCl"] if sysname == "NaCl-KCl" else EXPERIMENTAL_TM[sysname]
    T_seed = float(min(temps))           # build seed near the low end of the grid
    melt_T = args.melt_T or 1.6 * Tm_ref

    logger.info("=" * 72)
    logger.info("TWO-PHASE (direct-coexistence) MELTING TEST")
    logger.info(f"system={sysname}  cell={args.nx}x{args.nx}x{args.nz}  "
                f"dt={args.dt}fs equil={args.equil_ps} prod={args.prod_ps}ps  temps={temps}")
    logger.info(f"model={args.model} head={args.head} dtype={args.dtype} device={args.device}")
    logger.info(f"OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS','unset')}")
    logger.info("=" * 72)

    from mace.calculators import MACECalculator
    kw = dict(model_paths=str(args.model), device=args.device, default_dtype=args.dtype)
    if args.head:
        kw["head"] = args.head
    calc = MACECalculator(**kw)
    logger.info("MACE model loaded.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.load_seed:
        logger.info(f"loading pre-built seed from {args.load_seed} (skipping build)...")
        seed = ase_read(args.load_seed)
        phi_seed = cl_inplane_order(seed, args.nx)
        logger.info(f"seed loaded: {len(seed)} atoms, phi={phi_seed:.3f}; "
                    f"composition {dict(zip(*np.unique(seed.get_chemical_symbols(), return_counts=True)))}")
        if phi_seed < args.phi0_min:
            logger.error(f"SEED REJECTED: phi={phi_seed:.3f} < {args.phi0_min} — no "
                         "crystalline half; a melting-point verdict would be invalid.")
            raise SystemExit(3)
    else:
        solid_T0 = args.solid_equil_T or 0.85 * T_seed
        phi_seed, seed = -1.0, None
        for attempt, (s_T, s_ps) in enumerate(
                [(solid_T0, args.solid_equil_ps),
                 (0.75 * solid_T0, 2.5 * args.solid_equil_ps)]):
            t_seed0 = time.time()
            logger.info(f"building two-phase seed (attempt {attempt+1}: T_seed={T_seed:.0f}K "
                        f"melt_T={melt_T:.0f}K solid_T={s_T:.0f}K solid_equil={s_ps:.1f}ps)...")
            seed = build_twophase_seed(sysname, args.nx, args.nz, calc, T_seed, melt_T,
                                       args.dt, s_ps, args.melt_ps, args.cool_ps,
                                       solid_equil_T=s_T)
            phi_seed = cl_inplane_order(seed, args.nx)
            logger.info(f"seed attempt {attempt+1} done in {time.time()-t_seed0:.0f}s, "
                        f"phi={phi_seed:.3f} (need >= {args.phi0_min})")
            if phi_seed >= args.phi0_min:
                break
        if phi_seed < args.phi0_min:
            logger.error(f"SEED BUILD FAILED after retry: phi={phi_seed:.3f} < {args.phi0_min}. "
                         "Not running production on a liquid box.")
            raise SystemExit(3)
        logger.info(f"seed accepted: phi={phi_seed:.3f}; composition "
                    f"{dict(zip(*np.unique(seed.get_chemical_symbols(), return_counts=True)))}")
        if args.seed_out:
            ase_write(args.seed_out, seed)
            logger.info(f"seed saved to {args.seed_out}")

    if args.build_seed_only:
        if not args.seed_out:
            logger.error("--build-seed-only requires --seed-out")
            raise SystemExit(2)
        logger.info("--build-seed-only: seed built, asserted and saved; exiting.")
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{sysname}_{stamp}" + (f"_{args.tag}" if args.tag else "")
    if args.save_seed:
        ase_write(str(args.output_dir / f"seed_{base}.xyz"), seed)

    runs = []
    for T in temps:
        runs.append(run_coexistence(seed, calc, T, args.nx, args.dt,
                                    args.equil_ps, args.prod_ps, args.sample_ps))

    tm = estimate_tm(runs)
    logger.info("=" * 72)
    logger.info(f"RESULT {sysname}: Tm(coex) = "
                f"{('%.0f K' % tm['Tm_K']) if tm['Tm_K'] else 'INDETERMINATE'}  [{tm['method']}]")
    if tm["bracket"]:
        logger.info(f"       bracketed {tm['bracket'][0]:.0f}-{tm['bracket'][1]:.0f} K; "
                    f"experimental pure ref {Tm_ref} K")
    logger.info("=" * 72)

    out = {"timestamp": datetime.now().isoformat(), "system": sysname,
           "model": Path(args.model).name, "head": args.head, "device": args.device,
           "dtype": args.dtype, "nx": args.nx, "nz": args.nz, "n_atoms": len(seed),
           "phi_seed": round(float(phi_seed), 5), "phi0_min": args.phi0_min,
           "dt_fs": args.dt, "equil_ps": args.equil_ps, "prod_ps": args.prod_ps,
           "melt_T": melt_T, "Tm_exp_reference": Tm_ref, "tm_estimate": tm,
           "runs": [asdict(r) for r in runs]}
    output_path = args.output_dir / f"twophase_{base}.json"
    with output_path.open("w") as f:
        json.dump(out, f, indent=2)
    logger.info(f"saved: {output_path}")


if __name__ == "__main__":
    main()
