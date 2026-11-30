#!/usr/bin/env python3
"""Explicit-solvent OpenMM MD for two-chain complexes.

Chain A is the 219-residue receptor and chain B is the binder. Trajectory files
store protein atoms only. This script never prints amino-acid sequences.
"""
from __future__ import annotations

import argparse
import csv
import gc
import sys
import time
import zlib
from pathlib import Path

import mdtraj as md
import numpy as np
from openmm import (
    CustomExternalForce,
    LangevinMiddleIntegrator,
    MonteCarloBarostat,
    Platform,
)
from openmm import app, unit
from pdbfixer import PDBFixer

COLS = [
    "design_id", "group", "status", "platform", "ns_per_day", "elapsed_sec",
    "md_binder_rmsd_mean_A", "md_binder_rmsd_max_A", "md_binder_rmsd_last2ns_A",
    "md_binder_internal_rmsd_A", "md_epi16_contact_persistence",
    "md_hot3_v58_mean_A", "md_hot3_l80_mean_A", "md_hot3_y139_mean_A",
    "md_hbond_mean", "md_saltbridge_mean", "md_complex_stable_flag",
]
EPI16 = (31, 33, 57, 58, 59, 77, 78, 79, 80, 81, 82, 83, 138, 139, 192, 193)
HOT = (("md_hot3_v58_mean_A", 58), ("md_hot3_l80_mean_A", 80), ("md_hot3_y139_mean_A", 139))
SOLVENT = {"HOH", "WAT", "TIP3", "NA", "CL", "Na+", "Cl-"}
NEG = "(resname ASP and (name OD1 or name OD2)) or (resname GLU and (name OE1 or name OE2))"
POS = "(resname LYS and name NZ) or (resname ARG and (name NE or name NH1 or name NH2))"
DT_PS = 0.004
SAVE_STEPS = 5000  # 20 ps


def _log(msg: str) -> None:
    print(f"[MD] {msg}", flush=True)


def _fmt(value, digits: int) -> str:
    return f"{float(value):.{digits}f}"


class DryDCDReporter:
    def __init__(self, path: Path, interval: int, indices, topology) -> None:
        self.path = path
        self.interval = interval
        self.indices = np.asarray(indices, dtype=int)
        self._fh = open(path, "wb")
        self._dcd = app.DCDFile(self._fh, topology, DT_PS * unit.picosecond, 0, interval)

    def describeNextReport(self, simulation):
        step = self.interval - (simulation.currentStep % self.interval)
        return (step, True, False, False, False, False)

    def report(self, simulation, state) -> None:
        pos = state.getPositions(asNumpy=True)
        if unit.is_quantity(pos):
            pos = pos.value_in_unit(unit.nanometer)
        self._dcd.writeModel(np.asarray(pos)[self.indices] * unit.nanometer, periodicBoxVectors=state.getPeriodicBoxVectors())

    def close(self) -> None:
        self._fh.close()


def _dry_view(topology):
    dry = app.Topology()
    dry.setPeriodicBoxVectors(topology.getPeriodicBoxVectors())
    chains, residues, indices = {}, {}, []
    for atom in topology.atoms():
        if atom.residue.name in SOLVENT:
            continue
        chain = chains.get(atom.residue.chain.index)
        if chain is None:
            chain = dry.addChain(atom.residue.chain.id)
            chains[atom.residue.chain.index] = chain
        res = residues.get(atom.residue.index)
        if res is None:
            res = dry.addResidue(atom.residue.name, chain, atom.residue.id, atom.residue.insertionCode)
            residues[atom.residue.index] = res
        dry.addAtom(atom.name, atom.element, res)
        indices.append(atom.index)
    return indices, dry


def _restrain_backbone(system, topology, positions) -> None:
    force = CustomExternalForce("0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2")
    force.addGlobalParameter("k", 200.0 * unit.kilojoules_per_mole / unit.nanometer**2)
    force.addPerParticleParameter("x0")
    force.addPerParticleParameter("y0")
    force.addPerParticleParameter("z0")
    for atom in topology.atoms():
        if atom.residue.name in SOLVENT or atom.name not in {"N", "CA", "C", "O"}:
            continue
        xyz = positions[atom.index].value_in_unit(unit.nanometer)
        force.addParticle(int(atom.index), [float(xyz[0]), float(xyz[1]), float(xyz[2])])
    system.addForce(force)


def _open_simulation(system, topology, positions, seed: int):
    trials = (
        ("CUDA-mixed", "CUDA", {"Precision": "mixed"}),
        ("CUDA-single", "CUDA", {"Precision": "single"}),
        ("OpenCL-mixed", "OpenCL", {"Precision": "mixed"}),
        ("CPU", "CPU", {}),
    )
    errors = []
    for label, name, props in trials:
        sim = None
        integ = LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, DT_PS * unit.picoseconds)
        integ.setConstraintTolerance(1e-5)
        integ.setRandomNumberSeed(int(seed))
        try:
            platform = Platform.getPlatformByName(name)
            sim = app.Simulation(topology, system, integ, platform, props) if props else app.Simulation(
                topology, system, integ, platform
            )
            sim.context.setPositions(positions)
            sim.context.getState(getEnergy=True).getPotentialEnergy()
            return sim, label
        except Exception as exc:
            errors.append(f"{label}:{exc.__class__.__name__}")
            del sim
            gc.collect()
    raise RuntimeError("no OpenMM platform (" + ",".join(errors) + ")")


def _prepare(pdb: Path):
    fixer = PDBFixer(filename=str(pdb))
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.4)
    ff = app.ForceField("amber14-all.xml", "amber14/tip3p.xml")
    modeller = app.Modeller(fixer.topology, fixer.positions)
    modeller.addSolvent(
        ff,
        model="tip3p",
        padding=1.0 * unit.nanometer,
        boxShape="dodecahedron",
        ionicStrength=0.15 * unit.molar,
        neutralize=True,
    )
    system = ff.createSystem(
        modeller.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=1.0 * unit.nanometer,
        constraints=app.HBonds,
        rigidWater=True,
        hydrogenMass=4.0 * unit.amu,
    )
    _restrain_backbone(system, modeller.topology, modeller.positions)
    return system, modeller


def _write_pdb(path: Path, topology, positions, indices) -> None:
    if unit.is_quantity(positions):
        positions = positions.value_in_unit(unit.nanometer)
    coords = np.asarray(positions)[np.asarray(indices, dtype=int)] * unit.nanometer
    with path.open("w") as handle:
        app.PDBFile.writeFile(topology, coords, handle, keepIds=True)


def run_dynamics(pdb: Path, work: Path, did: str, prod_ns: float, require_cuda: bool) -> None:
    system, modeller = _prepare(pdb)
    seed = zlib.adler32(did.encode()) % 100000 + 1
    sim, platform = _open_simulation(system, modeller.topology, modeller.positions, seed)
    if require_cuda and not platform.startswith("CUDA"):
        raise RuntimeError(f"CUDA required, got {platform}")
    indices, dry_top = _dry_view(modeller.topology)
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    _log(f"{did} minimize platform={platform}")
    sim.minimizeEnergy(maxIterations=5000)
    # Staged warmup to prevent NaN on AI-predicted interfaces:
    # 5 ps at 1 fs (50 K -> 300 K) -> 100 ps NVT at 2 fs -> 200 ps NPT at 2 fs -> 4 fs production
    sim.integrator.setStepSize(0.001 * unit.picoseconds)
    sim.context.setVelocitiesToTemperature(50 * unit.kelvin, seed)
    sim.step(2000)  # 2 ps at 50 K
    sim.context.setVelocitiesToTemperature(150 * unit.kelvin, seed + 1)
    sim.step(3000)  # 3 ps at 150 K
    sim.integrator.setStepSize(0.002 * unit.picoseconds)
    sim.context.setVelocitiesToTemperature(300 * unit.kelvin, seed + 2)
    _log(f"{did} nvt 100 ps (2fs)")
    sim.step(50000)
    sim.context.setParameter("k", 0.0 * unit.kilojoules_per_mole / unit.nanometer**2)
    system.addForce(MonteCarloBarostat(1.0 * unit.bar, 300 * unit.kelvin, 25))
    sim.context.reinitialize(preserveState=True)
    _log(f"{did} npt 200 ps (2fs)")
    sim.step(100000)
    sim.integrator.setStepSize(DT_PS * unit.picoseconds)
    state = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
    _write_pdb(work / f"{did}_dry.pdb", dry_top, state.getPositions(asNumpy=True), indices)
    reporter = DryDCDReporter(work / f"{did}_prod.dcd", SAVE_STEPS, indices, dry_top)
    sim.reporters.append(reporter)
    prod_steps = int(round(prod_ns * 1000.0 / DT_PS))
    _log(f"{did} prod {prod_ns:.2f} ns (4fs HMR4)")
    t_prod = time.perf_counter()
    try:
        sim.step(prod_steps)
    finally:
        reporter.close()
    prod_sec = max(time.perf_counter() - t_prod, 1e-6)
    state = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
    _write_pdb(work / f"{did}_last.pdb", dry_top, state.getPositions(asNumpy=True), indices)
    (work / "platform.txt").write_text(platform + "\n")
    (work / "prod_ns.txt").write_text(f"{prod_ns:.4f}\n")
    (work / "elapsed_sec.txt").write_text(f"{time.perf_counter() - t0:.3f}\n")
    (work / "ns_per_day.txt").write_text(f"{prod_ns / prod_sec * 86400.0:.4f}\n")


def _min_series(xyz: np.ndarray, sel, other: np.ndarray) -> np.ndarray:
    block = xyz[:, sel, :]
    out = np.empty(xyz.shape[0], dtype=float)
    for i in range(xyz.shape[0]):
        delta = block[i, :, None, :] - other[i, None, :, :]
        out[i] = np.sqrt((delta * delta).sum(-1).min())
    return out


def _salt_mean(traj) -> float:
    pairs = []
    for chain_neg, chain_pos in ((0, 1), (1, 0)):
        a = traj.topology.select(f"chainid {chain_neg} and ({NEG})")
        b = traj.topology.select(f"chainid {chain_pos} and ({POS})")
        if len(a) and len(b):
            pairs.append((a, b))
    res = {atom.index: atom.residue.index for atom in traj.topology.atoms}
    total = 0.0
    for frame in range(traj.n_frames):
        seen = set()
        for a, b in pairs:
            delta = traj.xyz[frame, a][:, None, :] - traj.xyz[frame, b][None, :, :]
            ii, jj = np.where((delta * delta).sum(-1) < 0.16)
            for i, j in zip(ii, jj):
                seen.add((res[int(a[i])], res[int(b[j])]))
        total += len(seen)
    return total / max(traj.n_frames, 1)


def analyze(work: Path, did: str, group: str) -> dict:
    traj = md.load_dcd(str(work / f"{did}_prod.dcd"), top=str(work / f"{did}_dry.pdb"))
    if traj.n_chains != 2 or sum(res.chain.index == 0 for res in traj.topology.residues) != 219:
        raise RuntimeError(f"{did} dry topology is not receptor(219)+binder")
    ca_rec = traj.topology.select("chainid 0 and name CA")
    ca_b = traj.topology.select("chainid 1 and name CA")
    bind_h = traj.topology.select("chainid 1 and not element H")
    pose = traj[:]
    pose.superpose(pose, frame=0, atom_indices=ca_rec)
    rmsd = md.rmsd(pose, pose, frame=0, atom_indices=ca_b) * 10.0
    internal = traj[:]
    internal.superpose(internal, frame=0, atom_indices=ca_b)
    rmsd_i = md.rmsd(internal, internal, frame=0, atom_indices=ca_b) * 10.0
    body = rmsd[1:] if rmsd.size > 1 else rmsd
    last_n = min(int(round(2.0 / 0.020)), rmsd.size)
    fracs = []
    other = traj.xyz[:, bind_h, :]
    for resseq in EPI16:
        sel = traj.topology.select(f"chainid 0 and resSeq {resseq} and not element H")
        if len(sel) == 0:
            continue
        fracs.append(float(np.mean(_min_series(traj.xyz, sel, other) < 0.45)))
    persist = float(np.mean(fracs))
    hot = {name: float(_min_series(traj.xyz, traj.topology.select(
        f"chainid 0 and resSeq {resseq} and not element H"), other).mean() * 10.0) for name, resseq in HOT}
    chains = np.array([atom.residue.chain.index for atom in traj.topology.atoms])
    hbonds = 0
    for frame in md.wernet_nilsson(traj, periodic=False):
        if len(frame) == 0:
            continue
        hbonds += int(np.count_nonzero(chains[frame[:, 0].astype(int)] != chains[frame[:, 2].astype(int)]))
    hbond_mean = hbonds / traj.n_frames
    salt_mean = _salt_mean(traj)
    stable = int(float(rmsd[-last_n:].mean()) <= 5.0 and persist >= 0.50 and max(hot.values()) <= 6.0)
    return {
        "design_id": did,
        "group": group,
        "status": "ok",
        "platform": (work / "platform.txt").read_text().strip(),
        "ns_per_day": _fmt((work / "ns_per_day.txt").read_text(), 2),
        "elapsed_sec": _fmt((work / "elapsed_sec.txt").read_text(), 1),
        "md_binder_rmsd_mean_A": _fmt(body.mean(), 3),
        "md_binder_rmsd_max_A": _fmt(body.max(), 3),
        "md_binder_rmsd_last2ns_A": _fmt(rmsd[-last_n:].mean(), 3),
        "md_binder_internal_rmsd_A": _fmt((rmsd_i[1:] if rmsd_i.size > 1 else rmsd_i).mean(), 3),
        "md_epi16_contact_persistence": _fmt(persist, 4),
        "md_hbond_mean": _fmt(hbond_mean, 3),
        "md_saltbridge_mean": _fmt(salt_mean, 3),
        "md_complex_stable_flag": str(stable),
        **{key: _fmt(val, 3) for key, val in hot.items()},
    }


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _upsert(path: Path, row: dict) -> None:
    rows = [item for item in _read_csv(path) if item.get("design_id") != row["design_id"]]
    rows.append({key: row.get(key, "") for key in COLS})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def _finished(work: Path, did: str, prod_ns: float) -> bool:
    marker = work / "prod_ns.txt"
    needed = [
        marker, work / "platform.txt", work / "ns_per_day.txt", work / "elapsed_sec.txt",
        work / f"{did}_prod.dcd", work / f"{did}_dry.pdb", work / f"{did}_last.pdb",
    ]
    if not all(path.is_file() and path.stat().st_size > 0 for path in needed):
        return False
    try:
        return abs(float(marker.read_text().strip()) - float(prod_ns)) < 1e-6
    except ValueError:
        return False


def _error_row(did: str, group: str, exc: Exception) -> dict:
    text = f"error:{exc.__class__.__name__}:{exc}"[:180].replace("\n", " ")
    row = {key: "" for key in COLS}
    row.update({"design_id": did, "group": group, "status": text})
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenMM explicit-solvent complex MD")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--inputs_dir", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--prod_ns", type=float, default=10.0)
    parser.add_argument("--smoke_only", action="store_true")
    parser.add_argument("--require_cuda", action="store_true")
    args = parser.parse_args()
    if args.prod_ns <= 0:
        raise SystemExit("--prod_ns must be positive")
    if args.smoke_only:
        args.prod_ns = 0.05
    with args.manifest.open(newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if args.smoke_only:
        rows = rows[:1]
    if not rows:
        raise SystemExit("manifest has no rows")
    summary = args.out_dir / "md_summary.csv"
    done = {row["design_id"] for row in _read_csv(summary) if row.get("status") == "ok"}
    failures = 0
    for row in rows:
        did, group = row["design_id"].strip(), row.get("group", "").strip()
        work = args.out_dir / did
        if did in done and _finished(work, did, args.prod_ns):
            _log(f"{did} skip completed")
            continue
        pdb = args.inputs_dir / f"{did}.pdb"
        if not pdb.is_file():
            alt = Path(row.get("pdb_path") or "")
            pdb = alt if alt.is_file() else pdb
        try:
            if not _finished(work, did, args.prod_ns):
                if not pdb.is_file():
                    raise FileNotFoundError(pdb.name)
                run_dynamics(pdb, work, did, args.prod_ns, args.require_cuda)
            result = analyze(work, did, group)
            _log(f"{did} ok platform={result['platform']} ns_per_day={result['ns_per_day']}")
        except Exception as exc:
            result = _error_row(did, group, exc)
            failures += 1
            _log(f"{did} FAILED {result['status']}")
        _upsert(summary, result)
    if failures:
        raise SystemExit(f"{failures} design(s) failed")


if __name__ == "__main__":
    main()
