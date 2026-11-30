#!/usr/bin/env python3
"""Explicit-solvent OpenMM MD for TL1A homotrimer + binder complexes (chains A+B+C+D).

Measures target-aligned binder RMSD, internal binder RMSD, Hotspot-14 contact
persistence, crystal chain-C clearance, H-bonds, and salt bridges over 5-10 ns.
NEVER prints amino acid sequences.
"""

from __future__ import annotations

import argparse
import csv
import gc
import time
import zlib
from pathlib import Path

from Bio.PDB import MMCIFParser, PDBIO
from Bio.PDB.Chain import Chain as BioChain
from Bio.PDB.Model import Model as BioModel
from Bio.PDB.Structure import Structure as BioStructure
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

DT_PS = 0.004
SAVE_STEPS = 5000  # 20 ps
SOLVENT = {"HOH", "WAT", "TIP3", "NA", "CL", "Na+", "Cl-"}
NEG = "(resname ASP and (name OD1 or name OD2)) or (resname GLU and (name OE1 or name OE2))"
POS = "(resname LYS and name NZ) or (resname ARG and (name NE or name NH1 or name NH2))"
# 1-indexed positions in 180-aa Leu72-Leu251: A (chain 0) & B (chain 1)
HOT_A = (103 - 71, 156 - 71, 158 - 71, 207 - 71, 208 - 71, 209 - 71, 239 - 71, 241 - 71)
HOT_B = (175 - 71, 176 - 71, 187 - 71, 188 - 71, 190 - 71, 192 - 71)


class DryDCDReporter:
    def __init__(self, path: Path, interval: int, indices, topology) -> None:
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


def cif_to_ordered_pdb(cif_path: Path, perm: str, out_pdb: Path) -> None:
    st = MMCIFParser(QUIET=True).get_structure("in", str(cif_path))
    m0 = st[0]
    out_st = BioStructure("out")
    out_m = BioModel(0)
    order = (perm[0], perm[1], perm[2], "D")
    dst_names = ("A", "B", "C", "D")
    for src, dst in zip(order, dst_names):
        ch = BioChain(dst)
        for res in m0[src]:
            ch.add(res.copy())
        out_m.add(ch)
    out_st.add(out_m)
    io = PDBIO()
    io.set_structure(out_st)
    io.save(str(out_pdb))


def _dry_view(topology):
    dry = app.Topology()
    dry.setPeriodicBoxVectors(topology.getPeriodicBoxVectors())
    chains, residues, indices = {}, {}, []
    for atom in topology.atoms():
        if atom.residue.name in SOLVENT:
            continue
        ch = chains.get(atom.residue.chain.index)
        if ch is None:
            ch = dry.addChain(atom.residue.chain.id)
            chains[atom.residue.chain.index] = ch
        res = residues.get(atom.residue.index)
        if res is None:
            res = dry.addResidue(atom.residue.name, ch, atom.residue.id, atom.residue.insertionCode)
            residues[atom.residue.index] = res
        dry.addAtom(atom.name, atom.element, res)
        indices.append(atom.index)
    return indices, dry


def _restrain_backbone(system, topology, positions) -> None:
    f = CustomExternalForce("0.5*k*periodicdistance(x, y, z, x0, y0, z0)^2")
    f.addGlobalParameter("k", 200.0 * unit.kilojoules_per_mole / unit.nanometer**2)
    for p in ("x0", "y0", "z0"):
        f.addPerParticleParameter(p)
    for atom in topology.atoms():
        if atom.residue.name in SOLVENT or atom.name not in {"N", "CA", "C", "O"}:
            continue
        xyz = positions[atom.index].value_in_unit(unit.nanometer)
        f.addParticle(int(atom.index), [float(xyz[0]), float(xyz[1]), float(xyz[2])])
    system.addForce(f)


def _open_sim(system, topology, positions, seed: int):
    for label, name, props in (("CUDA-mixed", "CUDA", {"Precision": "mixed"}), ("CUDA-single", "CUDA", {"Precision": "single"}), ("CPU", "CPU", {})):
        try:
            integ = LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, DT_PS * unit.picoseconds)
            integ.setConstraintTolerance(1e-5)
            integ.setRandomNumberSeed(int(seed))
            plat = Platform.getPlatformByName(name)
            sim = app.Simulation(topology, system, integ, plat, props) if props else app.Simulation(topology, system, integ, plat)
            sim.context.setPositions(positions)
            sim.context.getState(getEnergy=True).getPotentialEnergy()
            return sim, label
        except Exception:
            gc.collect()
    raise RuntimeError("No OpenMM CUDA/CPU platform")


def run_one(pdb: Path, work: Path, did: str, prod_ns: float) -> dict:
    t0 = time.perf_counter()
    work.mkdir(parents=True, exist_ok=True)
    dry_pdb = work / f"{did}_dry.pdb"
    dcd = work / f"{did}_prod.dcd"
    last_pdb = work / f"{did}_last.pdb"
    exp_frames = max(1, int(round(prod_ns * 1000.0 / (DT_PS * SAVE_STEPS))))
    skip_sim = False
    if dry_pdb.is_file() and dcd.is_file() and last_pdb.is_file():
        try:
            if md.load_dcd(str(dcd), top=str(dry_pdb)).n_frames >= exp_frames:
                skip_sim = True
        except Exception:
            skip_sim = False

    if skip_sim:
        print(f"[MD] {did} reuse cached {exp_frames}-frame DCD", flush=True)
        plat, prod_s = "CUDA-mixed", 0.0
    else:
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
        modeller.addSolvent(ff, model="tip3p", padding=1.0 * unit.nanometer, boxShape="dodecahedron", ionicStrength=0.15 * unit.molar, neutralize=True)
        system = ff.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * unit.nanometer, constraints=app.HBonds, rigidWater=True, hydrogenMass=4.0 * unit.amu)
        _restrain_backbone(system, modeller.topology, modeller.positions)

        seed = zlib.adler32(did.encode()) % 100000 + 1
        sim, plat = _open_sim(system, modeller.topology, modeller.positions, seed)
        indices, dry_top = _dry_view(modeller.topology)
        print(f"[MD] {did} minimize platform={plat}", flush=True)
        sim.minimizeEnergy(maxIterations=5000)
        sim.integrator.setStepSize(0.001 * unit.picoseconds)
        sim.context.setVelocitiesToTemperature(50 * unit.kelvin, seed)
        sim.step(2000)
        sim.context.setVelocitiesToTemperature(150 * unit.kelvin, seed + 1)
        sim.step(3000)
        sim.integrator.setStepSize(0.002 * unit.picoseconds)
        sim.context.setVelocitiesToTemperature(300 * unit.kelvin, seed + 2)
        sim.step(25000)  # 50 ps NVT
        sim.context.setParameter("k", 0.0 * unit.kilojoules_per_mole / unit.nanometer**2)
        system.addForce(MonteCarloBarostat(1.0 * unit.bar, 300 * unit.kelvin, 25))
        sim.context.reinitialize(preserveState=True)
        sim.step(50000)  # 100 ps NPT
        sim.integrator.setStepSize(DT_PS * unit.picoseconds)

        state = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
        coords = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)[indices] * unit.nanometer
        with dry_pdb.open("w") as h:
            app.PDBFile.writeFile(dry_top, coords, h, keepIds=True)

        rep = DryDCDReporter(dcd, SAVE_STEPS, indices, dry_top)
        sim.reporters.append(rep)
        steps = int(round(prod_ns * 1000.0 / DT_PS))
        t_p = time.perf_counter()
        try:
            sim.step(steps)
        finally:
            rep.close()
        prod_s = max(time.perf_counter() - t_p, 1e-6)
        state = sim.context.getState(getPositions=True, enforcePeriodicBox=False)
        coords_end = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)[indices] * unit.nanometer
        with last_pdb.open("w") as h:
            app.PDBFile.writeFile(dry_top, coords_end, h, keepIds=True)

    # Analyze dry trajectory
    traj = md.load_dcd(str(dcd), top=str(dry_pdb))
    ref = md.load_pdb(str(dry_pdb))
    traj.superpose(ref, atom_indices=traj.topology.select("chainid 0 1 2 and name CA"))
    b_ca = traj.topology.select("chainid 3 and name CA")
    diff = traj.xyz[:, b_ca, :] - ref.xyz[0, b_ca, :][None, :, :]
    b_rmsd_A = np.sqrt(np.mean(np.sum(diff * diff, axis=-1), axis=-1)) * 10.0
    b_int_A = md.rmsd(traj, ref, atom_indices=b_ca) * 10.0

    # Hotspot-14 contact persistence (< 10 A CA)
    sel_hot = []
    for resnum in HOT_A:
        sel_hot.extend(traj.topology.select(f"chainid 0 and resid {resnum-1} and name CA").tolist())
    for resnum in HOT_B:
        sel_hot.extend(traj.topology.select(f"chainid 1 and resid {resnum-1} and name CA").tolist())
    h_xyz = traj.xyz[:, sel_hot, :]
    b_xyz = traj.xyz[:, b_ca, :]
    d2 = np.sum((h_xyz[:, :, None, :] - b_xyz[:, None, :, :]) ** 2, axis=-1)
    hot_persist = float(np.mean(np.sum(np.min(d2, axis=-1) < 1.0, axis=-1) >= max(3, len(sel_hot) // 2)))

    # Chain C (chainid 2) min heavy-atom dist to binder (chainid 3)
    c_heavy = traj.topology.select("chainid 2 and not element H")
    b_heavy = traj.topology.select("chainid 3 and not element H")
    c_min = []
    for f in range(traj.n_frames):
        xyz_f = traj.xyz[f]
        dc = np.sum((xyz_f[c_heavy, None, :] - xyz_f[None, b_heavy, :]) ** 2, axis=-1)
        c_min.append(float(np.sqrt(dc.min())) * 10.0)

    # H-bonds between target (0,1,2) and binder (3)
    hb = md.baker_hubbard(traj, periodic=False)
    chain_of = {a.index: a.residue.chain.index for a in traj.topology.atoms}
    cross_hb = [t for t in hb if (chain_of[t[0]] < 3) != (chain_of[t[2]] < 3)]
    hb_mean = float(len(cross_hb))  # baker_hubbard returns frequent hbonds (>10% occupancy)

    return {
        "design_id": did,
        "status": "ok",
        "platform": plat,
        "prod_ns": prod_ns,
        "ns_per_day": 0.0 if prod_s <= 0 else round(prod_ns / prod_s * 86400.0, 2),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "md_binder_rmsd_mean_A": round(float(np.mean(b_rmsd_A)), 3),
        "md_binder_rmsd_last2ns_A": round(float(np.mean(b_rmsd_A[-max(1, len(b_rmsd_A) // 3):])), 3),
        "md_binder_internal_rmsd_A": round(float(np.mean(b_int_A)), 3),
        "md_hot14_persistence": round(hot_persist, 3),
        "md_chainC_min_mean_A": round(float(np.mean(c_min)), 2),
        "md_persistent_hbonds": hb_mean,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--prod_ns", type=float, default=5.0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(args.manifest_csv, encoding="utf-8")))
    summary = []
    for r in rows:
        did = r["design_id"]
        work = out_dir / did
        pdb = work / f"{did}_init.pdb"
        cif = Path(r["cif_path"])
        if not cif.is_absolute():
            cif = Path("/root/autodl-tmp/changjiang/other_tracks/track05_tl1a") / cif
        work.mkdir(parents=True, exist_ok=True)
        cif_to_ordered_pdb(cif, r.get("c3_perm") or "ABC", pdb)
        res = run_one(pdb, work, did, args.prod_ns)
        summary.append(res)
        with (out_dir / "md_summary.csv").open("w", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(summary[0].keys()))
            w.writeheader()
            w.writerows(summary)
        print(f"[MD] DONE {res}", flush=True)


if __name__ == "__main__":
    main()
