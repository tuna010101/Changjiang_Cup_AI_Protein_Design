#!/root/autodl-tmp/changjiang/envs/bindcraft/bin/python
"""CPU-only local directed evolution for the zero-hotspot PXDesign champions.

Two engines, then one shared ref2015 FastRelax so every number is comparable
to its own parent:

  * Engine A — PyRosetta 2026 interface saturation (no cysteine) plus
    interface FastDesign. Target sequence and target backbone stay fixed;
    coordinate constraints hold the starting backbone.
  * Engine B — soluble ProteinMPNN v_48_020 (the soluble checkpoint whose
    ``W_e`` fingerprint matches ``soluble_v_48_020.pt``), chain A fixed,
    cysteine omitted. Surface mode redesigns only exposed non-contact binder
    sites; full mode resamples the whole binder at T=0.08.

Nothing in this process is allowed to see a GPU. Worker count is hard-capped
at 24. On a 16-core host the default is 8, and workers are niced so a GPU
design job keeps the CPU.

Example:
  python scripts/11_local_directed_evolution.py --workers 8
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path

# Hide accelerators before any scientific import. This process is CPU-only.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

ROOT = Path("/root/autodl-tmp/changjiang")
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

RANKED_CSV = ROOT / "runs/esmfold2_pxdesign_b1/pxdesign_b1_4way_ranked.csv"
STRUCT_DIR = Path("/root/autodl-cloud/changjiang_sync/pxdesign_b1_esmfold2/structures")
OUT_DIR = ROOT / "runs/directed_evo_pilot"
DALPHABALL = ROOT / "tools" / "BindCraft" / "functions" / "DAlphaBall.gcc"
NOVELTY_DIR = ROOT / "data" / "novelty_db"
SOLUBLE_PT = (
    ROOT / "tools/mosaic/src/mosaic/proteinmpnn/weights/soluble_v_48_020.pt"
)

SCHEMA = 1
MAX_WORKERS = 24
CONTACT_A = 6.0
SECOND_SHELL_A = 6.0
PACK_NEIGHBOR_A = 8.0
N_SINGLES = 5
N_COMBOS = 3
N_FASTDESIGN = 6
N_SURFACE = 8
N_FULL = 8
EXPOSED_SASA = 20.0
DESIGN_AAS = "ADEFGHIKLMNPQRSTVWY"
STANDARD_AAS = set("ACDEFGHIKLMNPQRSTVWY")
HYDROPHILIC_BIAS = {
    "K": 1.2, "R": 1.2, "E": 1.2, "D": 1.0, "N": 1.0, "Q": 1.0, "S": 0.8, "T": 0.8,
    "A": -0.4, "V": -0.8, "L": -0.8, "I": -0.8, "M": -0.6, "F": -1.0, "W": -1.0,
}
AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}

_SFX = None
_BUNS = None

CSV_FIELDS = [
    "global_rank",
    "family_rank",
    "design_id",
    "parent_id",
    "novelty_safe_id",
    "leaderboard_rank",
    "engine",
    "mutations",
    "n_mutations",
    "sequence",
    "length",
    "pyr_dG",
    "pyr_sc_value",
    "pyr_unsat_hbonds",
    "pyr_dSASA",
    "pyr_hbonds_int",
    "parent_pyr_dG",
    "parent_pyr_sc_value",
    "parent_pyr_unsat_hbonds",
    "delta_pyr_dG",
    "delta_pyr_sc_value",
    "delta_unsat_hbonds",
    "beats_parent",
    "cys_count",
    "n_NG",
    "n_NS",
    "n_DG",
    "n_nxst",
    "chem_hotspot_count",
    "net_charge",
    "pI",
    "gravy",
    "max_hydro_run",
    "sasa_hydrophobic_fraction",
    "sap_score",
    "max_known_identity_cov80",
    "closest_known",
    "safety_pass",
    "elite",
    "relax_ca_rms",
    "scan_delta_approx_dG",
    "n_interface",
    "n_second_shell",
    "status",
    "error",
]


def _nice() -> None:
    try:
        os.nice(10)
    except OSError:
        pass


def resolve_workers(requested: int) -> int:
    """Never exceed 24, and never take the whole box when a GPU job is live."""
    nproc = os.cpu_count() or 1
    hard = min(MAX_WORKERS, nproc)
    if nproc >= 32:
        default = min(MAX_WORKERS, nproc - 4)
    else:
        # 16-core host: leave at least 4 cores, and stay at 8 by default.
        default = max(1, min(8, nproc - 4))
    chosen = default if requested <= 0 else requested
    return max(1, min(chosen, hard, default if nproc < 32 else hard))


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _load_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("schema") != SCHEMA or payload.get("status") != "ok":
        return None
    return payload


def chem_hotspots(seq: str) -> dict:
    """Match the leaderboard: chem = n_NG + n_NS + n_DG + N-X-S/T (X != P)."""
    n_ng = seq.count("NG")
    n_ns = seq.count("NS")
    n_dg = seq.count("DG")
    n_nxst = sum(
        1
        for i in range(len(seq) - 2)
        if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in "ST"
    )
    return {
        "n_NG": n_ng,
        "n_NS": n_ns,
        "n_DG": n_dg,
        "n_nxst": n_nxst,
        "chem_hotspot_count": n_ng + n_ns + n_dg + n_nxst,
        "cys_count": seq.count("C"),
    }


def chemistry_clean(seq: str) -> bool:
    if not seq or not set(seq).issubset(STANDARD_AAS - {"C"}):
        return False
    hot = chem_hotspots(seq)
    return hot["cys_count"] == 0 and hot["chem_hotspot_count"] == 0


def mutation_list(wt: str, mutant: str) -> list[str]:
    if len(wt) != len(mutant):
        raise ValueError(f"长度不一致 {len(wt)} vs {len(mutant)}")
    return [f"{a}{i}{b}" for i, (a, b) in enumerate(zip(wt, mutant), start=1) if a != b]


def apply_mutations(wt: str, mutations: list[tuple[int, str]]) -> str:
    chars = list(wt)
    for index, aa in mutations:
        if aa == "C":
            raise ValueError("禁止半胱氨酸")
        chars[index] = aa
    return "".join(chars)


def isoelectric_point(seq: str) -> float:
    """Bjellqvist pI, same bracket as scripts/08_cluster_and_select_top20.py."""
    if not seq:
        return float("nan")
    pos_pk = {"K": 10.0, "R": 12.0, "H": 5.98}
    neg_pk = {"D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}
    pk_n = {"A": 7.59, "M": 7.0, "S": 6.93, "P": 8.36, "T": 6.82, "V": 7.44, "E": 7.7}
    pk_c = {"D": 4.55, "E": 4.75}
    nterm = pk_n.get(seq[0], 7.5)
    cterm = pk_c.get(seq[-1], 3.55)
    counts = {aa: seq.count(aa) for aa in "KRHDECY"}

    def charge(ph: float) -> float:
        positive = 1.0 / (10 ** (ph - nterm) + 1.0)
        for aa, pka in pos_pk.items():
            positive += counts[aa] / (10 ** (ph - pka) + 1.0)
        negative = 1.0 / (10 ** (cterm - ph) + 1.0)
        for aa, pka in neg_pk.items():
            negative += counts[aa] / (10 ** (pka - ph) + 1.0)
        return positive - negative

    lo, hi = 1.0, 14.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if charge(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def select_parents(ranked_csv: Path, n: int) -> list[dict]:
    rows = list(csv.DictReader(ranked_csv.open(encoding="utf-8")))
    chosen = []
    for row in rows:
        if int(float(row["chem_hotspot_count"])) != 0:
            continue
        if int(float(row["cys_count"])) != 0:
            continue
        struct = STRUCT_DIR / f"{row['design_id']}.cif"
        if not struct.is_file():
            raise SystemExit(f"缺少 ESMFold2 结构: {struct}")
        chosen.append(
            {
                "leaderboard_rank": int(float(row["rank"])),
                "design_id": row["design_id"],
                "novelty_safe_id": row["novelty_safe_id"],
                "struct": str(struct),
                "leaderboard_dG": float(row["pyr_dG"]),
                "leaderboard_sc": float(row["pyr_sc_value"]),
                "leaderboard_unsat": float(row["pyr_unsat_hbonds"]),
                "leaderboard_identity": float(row["max_known_identity_cov80"]),
            }
        )
        if len(chosen) >= n:
            break
    if len(chosen) < n:
        raise SystemExit(f"化学热点为 0 的冠军只有 {len(chosen)} 株，不足 {n}")
    return chosen


def _worker_init(dalphaball: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    _nice()
    global _SFX, _BUNS
    import pyrosetta
    from pyrosetta.rosetta.protocols.rosetta_scripts import XmlObjects

    pyrosetta.init(
        "-mute all -ignore_unrecognized_res true -load_PDB_components false "
        "-multithreading:total_threads 1 -constant_seed "
        f"-jran 1111111 -holes:dalphaball {dalphaball}",
        silent=True,
    )
    _SFX = pyrosetta.create_score_function("ref2015")
    if _SFX.get_name() != "ref2015":
        raise RuntimeError(f"打分函数不是 ref2015: {_SFX.get_name()}")
    xml = """
<ROSETTASCRIPTS>
  <SCOREFXNS>
    <ScoreFunction name="ref2015" weights="ref2015"/>
  </SCOREFXNS>
  <FILTERS>
    <BuriedUnsatHbonds name="buns" report_all_heavy_atom_unsats="true" scorefxn="ref2015"
      ignore_surface_res="false" use_ddG_style="true" dalphaball_sasa="1"
      probe_radius="1.1" burial_cutoff_apo="0.2" confidence="0"/>
  </FILTERS>
  <PROTOCOLS>
    <Add filter_name="buns"/>
  </PROTOCOLS>
</ROSETTASCRIPTS>
""".strip()
    _BUNS = XmlObjects.create_from_string(xml).get_filter("buns")


def _set_seed(seed: int) -> None:
    import pyrosetta

    pyrosetta.rosetta.basic.random.init_random_generators(int(seed) % 2147483646, "mt19937")


def _chain_indices(pose) -> tuple[list[int], list[int], str, str]:
    info = pose.pdb_info()
    groups: dict[str, list[int]] = {}
    for index in range(1, pose.total_residue() + 1):
        if not pose.residue(index).is_protein():
            continue
        chain = str(info.chain(index)).strip() or "?"
        groups.setdefault(chain, []).append(index)
    if "A" in groups and "B" in groups and len(groups["A"]) >= 180 and len(groups["B"]) <= 120:
        return groups["A"], groups["B"], "A", "B"
    target = max(groups, key=lambda key: len(groups[key]))
    binder = min((key for key in groups if key != target), key=lambda key: abs(len(groups[key]) - 70))
    return groups[target], groups[binder], target, binder


def _sequence(pose, indices: list[int]) -> str:
    return "".join(pose.residue(i).name1() for i in indices)


def _min_heavy_distance(pose, left: int, right: int) -> float:
    ra = pose.residue(left)
    rb = pose.residue(right)
    best = 1e9
    for ia in range(1, ra.nheavyatoms() + 1):
        xyz = ra.xyz(ia)
        for ib in range(1, rb.nheavyatoms() + 1):
            dist2 = xyz.distance_squared(rb.xyz(ib))
            if dist2 < best:
                best = dist2
                if best <= 36.0:
                    return best ** 0.5
    return best ** 0.5


def _contacting(pose, binder_indices: list[int], target_indices: list[int], cutoff: float) -> list[int]:
    cutoff2 = cutoff * cutoff
    hits = []
    for binder in binder_indices:
        rb = pose.residue(binder)
        found = False
        for target in target_indices:
            ra = pose.residue(target)
            for ia in range(1, ra.nheavyatoms() + 1):
                xyz = ra.xyz(ia)
                for ib in range(1, rb.nheavyatoms() + 1):
                    if xyz.distance_squared(rb.xyz(ib)) <= cutoff2:
                        found = True
                        break
                if found:
                    break
            if found:
                break
        if found:
            hits.append(binder)
    return hits


def _second_shell(pose, binder_indices: list[int], interface: list[int], cutoff: float) -> list[int]:
    interface_set = set(interface)
    cutoff2 = cutoff * cutoff
    shell = []
    for binder in binder_indices:
        if binder in interface_set:
            continue
        rb = pose.residue(binder)
        found = False
        for other in interface:
            ra = pose.residue(other)
            for ia in range(1, ra.nheavyatoms() + 1):
                xyz = ra.xyz(ia)
                for ib in range(1, rb.nheavyatoms() + 1):
                    if xyz.distance_squared(rb.xyz(ib)) <= cutoff2:
                        found = True
                        break
                if found:
                    break
            if found:
                break
        if found:
            shell.append(binder)
    return shell


def _approx_dg(pose) -> float:
    import pyrosetta
    from pyrosetta.rosetta.protocols.rigid import RigidBodyTransMover

    bound = float(_SFX(pose))
    separated = pose.clone()
    mover = RigidBodyTransMover(separated, 1)
    mover.step_size(500.0)
    mover.apply(separated)
    return bound - float(_SFX(separated))


def _pack_neighborhood(pose, centers: list[int]) -> None:
    from pyrosetta.rosetta.core.pack.task import TaskFactory
    from pyrosetta.rosetta.core.pack.task.operation import (
        IncludeCurrent,
        InitializeFromCommandline,
        OperateOnResidueSubset,
        PreventRepackingRLT,
        RestrictToRepacking,
    )
    from pyrosetta.rosetta.core.select.residue_selector import (
        NeighborhoodResidueSelector,
        NotResidueSelector,
        OrResidueSelector,
        ResidueIndexSelector,
    )
    from pyrosetta.rosetta.protocols.minimization_packing import PackRotamersMover

    if not centers:
        return
    focus = ResidueIndexSelector(",".join(str(i) for i in centers))
    neighborhood = NeighborhoodResidueSelector(focus, PACK_NEIGHBOR_A, True)
    # One center is enough for the selector seed; extra centers are OR-ed.
    if len(centers) > 1:
        neighborhood = OrResidueSelector()
        for center in centers:
            neighborhood.add_residue_selector(
                NeighborhoodResidueSelector(ResidueIndexSelector(str(center)), PACK_NEIGHBOR_A, True)
            )
    task = TaskFactory()
    task.push_back(InitializeFromCommandline())
    task.push_back(IncludeCurrent())
    task.push_back(RestrictToRepacking())
    task.push_back(OperateOnResidueSubset(PreventRepackingRLT(), NotResidueSelector(neighborhood)))
    packer = PackRotamersMover(_SFX)
    packer.task_factory(task)
    packer.apply(pose)


def _mutate(pose, index: int, aa: str) -> None:
    from pyrosetta.rosetta.protocols.simple_moves import MutateResidue

    if aa == "C":
        raise ValueError("禁止突变为 CYS")
    MutateResidue(index, AA3[aa]).apply(pose)


def _binder_local_index(binder_indices: list[int], pose_index: int) -> int:
    return binder_indices.index(pose_index) + 1


def _pose_index(binder_indices: list[int], local: int) -> int:
    return binder_indices[local - 1]


def _scan_parent(pose, binder_indices: list[int], interface: list[int], seed: int) -> list[dict]:
    parent_seq = _sequence(pose, binder_indices)
    parent_ref = pose.clone()
    _set_seed(seed)
    _pack_neighborhood(parent_ref, interface)
    parent_dg = _approx_dg(parent_ref)
    rows = []
    n_try = 0
    for pose_index in interface:
        local = _binder_local_index(binder_indices, pose_index)
        wt = parent_seq[local - 1]
        for aa in DESIGN_AAS:
            if aa == wt:
                continue
            n_try += 1
            trial = pose.clone()
            _set_seed(seed + pose_index * 100 + ord(aa))
            _mutate(trial, pose_index, aa)
            _pack_neighborhood(trial, [pose_index])
            seq = _sequence(trial, binder_indices)
            if not chemistry_clean(seq):
                continue
            delta = _approx_dg(trial) - parent_dg
            rows.append(
                {
                    "sequence": seq,
                    "mutations": mutation_list(parent_seq, seq),
                    "scan_delta_approx_dG": round(delta, 4),
                    "engine": "pyrosetta_ssm",
                }
            )
    rows.sort(key=lambda row: (row["scan_delta_approx_dG"], row["mutations"][0]))
    print(
        f"  SSM tried={n_try} clean={len(rows)} best={rows[0]['scan_delta_approx_dG'] if rows else 'NA'} "
        f"parent_approx_dG={parent_dg:.2f}",
        flush=True,
    )
    return rows


def _pick_ssm_and_combos(pose, binder_indices: list[int], scanned: list[dict], parent_seq: str, seed: int) -> list[dict]:
    singles = []
    used_sites = set()
    for row in scanned:
        site = row["mutations"][0][1:-1]
        if site in used_sites:
            continue
        used_sites.add(site)
        singles.append(row)
        if len(singles) >= N_SINGLES:
            break
    # If the best chemistry-clean singles are fewer than five, keep what we have.
    combos = []
    # Build combos from the best distinct sites, preferring those that improve approx dG.
    donors = []
    seen = set()
    for row in scanned:
        site = int(row["mutations"][0][1:-1])
        if site in seen:
            continue
        seen.add(site)
        donors.append((site, row["mutations"][0][-1], row["scan_delta_approx_dG"]))
        if len(donors) >= 6:
            break
    patterns = [(0, 1), (0, 2), (1, 2), (0, 1, 2), (0, 1, 3), (0, 2, 3)]
    parent_ref = pose.clone()
    _set_seed(seed)
    interface_positions = [_pose_index(binder_indices, int(row["mutations"][0][1:-1])) for row in singles]
    if interface_positions:
        _pack_neighborhood(parent_ref, interface_positions)
    parent_dg = _approx_dg(parent_ref)
    for pattern in patterns:
        if len(combos) >= N_COMBOS:
            break
        if any(i >= len(donors) for i in pattern):
            continue
        chosen = [donors[i] for i in pattern]
        if len({site for site, _, _ in chosen}) < len(chosen):
            continue
        mutations = [(site - 1, aa) for site, aa, _ in chosen]
        try:
            seq = apply_mutations(parent_seq, mutations)
        except ValueError:
            continue
        if not chemistry_clean(seq) or seq == parent_seq:
            continue
        trial = pose.clone()
        for site, aa, _ in chosen:
            _mutate(trial, _pose_index(binder_indices, site), aa)
        _set_seed(seed + 17 * sum(site for site, _, _ in chosen))
        _pack_neighborhood(trial, [_pose_index(binder_indices, site) for site, _, _ in chosen])
        if _sequence(trial, binder_indices) != seq:
            seq = _sequence(trial, binder_indices)
            if not chemistry_clean(seq):
                continue
        delta = _approx_dg(trial) - parent_dg
        combos.append(
            {
                "sequence": seq,
                "mutations": mutation_list(parent_seq, seq),
                "scan_delta_approx_dG": round(delta, 4),
                "engine": "pyrosetta_combo",
            }
        )
    # Fill up to 8 with extra singles if combos came up short.
    picked_seq = {row["sequence"] for row in singles + combos}
    if len(singles) + len(combos) < N_SINGLES + N_COMBOS:
        for row in scanned:
            if row["sequence"] in picked_seq:
                continue
            singles.append(row)
            picked_seq.add(row["sequence"])
            if len(singles) + len(combos) >= N_SINGLES + N_COMBOS:
                break
    return singles + combos


def _design_task(pose, design: list[int], repack: list[int], binder_indices: list[int]):
    from pyrosetta.rosetta.core.pack.task import TaskFactory
    from pyrosetta.rosetta.core.pack.task.operation import (
        IncludeCurrent,
        InitializeFromCommandline,
        OperateOnResidueSubset,
        PreventRepackingRLT,
        ProhibitSpecifiedBaseResidueTypes,
        RestrictAbsentCanonicalAASRLT,
        RestrictToRepackingRLT,
    )
    from pyrosetta.rosetta.core.select.residue_selector import ResidueIndexSelector
    from pyrosetta.rosetta.utility import vector1_std_string

    design_set = set(design)
    repack = [i for i in repack if i not in design_set]
    frozen = [
        i
        for i in range(1, pose.total_residue() + 1)
        if pose.residue(i).is_protein() and i not in design_set and i not in set(repack)
    ]
    keep = RestrictAbsentCanonicalAASRLT()
    keep.aas_to_keep(DESIGN_AAS)
    # Ban cysteine on the binder only. Target cysteines stay native.
    ban = ProhibitSpecifiedBaseResidueTypes()
    banned = vector1_std_string()
    banned.append("CYS")
    ban.set_base_types(banned)
    ban.set_selector(ResidueIndexSelector(",".join(str(i) for i in binder_indices)))
    task = TaskFactory()
    task.push_back(InitializeFromCommandline())
    task.push_back(IncludeCurrent())
    task.push_back(ban)
    if frozen:
        task.push_back(OperateOnResidueSubset(PreventRepackingRLT(), ResidueIndexSelector(",".join(map(str, frozen)))))
    if repack:
        task.push_back(
            OperateOnResidueSubset(RestrictToRepackingRLT(), ResidueIndexSelector(",".join(map(str, repack))))
        )
    if design:
        task.push_back(OperateOnResidueSubset(keep, ResidueIndexSelector(",".join(map(str, design)))))
    return task


def _movemap(pose, binder_indices: list[int], target_indices: list[int], mobile_target: list[int]):
    from pyrosetta.rosetta.core.kinematics import MoveMap

    mobile = set(mobile_target)
    movemap = MoveMap()
    movemap.set_bb(False)
    movemap.set_chi(False)
    movemap.set_jump(False)
    for index in binder_indices:
        movemap.set_bb(index, True)
        movemap.set_chi(index, True)
    for index in target_indices:
        if index in mobile:
            movemap.set_chi(index, True)
    return movemap


def _target_neighbors(pose, target_indices: list[int], binder_focus: list[int], cutoff: float) -> list[int]:
    cutoff2 = cutoff * cutoff
    hits = []
    for target in target_indices:
        ra = pose.residue(target)
        found = False
        for binder in binder_focus:
            rb = pose.residue(binder)
            for ib in range(1, rb.nheavyatoms() + 1):
                xyz = rb.xyz(ib)
                for ia in range(1, ra.nheavyatoms() + 1):
                    if xyz.distance_squared(ra.xyz(ia)) <= cutoff2:
                        found = True
                        break
                if found:
                    break
            if found:
                break
        if found:
            hits.append(target)
    return hits


def _run_fastdesign(pose, design: list[int], repack: list[int], binder_indices: list[int], target_indices: list[int], seed: int) -> str:
    from pyrosetta.rosetta.protocols.denovo_design.movers import FastDesign

    _set_seed(seed)
    work = pose.clone()
    mobile_target = _target_neighbors(pose, target_indices, design, PACK_NEIGHBOR_A)
    designer = FastDesign(_SFX, 1)
    designer.set_task_factory(_design_task(work, design, repack + mobile_target, binder_indices))
    designer.set_movemap(_movemap(work, binder_indices, target_indices, mobile_target))
    designer.constrain_relax_to_start_coords(True)
    designer.apply(work)
    work.remove_constraints()
    if _sequence(work, target_indices) != _sequence(pose, target_indices):
        raise RuntimeError("FastDesign 改写了靶点序列")
    return _sequence(work, binder_indices)


def _exposed_binder(pose, binder_indices: list[int], blocked: set[int]) -> list[int]:
    from pyrosetta.rosetta.core.scoring.sasa import SasaCalc

    calc = SasaCalc()
    calc.calculate(pose)
    sasa = calc.get_residue_sasa()
    exposed = []
    for index in binder_indices:
        if index in blocked:
            continue
        try:
            value = float(sasa[index])
        except Exception:
            value = float(list(sasa)[index - 1])
        if value >= EXPOSED_SASA:
            exposed.append(index)
    return exposed


def _pdb_token(pose, index: int) -> str:
    info = pose.pdb_info()
    chain = str(info.chain(index)).strip()
    number = int(info.number(index))
    icode = str(info.icode(index)).strip()
    return f"{chain}{number}{icode}"


def nominate_parent(task: dict) -> dict:
    started = time.perf_counter()
    out_path = Path(task["out_json"])
    cached = _load_json(out_path)
    if cached is not None:
        print(f"NOMINATE cache {task['novelty_safe_id']}", flush=True)
        return cached
    record = {
        "schema": SCHEMA,
        "status": "error",
        "novelty_safe_id": task["novelty_safe_id"],
        "design_id": task["design_id"],
        "error": None,
    }
    try:
        import pyrosetta

        print(f"NOMINATE start {task['novelty_safe_id']}", flush=True)
        pose = pyrosetta.pose_from_file(task["struct"])
        target_idx, binder_idx, target_chain, binder_chain = _chain_indices(pose)
        if len(target_idx) != 219:
            raise RuntimeError(f"靶点长度 {len(target_idx)} != 219")
        if not (40 <= len(binder_idx) <= 100):
            raise RuntimeError(f"binder 长度 {len(binder_idx)} 不在 40–100")
        parent_seq = _sequence(pose, binder_idx)
        if not chemistry_clean(parent_seq):
            raise RuntimeError("母株本身不是 0-Cys / 0 化学热点，拒绝作为进化起点")
        interface = _contacting(pose, binder_idx, target_idx, CONTACT_A)
        if len(interface) < 5:
            raise RuntimeError(f"界面接触残基只有 {len(interface)} 个")
        shell = _second_shell(pose, binder_idx, interface, SECOND_SHELL_A)
        scanned = _scan_parent(pose, binder_idx, interface, task["seed"])
        picked = _pick_ssm_and_combos(pose, binder_idx, scanned, parent_seq, task["seed"] + 97)
        design_positions = interface + [i for i in shell if i not in set(interface)]
        repack_binder = [i for i in binder_idx if i not in set(design_positions)]
        designs = []
        seen = {parent_seq} | {row["sequence"] for row in picked}
        attempt = 0
        while len(designs) < N_FASTDESIGN and attempt < 14:
            attempt += 1
            seq = _run_fastdesign(
                pose,
                design_positions,
                repack_binder,
                binder_idx,
                target_idx,
                task["seed"] + 1009 * attempt,
            )
            if seq in seen or not chemistry_clean(seq):
                continue
            seen.add(seq)
            designs.append(
                {
                    "sequence": seq,
                    "mutations": mutation_list(parent_seq, seq),
                    "scan_delta_approx_dG": None,
                    "engine": "pyrosetta_fastdesign",
                    "seed": task["seed"] + 1009 * attempt,
                }
            )
            print(
                f"  FastDesign {task['novelty_safe_id']} #{len(designs)} nmut={len(designs[-1]['mutations'])}",
                flush=True,
            )
        exposed = _exposed_binder(pose, binder_idx, set(interface))
        pdb_dir = Path(task["pdb_dir"])
        pdb_dir.mkdir(parents=True, exist_ok=True)
        pdb_path = pdb_dir / f"{task['novelty_safe_id']}.pdb"
        pose.dump_pdb(str(pdb_path))
        record.update(
            {
                "status": "ok",
                "error": None,
                "target_chain": target_chain,
                "binder_chain": binder_chain,
                "parent_sequence": parent_seq,
                "target_sequence": _sequence(pose, target_idx),
                "n_interface": len(interface),
                "n_second_shell": len(shell),
                "interface_pdb": [_pdb_token(pose, i) for i in interface],
                "exposed_noncontact_pdb": [_pdb_token(pose, i) for i in exposed],
                "pdb_path": str(pdb_path),
                "candidates": picked + designs,
                "n_fastdesign": len(designs),
                "elapsed_sec": round(time.perf_counter() - started, 1),
            }
        )
        print(
            f"NOMINATE done {task['novelty_safe_id']} iface={len(interface)} shell={len(shell)} "
            f"picked={len(picked)} fd={len(designs)} exposed={len(exposed)} "
            f"{record['elapsed_sec']}s",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
        print(f"NOMINATE FAIL {task['novelty_safe_id']}: {record['error']}", flush=True)
    _atomic_write_json(out_path, record)
    return record


def _thread_sequence(pose, binder_indices: list[int], sequence: str) -> None:
    current = _sequence(pose, binder_indices)
    if len(current) != len(sequence):
        raise RuntimeError(f"threading 长度 {len(current)} != {len(sequence)}")
    for index, (old, new) in zip(binder_indices, zip(current, sequence)):
        if old != new:
            _mutate(pose, index, new)


def _relax_and_score(pose, binder_indices: list[int], target_indices: list[int]) -> dict:
    from pyrosetta.rosetta.core.pose import DockingPartners
    from pyrosetta.rosetta.core.scoring.sasa import SasaCalc
    from pyrosetta.rosetta.core.select.residue_selector import ChainSelector
    from pyrosetta.rosetta.core.pack.guidance_scoreterms.sap import SapScoreMetric
    from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
    from pyrosetta.rosetta.protocols.relax import FastRelax
    import pyrosetta

    start = pose.clone()
    mobile_target = _target_neighbors(pose, target_indices, binder_indices, PACK_NEIGHBOR_A)
    relax = FastRelax(_SFX, 1)
    relax.set_movemap(_movemap(pose, binder_indices, target_indices, mobile_target))
    relax.max_iter(200)
    relax.min_type("lbfgs_armijo_nonmonotone")
    relax.constrain_relax_to_start_coords(True)
    relax.apply(pose)
    pose.remove_constraints()
    ca_rms = float(pyrosetta.rosetta.core.scoring.CA_rmsd(start, pose))
    if _sequence(pose, target_indices) != _sequence(start, target_indices):
        raise RuntimeError("FastRelax 改写了靶点序列")
    binder_chain = str(pose.pdb_info().chain(binder_indices[0])).strip()
    target_chain = str(pose.pdb_info().chain(target_indices[0])).strip()
    analyzer = InterfaceAnalyzerMover()
    analyzer.set_interface(DockingPartners.docking_partners_from_string(f"{target_chain}_{binder_chain}"))
    analyzer.set_scorefunction(_SFX)
    analyzer.set_pack_input(False)
    analyzer.set_pack_separated(True)
    analyzer.set_pack_rounds(1)
    analyzer.set_compute_packstat(False)
    analyzer.set_compute_interface_energy(True)
    analyzer.set_calc_dSASA(True)
    analyzer.set_compute_interface_sc(True)
    analyzer.set_skip_reporting(True)
    analyzer.set_use_tracer(False)
    analyzer.apply(pose)
    interface = analyzer.get_all_data()
    unsat = float(_BUNS.report_sm(pose))
    calc = SasaCalc()
    calc.calculate(pose)
    total_sasa = calc.get_residue_sasa()
    hydro_sasa = calc.get_residue_hsasa()

    def _at(vector, index: int) -> float:
        try:
            return float(vector[index])
        except Exception:
            return float(list(vector)[index - 1])

    total = 0.0
    hydro = 0.0
    for index in binder_indices:
        total += _at(total_sasa, index)
        hydro += _at(hydro_sasa, index)
    sap = SapScoreMetric()
    sap.set_score_selector(ChainSelector(binder_chain))
    sap_value = float(sap.calculate(pose))
    return {
        "pyr_dG": round(float(analyzer.get_interface_dG()), 4),
        "pyr_sc_value": round(float(interface.sc_value), 4),
        "pyr_unsat_hbonds": round(unsat, 4),
        "pyr_dSASA": round(float(analyzer.get_interface_delta_sasa()), 2),
        "pyr_hbonds_int": int(interface.interface_hbonds),
        "sasa_hydrophobic_fraction": round(hydro / total, 4) if total > 1e-6 else None,
        "sap_score": round(sap_value, 4),
        "relax_ca_rms": round(ca_rms, 4),
        "sequence_after": _sequence(pose, binder_indices),
    }


def relax_candidate(task: dict) -> dict:
    out_path = Path(task["out_json"])
    cached = _load_json(out_path)
    if cached is not None and cached.get("pyr_dG") is not None:
        return cached
    started = time.perf_counter()
    record = {
        "schema": SCHEMA,
        "status": "error",
        "design_id": task["design_id"],
        "parent_id": task["parent_id"],
        "novelty_safe_id": task["novelty_safe_id"],
        "leaderboard_rank": task["leaderboard_rank"],
        "engine": task["engine"],
        "mutations": task["mutations"],
        "n_mutations": len(task["mutations"]),
        "sequence": task["sequence"],
        "scan_delta_approx_dG": task.get("scan_delta_approx_dG"),
        "n_interface": task.get("n_interface"),
        "n_second_shell": task.get("n_second_shell"),
        "error": None,
    }
    try:
        import pyrosetta

        _set_seed(task["seed"])
        pose = pyrosetta.pose_from_file(task["struct"])
        target_idx, binder_idx, _, _ = _chain_indices(pose)
        if task["engine"] != "parent":
            _thread_sequence(pose, binder_idx, task["sequence"])
        threaded = _sequence(pose, binder_idx)
        if threaded != task["sequence"]:
            raise RuntimeError("threading 后序列与候选不一致")
        metrics = _relax_and_score(pose, binder_idx, target_idx)
        if metrics["sequence_after"] != task["sequence"]:
            raise RuntimeError("FastRelax 改写了 binder 序列")
        record.update(metrics)
        record["status"] = "ok"
        record["elapsed_sec"] = round(time.perf_counter() - started, 1)
        print(
            f"RELAX {task['design_id']} dG={record['pyr_dG']:.2f} "
            f"sc={record['pyr_sc_value']:.3f} unsat={record['pyr_unsat_hbonds']:.1f} "
            f"{record['elapsed_sec']}s",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
        print(f"RELAX FAIL {task['design_id']}: {record['error']}", flush=True)
    _atomic_write_json(out_path, record)
    return record


def _fix_pos_string(exposed_pdb: list[str]) -> str:
    """Fix chain A and every binder site that is not an exposed non-contact."""
    # Exposed tokens are the ONLY binder positions allowed to change.
    # ProteinMPNN fix_pos takes the positions that stay put. We pass chain A
    # entirely, then the caller adds binder sites that must stay fixed.
    return exposed_pdb


def design_soluble_mpnn(nominations: list[dict], out_dir: Path) -> dict[str, list[dict]]:
    """Surface redesign at T=0.10 and full-binder resampling at T=0.08."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    from colabdesign.mpnn import mk_mpnn_model
    from colabdesign.af.alphafold.common import residue_constants

    devices = [str(device) for device in jax.devices()]
    if any("gpu" in device.lower() or "cuda" in device.lower() for device in devices):
        raise RuntimeError(f"SolubleMPNN 看到了 GPU: {devices}")
    print(f"MPNN devices={devices} weights=soluble_v_48_020", flush=True)
    model = mk_mpnn_model(model_name="v_48_020", backbone_noise=0.0, weights="soluble", seed=1111111)
    aa_order = residue_constants.restype_order
    designed: dict[str, list[dict]] = {}
    for nom in nominations:
        cache_path = out_dir / "cache" / "mpnn" / f"{nom['novelty_safe_id']}.json"
        cached = _load_json(cache_path)
        if cached is not None:
            designed[nom["novelty_safe_id"]] = cached["candidates"]
            print(f"MPNN cache {nom['novelty_safe_id']} n={len(cached['candidates'])}", flush=True)
            continue
        parent = nom["parent_sequence"]
        taken = {parent} | {row["sequence"] for row in nom["candidates"]}
        surface = _sample_mpnn(
            model,
            aa_order,
            nom["pdb_path"],
            exposed_pdb=nom["exposed_noncontact_pdb"],
            temperature=0.10,
            hydrophilic=True,
            parent=parent,
            taken=taken,
            n_keep=N_SURFACE,
            seed=1111111 + nom["leaderboard_rank"] * 17,
            engine="solublempnn_surface",
        )
        taken.update(row["sequence"] for row in surface)
        full = _sample_mpnn(
            model,
            aa_order,
            nom["pdb_path"],
            exposed_pdb=None,
            temperature=0.08,
            hydrophilic=False,
            parent=parent,
            taken=taken,
            n_keep=N_FULL,
            seed=2222222 + nom["leaderboard_rank"] * 17,
            engine="solublempnn_full",
        )
        rows = surface + full
        designed[nom["novelty_safe_id"]] = rows
        _atomic_write_json(
            cache_path,
            {
                "schema": SCHEMA,
                "status": "ok",
                "novelty_safe_id": nom["novelty_safe_id"],
                "candidates": rows,
                "n_surface": len(surface),
                "n_full": len(full),
            },
        )
        print(
            f"MPNN {nom['novelty_safe_id']} surface={len(surface)} full={len(full)}",
            flush=True,
        )
    return designed


def _sample_mpnn(model, aa_order, pdb_path: str, exposed_pdb: list[str] | None, temperature: float, hydrophilic: bool, parent: str, taken: set[str], n_keep: int, seed: int, engine: str) -> list[dict]:
    kept = []
    for round_index in range(6):
        if len(kept) >= n_keep:
            break
        model.set_seed(seed + round_index * 101)
        if exposed_pdb is None:
            fix_pos = "A"
        else:
            # Fix the target and every binder residue that is not surface-exposed
            # and non-contact. Exposed sites are the only ones left free.
            model.prep_inputs(pdb_filename=pdb_path, chain="A,B", rm_aa="C", verbose=False)
            binder_tokens = []
            pdb = model.pdb
            residues = pdb["idx"]["residue"]
            chains = pdb["idx"]["chain"]
            exposed = set(exposed_pdb)
            for residue, chain in zip(residues, chains):
                if chain != "B":
                    continue
                token = f"B{int(residue)}"
                if token not in exposed:
                    binder_tokens.append(token)
            fix_pos = "A," + ",".join(binder_tokens) if binder_tokens else "A"
        model.prep_inputs(pdb_filename=pdb_path, chain="A,B", fix_pos=fix_pos, rm_aa="C", verbose=False)
        if hydrophilic:
            fixed = set(int(i) for i in model._inputs.get("fix_pos", []))
            bias = model._inputs["bias"]
            for index in range(bias.shape[0]):
                if index in fixed:
                    continue
                for aa, value in HYDROPHILIC_BIAS.items():
                    bias[index, aa_order[aa]] += value
        sampled = model.sample(num=1, batch=8, temperature=temperature)
        for seq in sampled["seq"]:
            parts = str(seq).split("/")
            if len(parts) != 2:
                continue
            binder = parts[1]
            if binder in taken or binder == parent or not chemistry_clean(binder):
                continue
            if len(binder) != len(parent):
                continue
            taken.add(binder)
            kept.append(
                {
                    "sequence": binder,
                    "mutations": mutation_list(parent, binder),
                    "scan_delta_approx_dG": None,
                    "engine": engine,
                    "temperature": temperature,
                }
            )
            if len(kept) >= n_keep:
                break
    return kept


def _load_known() -> list[tuple[str, str]]:
    from check_novelty import read_fasta

    known = []
    for path in sorted(NOVELTY_DIR.glob("*.fasta")):
        known.extend(read_fasta(path))
    if len(known) != 122:
        raise SystemExit(f"原创度库应为 122 条，实际 {len(known)}")
    return known


def _novelty(seq: str, known: list[tuple[str, str]]) -> dict:
    from check_novelty import global_alignment_stats

    safety_id, safety_cov, safety_ref = 0.0, 0.0, ""
    for ref_id, ref_seq in known:
        ident, cov = global_alignment_stats(seq, ref_seq)
        if cov >= 0.80 and ident > safety_id:
            safety_id, safety_cov, safety_ref = ident, cov, ref_id
    return {
        "max_known_identity_cov80": round(safety_id, 4),
        "matched_coverage": round(safety_cov, 4),
        "closest_known": safety_ref,
        "safety_pass": safety_id <= 0.60,
    }


def _fmt(value, digits: int | None = None):
    if value is None or value == "":
        return ""
    if digits is None:
        return value
    return f"{float(value):.{digits}f}"


def iter_variant_specs(parent: dict, nom: dict, mpnn_rows: list[dict]) -> list[dict]:
    """Stable ids shared by the relax stage and the final table."""
    specs = [
        {
            "design_id": f"{parent['novelty_safe_id']}__parent",
            "engine": "parent",
            "sequence": nom["parent_sequence"],
            "mutations": [],
            "scan_delta_approx_dG": 0.0,
            "seed": 1111111,
        }
    ]
    counters = {"pyrosetta_ssm": 0, "pyrosetta_combo": 0, "pyrosetta_fastdesign": 0}
    for cand in nom["candidates"]:
        counters[cand["engine"]] = counters.get(cand["engine"], 0) + 1
        tag = {"pyrosetta_ssm": "ssm", "pyrosetta_combo": "combo", "pyrosetta_fastdesign": "fd"}[cand["engine"]]
        specs.append(
            {
                "design_id": f"{parent['novelty_safe_id']}__{tag}_{counters[cand['engine']]}",
                "engine": cand["engine"],
                "sequence": cand["sequence"],
                "mutations": list(cand["mutations"]),
                "scan_delta_approx_dG": cand.get("scan_delta_approx_dG"),
                "seed": 3000000 + len(specs) * 13 + parent["leaderboard_rank"],
            }
        )
    surf = 0
    full = 0
    for cand in mpnn_rows:
        if cand["engine"] == "solublempnn_surface":
            surf += 1
            tag = f"surf_{surf}"
        else:
            full += 1
            tag = f"full_{full}"
        specs.append(
            {
                "design_id": f"{parent['novelty_safe_id']}__mpnn_{tag}",
                "engine": cand["engine"],
                "sequence": cand["sequence"],
                "mutations": list(cand["mutations"]),
                "scan_delta_approx_dG": None,
                "seed": 4000000 + len(specs) * 13 + parent["leaderboard_rank"],
            }
        )
    return specs


def assemble(parents: list[dict], nominations: dict[str, dict], mpnn: dict[str, list[dict]], relax_dir: Path) -> list[dict]:
    from ipsae_utils import compute_sequence_developability

    known = _load_known()
    by_parent = {}
    records = []
    for parent in parents:
        nom = nominations[parent["novelty_safe_id"]]
        rows = iter_variant_specs(parent, nom, mpnn.get(parent["novelty_safe_id"], []))
        relaxed_rows = []
        for row in rows:
            path = relax_dir / f"{row['design_id']}.json"
            payload = _load_json(path)
            if payload is None:
                payload = {
                    "status": "error",
                    "error": "missing relax json",
                    "design_id": row["design_id"],
                    "engine": row["engine"],
                    "sequence": row["sequence"],
                    "mutations": row["mutations"],
                }
            payload["scan_delta_approx_dG"] = row.get("scan_delta_approx_dG")
            payload["n_interface"] = nom.get("n_interface")
            payload["n_second_shell"] = nom.get("n_second_shell")
            payload["leaderboard_rank"] = parent["leaderboard_rank"]
            payload["novelty_safe_id"] = parent["novelty_safe_id"]
            payload["parent_id"] = parent["novelty_safe_id"]
            relaxed_rows.append(payload)
        parent_metrics = next(row for row in relaxed_rows if row.get("engine") == "parent")
        for row in relaxed_rows:
            seq = row.get("sequence") or ""
            dev = compute_sequence_developability(seq) if seq else {}
            hot = chem_hotspots(seq) if seq else {}
            nov = _novelty(seq, known) if seq else {}
            row.update(hot)
            row.update(nov)
            row["length"] = len(seq)
            row["net_charge"] = dev.get("net_charge_pH74", "")
            row["pI"] = round(isoelectric_point(seq), 3) if seq else ""
            row["gravy"] = dev.get("gravy", "")
            row["max_hydro_run"] = dev.get("max_hydro_run", "")
            muts = list(row.get("mutations") or [])
            row["n_mutations"] = 0 if row.get("engine") == "parent" else len(muts)
            row["mutations"] = ",".join(muts)
            if row.get("engine") != "parent" and parent_metrics.get("status") == "ok" and row.get("status") == "ok":
                row["parent_pyr_dG"] = parent_metrics["pyr_dG"]
                row["parent_pyr_sc_value"] = parent_metrics["pyr_sc_value"]
                row["parent_pyr_unsat_hbonds"] = parent_metrics["pyr_unsat_hbonds"]
                row["delta_pyr_dG"] = round(row["pyr_dG"] - parent_metrics["pyr_dG"], 4)
                row["delta_pyr_sc_value"] = round(row["pyr_sc_value"] - parent_metrics["pyr_sc_value"], 4)
                row["delta_unsat_hbonds"] = round(row["pyr_unsat_hbonds"] - parent_metrics["pyr_unsat_hbonds"], 4)
                beats = (
                    row["delta_pyr_dG"] <= 0.01
                    and row["delta_pyr_sc_value"] >= -0.001
                    and row["delta_unsat_hbonds"] <= 0.01
                )
                row["beats_parent"] = bool(beats)
                row["elite"] = bool(
                    beats
                    and row["cys_count"] == 0
                    and row["chem_hotspot_count"] == 0
                    and row["safety_pass"]
                )
            else:
                row["parent_pyr_dG"] = parent_metrics.get("pyr_dG", "")
                row["parent_pyr_sc_value"] = parent_metrics.get("pyr_sc_value", "")
                row["parent_pyr_unsat_hbonds"] = parent_metrics.get("pyr_unsat_hbonds", "")
                row["delta_pyr_dG"] = 0.0 if row.get("engine") == "parent" else ""
                row["delta_pyr_sc_value"] = 0.0 if row.get("engine") == "parent" else ""
                row["delta_unsat_hbonds"] = 0.0 if row.get("engine") == "parent" else ""
                row["beats_parent"] = False
                row["elite"] = False
            records.append(row)
        by_parent[parent["novelty_safe_id"]] = parent
    # Family-wise rank, then a global rank that puts elites first.
    ordered = sorted(
        records,
        key=lambda row: (
            row.get("leaderboard_rank") or 999,
            0 if row.get("elite") else 1,
            row.get("delta_pyr_dG") if isinstance(row.get("delta_pyr_dG"), float) else 999,
            -(row.get("delta_pyr_sc_value") if isinstance(row.get("delta_pyr_sc_value"), float) else -999),
            row.get("design_id") or "",
        ),
    )
    family_counts: dict[str, int] = {}
    for row in ordered:
        key = row.get("novelty_safe_id") or ""
        family_counts[key] = family_counts.get(key, 0) + 1
        row["family_rank"] = family_counts[key]
    global_order = sorted(
        records,
        key=lambda row: (
            0 if row.get("elite") else 1,
            0 if row.get("status") == "ok" else 1,
            row.get("delta_pyr_dG") if isinstance(row.get("delta_pyr_dG"), float) else 999,
            -(row.get("delta_pyr_sc_value") if isinstance(row.get("delta_pyr_sc_value"), float) else -999),
            row.get("n_mutations") if isinstance(row.get("n_mutations"), int) else 999,
        ),
    )
    for rank, row in enumerate(global_order, start=1):
        row["global_rank"] = rank
    return ordered


def write_outputs(records: list[dict], csv_path: Path, fasta_path: Path) -> list[dict]:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in records:
            writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})
    temporary.replace(csv_path)
    elites = [
        row for row in records
        if row.get("elite") and row.get("engine") != "parent" and row.get("sequence")
    ]
    elites.sort(key=lambda row: (row.get("delta_pyr_dG", 0.0), -row.get("delta_pyr_sc_value", 0.0)))
    fasta_tmp = fasta_path.with_suffix(".fasta.tmp")
    with fasta_tmp.open("w", encoding="utf-8") as handle:
        for row in elites:
            handle.write(
                f">{row['design_id']} parent={row['novelty_safe_id']} engine={row['engine']} "
                f"n_mut={row['n_mutations']} delta_dG={row['delta_pyr_dG']} "
                f"delta_sc={row['delta_pyr_sc_value']} delta_unsat={row['delta_unsat_hbonds']} "
                f"identity={row['max_known_identity_cov80']}\n"
            )
            handle.write(row["sequence"] + "\n")
    fasta_tmp.replace(fasta_path)
    return elites


def _pool_map(workers: int, fn, tasks: list[dict]):
    import multiprocessing as mp

    context = mp.get_context("spawn")
    with context.Pool(processes=workers, initializer=_worker_init, initargs=(str(DALPHABALL),)) as pool:
        return pool.map(fn, tasks, chunksize=1)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="本地 CPU 定向进化试跑（PyRosetta + SolubleMPNN）")
    parser.add_argument("--workers", type=int, default=0, help="CPU 进程数，0=自动，硬上限 24")
    parser.add_argument("--n-parents", type=int, default=5, help="化学热点为 0 的冠军株数")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
        raise SystemExit("CUDA_VISIBLE_DEVICES 非空，拒绝启动")
    if not DALPHABALL.is_file():
        raise SystemExit(f"缺少 DAlphaBall: {DALPHABALL}")
    if not SOLUBLE_PT.is_file():
        raise SystemExit(f"缺少 SolubleMPNN 权重: {SOLUBLE_PT}")
    workers = resolve_workers(args.workers)
    _nice()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    parents = select_parents(RANKED_CSV, args.n_parents)
    (out_dir / "parents.json").write_text(
        json.dumps({"workers": workers, "nproc": os.cpu_count(), "parents": parents}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"PARENTS n={len(parents)} workers={workers} nproc={os.cpu_count()} "
        f"cuda='' jax=cpu nice=10",
        flush=True,
    )
    for parent in parents:
        print(
            f"  L{parent['leaderboard_rank']} {parent['novelty_safe_id']} "
            f"board_dG={parent['leaderboard_dG']} board_sc={parent['leaderboard_sc']}",
            flush=True,
        )
    nom_dir = out_dir / "cache" / "nominate"
    pdb_dir = out_dir / "parent_pdb"
    nom_tasks = []
    for index, parent in enumerate(parents):
        nom_tasks.append(
            {
                **parent,
                "seed": 1111111 + index * 10007,
                "out_json": str(nom_dir / f"{parent['novelty_safe_id']}.json"),
                "pdb_dir": str(pdb_dir),
            }
        )
    print(f"STAGE nominate workers={min(workers, len(nom_tasks))}", flush=True)
    nominated = _pool_map(min(workers, len(nom_tasks)), nominate_parent, nom_tasks)
    failed = [row for row in nominated if row.get("status") != "ok"]
    if failed:
        for row in failed:
            print(f"NOMINATE_ERROR {row.get('novelty_safe_id')}: {row.get('error')}", flush=True)
            trace = row.get("traceback")
            if trace:
                print(trace, flush=True)
        raise SystemExit("提名阶段失败，停止在 FastRelax 之前")
    nominations = {row["novelty_safe_id"]: row for row in nominated}
    for row in nominated:
        row["leaderboard_rank"] = next(
            parent["leaderboard_rank"] for parent in parents if parent["novelty_safe_id"] == row["novelty_safe_id"]
        )
    print("STAGE solublempnn", flush=True)
    mpnn = design_soluble_mpnn(nominated, out_dir)
    relax_dir = out_dir / "cache" / "relax"
    relax_tasks = []
    for parent in parents:
        nom = nominations[parent["novelty_safe_id"]]
        pieces = iter_variant_specs(parent, nom, mpnn.get(parent["novelty_safe_id"], []))
        for piece in pieces:
            relax_tasks.append(
                {
                    **piece,
                    "parent_id": parent["novelty_safe_id"],
                    "novelty_safe_id": parent["novelty_safe_id"],
                    "leaderboard_rank": parent["leaderboard_rank"],
                    "struct": parent["struct"],
                    "n_interface": nom["n_interface"],
                    "n_second_shell": nom["n_second_shell"],
                    "out_json": str(relax_dir / f"{piece['design_id']}.json"),
                }
            )
    print(f"STAGE relax n={len(relax_tasks)} workers={workers}", flush=True)
    _pool_map(workers, relax_candidate, relax_tasks)
    records = assemble(parents, nominations, mpnn, relax_dir)
    csv_path = out_dir / "evo_pilot_ranked.csv"
    fasta_path = out_dir / "evo_pilot_top_for_esmfold2.fasta"
    elites = write_outputs(records, csv_path, fasta_path)
    ok = [row for row in records if row.get("status") == "ok"]
    print(
        f"PILOT_DONE records={len(records)} ok={len(ok)} elites={len(elites)} "
        f"csv={csv_path} fasta={fasta_path}",
        flush=True,
    )
    for parent in parents:
        family = [row for row in records if row.get("novelty_safe_id") == parent["novelty_safe_id"]]
        base = next(row for row in family if row.get("engine") == "parent")
        variants = [row for row in family if row.get("engine") != "parent" and row.get("status") == "ok"]
        elites_f = [row for row in variants if row.get("elite")]
        pool = elites_f or variants
        if not pool or base.get("status") != "ok":
            print(f"REPORT {parent['novelty_safe_id']} parent_status={base.get('status')} variants={len(variants)}", flush=True)
            continue
        best = min(pool, key=lambda row: (row["delta_pyr_dG"], -row["delta_pyr_sc_value"], row["n_mutations"]))
        print(
            f"REPORT {parent['novelty_safe_id']} "
            f"parent_dG={base['pyr_dG']} parent_sc={base['pyr_sc_value']} parent_unsat={base['pyr_unsat_hbonds']} "
            f"best={best['design_id']} engine={best['engine']} elite={best['elite']} "
            f"dG={best['pyr_dG']} sc={best['pyr_sc_value']} unsat={best['pyr_unsat_hbonds']} "
            f"ddG={best['delta_pyr_dG']} dSC={best['delta_pyr_sc_value']} dUnsat={best['delta_unsat_hbonds']} "
            f"nmut={best['n_mutations']} ident={best['max_known_identity_cov80']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
