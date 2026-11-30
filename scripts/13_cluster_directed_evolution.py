#!/root/autodl-tmp/changjiang/envs/bindcraft/bin/python
"""CPU-only directed evolution of four independent master-leaderboard clusters.

Hard rules for this host:
  * CUDA_VISIBLE_DEVICES is forced empty before any scientific import.
  * Worker count is hard-capped at 12 (this box has 16 cores and a live GPU
    design job). Workers are niced so that job keeps the CPU.
  * One paired ref2015 FastRelax, 122-strain safety line (<=60%), 0 Cys,
    0 chemical hotspots (NG/NS/DG/NXS/NXT).

Parents
  1. cluster 2  BindCraft   il7ra_core_l79_s398192_mpnn1   board #2, Unsat 5
  2. cluster 3  PXDesign B2 il7ra_core_L68_rank_99         board #5
  3. cluster 4  PXDesign B2 il7ra_core_L68_rank_35         board #9, NXS
  4. cluster 7  BindCraft   il7ra_core_l87_s814648_mpnn4   board #13, DG
Cluster 6 is skipped: its representative shares a cluster with an already
evolved PXDesign B1 parent (il7ra_core_L62).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

ROOT = Path("/root/autodl-tmp/changjiang")
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs/directed_evo_topclusters"
SCAN_AAS = "ADEFGHIKLMNPQRSTVWY"
HYDROPHOBIC = set("AVLIFMW")
POLAR = set("DENQSTKRHYW")
MAX_WORKERS = 12
N_HOT_SINGLE = 6
N_HOT_DOUBLE = 3


def _load_evo():
    path = SCRIPT_DIR / "11_local_directed_evolution.py"
    spec = importlib.util.spec_from_file_location("evo11_clusters", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["evo11_clusters"] = module
    spec.loader.exec_module(module)
    extra = ["cluster_id", "route", "board_physics_score", "board_ipsae", "qualified_clean"]
    for name in extra:
        if name not in module.CSV_FIELDS:
            module.CSV_FIELDS.append(name)
    return module


EVO = _load_evo()

PARENTS = [
    {
        "leaderboard_rank": 2,
        "cluster_id": 2,
        "route": "BindCraft Core",
        "design_id": "il7ra_core_l79_s398192_mpnn1",
        "novelty_safe_id": "il7ra_core_l79_s398192_mpnn1",
        "struct": str(ROOT / "runs/esmfold2_bindcraft_core/esmfold2/structures/il7ra_core_l79_s398192_mpnn1.cif"),
        "board_physics_score": 1.2602,
        "board_ipsae": 0.8789,
        "leaderboard_dG": -75.6766,
        "leaderboard_sc": 0.6837,
        "leaderboard_unsat": 5.0,
        "leaderboard_identity": 0.4643,
        "n_singles": 12,
        "n_combos": 8,
        "n_fastdesign": 6,
        "n_surface": 4,
        "n_full": 6,
        "why": "总榜#2，簇2代表；Unsat=5，本轮优先压未饱和氢键",
    },
    {
        "leaderboard_rank": 5,
        "cluster_id": 3,
        "route": "PXDesign B2",
        "design_id": "il7ra_core_L68_rank_99",
        "novelty_safe_id": "il7ra_core_L68_rank_99",
        "struct": str(ROOT / "runs/esmfold2_pxdesign_b2/esmfold2/structures/il7ra_core_L68_rank_99.cif"),
        "board_physics_score": 1.2392,
        "board_ipsae": 0.8401,
        "leaderboard_dG": -75.4568,
        "leaderboard_sc": 0.7294,
        "leaderboard_unsat": 3.0,
        "leaderboard_identity": 0.5645,
        "n_singles": 12,
        "n_combos": 8,
        "n_fastdesign": 6,
        "n_surface": 4,
        "n_full": 6,
        "why": "总榜#5，簇3代表；洁净 PXDesign B2",
    },
    {
        "leaderboard_rank": 9,
        "cluster_id": 4,
        "route": "PXDesign B2",
        "design_id": "il7ra_core_L68_rank_35",
        "novelty_safe_id": "il7ra_core_L68_rank_35",
        "struct": str(ROOT / "runs/esmfold2_pxdesign_b2/esmfold2/structures/il7ra_core_L68_rank_35.cif"),
        "board_physics_score": 1.2286,
        "board_ipsae": 0.8135,
        "leaderboard_dG": -82.4227,
        "leaderboard_sc": 0.6916,
        "leaderboard_unsat": 8.0,
        "leaderboard_identity": 0.5714,
        "n_singles": 8,
        "n_combos": 6,
        "n_fastdesign": 6,
        "n_surface": 4,
        "n_full": 6,
        "why": "簇4代表，已进化母株之外最靠前的 PXDesign B2；含 NXS，先做 19-AA 去除",
    },
    {
        "leaderboard_rank": 13,
        "cluster_id": 7,
        "route": "BindCraft Core",
        "design_id": "il7ra_core_l87_s814648_mpnn4",
        "novelty_safe_id": "il7ra_core_l87_s814648_mpnn4",
        "struct": str(ROOT / "runs/esmfold2_bindcraft_core/esmfold2/structures/il7ra_core_l87_s814648_mpnn4.cif"),
        "board_physics_score": 1.2107,
        "board_ipsae": 0.8318,
        "leaderboard_dG": -77.7144,
        "leaderboard_sc": 0.6911,
        "leaderboard_unsat": 3.0,
        "leaderboard_identity": 0.4898,
        "n_singles": 8,
        "n_combos": 6,
        "n_fastdesign": 6,
        "n_surface": 4,
        "n_full": 6,
        "why": "簇7代表。簇6与已进化 PXDesign B1 L62 同簇，故顺延到这一株 BindCraft；含 DG，先做 19-AA 去除",
    },
]


def hotspot_groups(seq: str) -> list[dict]:
    groups = []
    for i in range(len(seq) - 1):
        di = seq[i : i + 2]
        if di in ("NG", "NS", "DG"):
            groups.append({"kind": di, "positions": [i, i + 1]})
    for i in range(len(seq) - 2):
        if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in "ST":
            groups.append({"kind": seq[i : i + 3], "positions": [i, i + 1, i + 2]})
    return groups


def _scan_row(pose, binder_idx, parent_seq, parent_dg, mutations, seed):
    trial = pose.clone()
    for local, aa in mutations:
        if aa == "C":
            return None
        EVO._mutate(trial, binder_idx[local], aa)
    seq = EVO._sequence(trial, binder_idx)
    if seq == parent_seq or not EVO.chemistry_clean(seq):
        return None
    centers = [binder_idx[local] for local, _ in mutations]
    EVO._set_seed(seed)
    EVO._pack_neighborhood(trial, centers)
    seq = EVO._sequence(trial, binder_idx)
    if not EVO.chemistry_clean(seq):
        return None
    delta = EVO._approx_dg(trial) - parent_dg
    return {
        "sequence": seq,
        "mutations": EVO.mutation_list(parent_seq, seq),
        "scan_delta_approx_dG": round(delta, 4),
    }


def _approx_parent(pose, binder_idx, centers, seed: int) -> float:
    parent_ref = pose.clone()
    EVO._set_seed(seed)
    EVO._pack_neighborhood(parent_ref, centers)
    return EVO._approx_dg(parent_ref)


def _hotspot_scan(pose, binder_idx, parent_seq, seed: int) -> tuple[list[dict], list[tuple[int, str]]]:
    groups = hotspot_groups(parent_seq)
    if not groups:
        return [], []
    positions = sorted({p for group in groups for p in group["positions"]})
    centers = [binder_idx[i] for i in positions]
    parent_dg = _approx_parent(pose, binder_idx, centers, seed)
    print(
        f"  HOTSPOT groups={[(g['kind'], [p + 1 for p in g['positions']]) for g in groups]} "
        f"parent_approx_dG={parent_dg:.2f}",
        flush=True,
    )
    singles = []
    by_pos: dict[int, list[dict]] = {p: [] for p in positions}
    for local in positions:
        wt = parent_seq[local]
        for aa in SCAN_AAS:
            if aa == wt:
                continue
            row = _scan_row(
                pose,
                binder_idx,
                parent_seq,
                parent_dg,
                [(local, aa)],
                seed + (local + 1) * 100 + ord(aa),
            )
            if row is None:
                continue
            row["engine"] = "hotspot_single"
            row["focus_site"] = local + 1
            singles.append(row)
            by_pos[local].append(row)
        by_pos[local].sort(key=lambda item: item["scan_delta_approx_dG"])
    singles.sort(key=lambda item: (item["scan_delta_approx_dG"], item["mutations"][0]))
    kept_singles = []
    used_seq = set()
    for local in positions:
        if not by_pos[local]:
            continue
        best = by_pos[local][0]
        kept_singles.append(best)
        used_seq.add(best["sequence"])
    for row in singles:
        if row["sequence"] in used_seq:
            continue
        kept_singles.append(row)
        used_seq.add(row["sequence"])
        if len(kept_singles) >= N_HOT_SINGLE:
            break
    kept_singles = kept_singles[:N_HOT_SINGLE]
    doubles = []
    seen = set(used_seq)
    for group in groups:
        ends = [group["positions"][0], group["positions"][-1]]
        if ends[0] == ends[1]:
            continue
        top_a = [parent_seq[ends[0]]] + [row["mutations"][0][-1] for row in by_pos[ends[0]][:3]]
        top_b = [parent_seq[ends[1]]] + [row["mutations"][0][-1] for row in by_pos[ends[1]][:3]]
        # Unique, and at least one end must change.
        for aa1 in dict.fromkeys(top_a):
            for aa2 in dict.fromkeys(top_b):
                if aa1 == parent_seq[ends[0]] and aa2 == parent_seq[ends[1]]:
                    continue
                row = _scan_row(
                    pose,
                    binder_idx,
                    parent_seq,
                    parent_dg,
                    [(ends[0], aa1), (ends[1], aa2)],
                    seed + 9000 + ord(aa1) * 40 + ord(aa2),
                )
                if row is None or row["sequence"] in seen:
                    continue
                seen.add(row["sequence"])
                row["engine"] = "hotspot_double"
                doubles.append(row)
    doubles.sort(key=lambda item: item["scan_delta_approx_dG"])
    kept_doubles = doubles[:N_HOT_DOUBLE]
    anchor: list[tuple[int, str]] = []
    pool = kept_singles + kept_doubles
    if pool:
        best = min(pool, key=lambda item: (item["scan_delta_approx_dG"], len(item["mutations"])))
        anchor = [(int(mut[1:-1]) - 1, mut[-1]) for mut in best["mutations"]]
    print(
        f"  HOTSPOT singles_clean={len(singles)} keep={len(kept_singles)} "
        f"doubles_scored={len(doubles)} keep={len(kept_doubles)} "
        f"anchor={[f'{parent_seq[i]}{i + 1}{aa}' for i, aa in anchor]}",
        flush=True,
    )
    return kept_singles + kept_doubles, anchor


def _scan_interface(pose, binder_idx, interface, parent_seq, background, seed: int) -> list[dict]:
    bg_idx = {binder_idx[local] for local, _ in background}
    centers = [binder_idx[local] for local, _ in background] or list(interface[:3])
    parent_dg = _approx_parent(pose, binder_idx, centers, seed)
    rows = []
    n_try = 0
    for pose_index in interface:
        if pose_index in bg_idx:
            continue
        local = EVO._binder_local_index(binder_idx, pose_index) - 1
        wt = parent_seq[local]
        for aa in SCAN_AAS:
            if aa == wt:
                continue
            n_try += 1
            mutations = list(background) + [(local, aa)]
            row = _scan_row(
                pose,
                binder_idx,
                parent_seq,
                parent_dg,
                mutations,
                seed + pose_index * 100 + ord(aa),
            )
            if row is None:
                continue
            row["engine"] = "pyrosetta_ssm"
            row["focus_site"] = local + 1
            row["focus_aa"] = aa
            rows.append(row)
        if n_try and n_try % 120 == 0:
            print(f"  SSM progress tried={n_try} clean={len(rows)}", flush=True)
    rows.sort(key=lambda item: (item["scan_delta_approx_dG"], item["mutations"][0]))
    print(
        f"  SSM tried={n_try} clean={len(rows)} best={rows[0]['scan_delta_approx_dG'] if rows else 'NA'} "
        f"bg={len(background)} parent_approx_dG={parent_dg:.2f}",
        flush=True,
    )
    return rows


def _residue_sasa(pose) -> dict[int, float]:
    from pyrosetta.rosetta.core.scoring.sasa import SasaCalc

    calc = SasaCalc()
    calc.calculate(pose)
    values = calc.get_residue_sasa()
    out = {}
    for index in range(1, pose.total_residue() + 1):
        try:
            out[index] = float(values[index])
        except Exception:
            out[index] = float(list(values)[index - 1])
    return out


def _unsat_polar_sites(pose, interface: list[int]) -> list[int]:
    """Side-chain polar heavy atoms with no H-bond, on residues that are not fully exposed."""
    from pyrosetta.rosetta.core.scoring.hbonds import HBondSet, fill_hbond_set

    EVO._SFX(pose)
    hbonds = HBondSet()
    fill_hbond_set(pose, False, hbonds)
    acceptors = set()
    donors = set()
    for index in range(1, hbonds.nhbonds() + 1):
        bond = hbonds.hbond(index)
        acceptors.add((int(bond.acc_res()), int(bond.acc_atm())))
        donors.add((int(bond.don_res()), int(bond.don_hatm())))
    sasa = _residue_sasa(pose)
    hits = []
    for pose_index in interface:
        residue = pose.residue(pose_index)
        if residue.name1() not in POLAR:
            continue
        if sasa.get(pose_index, 99.0) > 45.0:
            continue
        missing = 0
        start = int(residue.first_sidechain_atom())
        for atom in range(start, int(residue.nheavyatoms()) + 1):
            atom_type = residue.atom_type(atom)
            if bool(atom_type.is_acceptor()) and (pose_index, atom) not in acceptors:
                missing += 1
            if bool(atom_type.is_donor()):
                begin = int(residue.attached_H_begin(atom))
                end = int(residue.attached_H_end(atom))
                if begin > 0 and end >= begin and not any((pose_index, hatom) in donors for hatom in range(begin, end + 1)):
                    missing += 1
        if missing:
            hits.append(pose_index)
    return hits


def _rim_sites(pose, interface: list[int], target_idx: list[int]) -> list[int]:
    counts = []
    for binder in interface:
        residue = pose.residue(binder)
        origin = residue.xyz("CB") if residue.has("CB") else residue.xyz("CA")
        n_near = 0
        for target in target_idx:
            other = pose.residue(target).xyz("CA")
            if origin.distance_squared(other) <= 64.0:
                n_near += 1
        counts.append((n_near, binder))
    counts.sort()
    keep = max(4, int(round(len(counts) * 0.40)))
    return [binder for _, binder in counts[:keep]]


def _pick_singles_and_combos(pose, binder_idx, scanned, parent_seq, background, priority_locals, unsat_locals, n_singles, n_combos, seed):
    by_site: dict[int, list[dict]] = {}
    for row in scanned:
        by_site.setdefault(int(row["focus_site"]), []).append(row)
    singles = []
    used_seq = set()
    used_sites = set()

    def _take(row: dict) -> None:
        if row["sequence"] in used_seq:
            return
        singles.append(row)
        used_seq.add(row["sequence"])
        used_sites.add(int(row["focus_site"]))

    for site in unsat_locals:
        cands = by_site.get(site, [])
        if not cands:
            continue
        hydro = [row for row in cands if row.get("focus_aa") in HYDROPHOBIC and row["scan_delta_approx_dG"] <= 2.5]
        pick = hydro[0] if hydro else None
        if pick is None and cands[0]["scan_delta_approx_dG"] <= 3.5:
            pick = cands[0]
        if pick is not None:
            _take(pick)
    for site in priority_locals:
        if len(singles) >= n_singles:
            break
        cands = by_site.get(site, [])
        if not cands or cands[0]["scan_delta_approx_dG"] > 1.5:
            continue
        _take(cands[0])
    for row in scanned:
        if len(singles) >= n_singles:
            break
        if int(row["focus_site"]) in used_sites:
            continue
        if row["scan_delta_approx_dG"] > 1.0 and len(singles) >= max(4, n_singles // 2):
            continue
        _take(row)
    singles = singles[:n_singles]

    donors = []
    seen_sites = set()
    ordered_sites = list(unsat_locals) + [site for site in priority_locals if site not in set(unsat_locals)]
    for site in ordered_sites:
        if site in by_site and site not in seen_sites:
            best = by_site[site][0]
            if best["scan_delta_approx_dG"] <= 3.5:
                donors.append((site, best["focus_aa"], best["scan_delta_approx_dG"]))
                seen_sites.add(site)
    for row in scanned:
        site = int(row["focus_site"])
        if site in seen_sites:
            continue
        donors.append((site, row["focus_aa"], row["scan_delta_approx_dG"]))
        seen_sites.add(site)
        if len(donors) >= 6:
            break
    donors = donors[:6]
    patterns = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (0, 1, 2), (0, 1, 3), (0, 2, 3)]
    combos = []
    for pattern in patterns:
        if len(combos) >= n_combos:
            break
        if any(i >= len(donors) for i in pattern):
            continue
        chosen = [donors[i] for i in pattern]
        if len({site for site, _, _ in chosen}) < len(chosen):
            continue
        mutations = list(background) + [(site - 1, aa) for site, aa, _ in chosen]
        # Drop a no-op if the background already set that site.
        collapsed = {}
        for local, aa in mutations:
            collapsed[local] = aa
        mutations = [(local, aa) for local, aa in collapsed.items() if parent_seq[local] != aa]
        if len(mutations) < 2:
            continue
        row = _scan_row(
            pose,
            binder_idx,
            parent_seq,
            0.0,
            mutations,
            seed + 17 * sum(local for local, _ in mutations),
        )
        if row is None or row["sequence"] in used_seq:
            continue
        # Re-base the scan delta against the same parent reference used conceptually;
        # 0.0 above makes scan_delta == absolute approx dG. Recompute against a
        # packed parent so the column stays a delta.
        row["engine"] = "pyrosetta_combo"
        used_seq.add(row["sequence"])
        combos.append(row)
    if combos:
        centers = [binder_idx[local] for local, _ in background] or [binder_idx[0]]
        parent_dg = _approx_parent(pose, binder_idx, centers, seed + 3)
        for row in combos:
            # row["scan_delta_approx_dG"] is currently absolute because parent_dg was 0.
            row["scan_delta_approx_dG"] = round(row["scan_delta_approx_dG"] - parent_dg, 4)
    print(
        f"  PICK singles={len(singles)} combos={len(combos)} "
        f"unsat_sites={unsat_locals} priority={priority_locals}",
        flush=True,
    )
    return singles, combos


def _focused_fastdesign(pose, design, repack, binder_idx, target_idx, seed, n_keep, seen, parent_seq) -> list[dict]:
    designs = []
    attempt = 0
    while len(designs) < n_keep and attempt < n_keep + 8:
        attempt += 1
        seq = EVO._run_fastdesign(
            pose,
            design,
            repack,
            binder_idx,
            target_idx,
            seed + 1009 * attempt,
        )
        if seq in seen or not EVO.chemistry_clean(seq) or seq == parent_seq:
            continue
        seen.add(seq)
        designs.append(
            {
                "sequence": seq,
                "mutations": EVO.mutation_list(parent_seq, seq),
                "scan_delta_approx_dG": None,
                "engine": "pyrosetta_fastdesign",
                "seed": seed + 1009 * attempt,
            }
        )
        print(
            f"  FastDesign #{len(designs)} nmut={len(designs[-1]['mutations'])}",
            flush=True,
        )
    return designs


def nominate_cluster(task: dict) -> dict:
    started = time.perf_counter()
    out_path = Path(task["out_json"])
    cached = EVO._load_json(out_path)
    if cached is not None and cached.get("status") == "ok" and cached.get("schema") == 1:
        print(f"NOMINATE cache {task['novelty_safe_id']}", flush=True)
        return cached
    record = {
        "schema": 1,
        "status": "error",
        "novelty_safe_id": task["novelty_safe_id"],
        "design_id": task["design_id"],
        "error": None,
    }
    try:
        import pyrosetta

        print(f"NOMINATE start {task['novelty_safe_id']} cluster={task['cluster_id']}", flush=True)
        pose = pyrosetta.pose_from_file(task["struct"])
        target_idx, binder_idx, target_chain, binder_chain = EVO._chain_indices(pose)
        if len(target_idx) != 219:
            raise RuntimeError(f"靶点长度 {len(target_idx)} != 219")
        if not (40 <= len(binder_idx) <= 100):
            raise RuntimeError(f"binder 长度 {len(binder_idx)} 不在 40–100")
        parent_seq = EVO._sequence(pose, binder_idx)
        hot = EVO.chem_hotspots(parent_seq)
        if hot["cys_count"] != 0:
            raise RuntimeError("母株含 Cys")
        if task["expect_hotspot"] and hot["chem_hotspot_count"] < 1:
            raise RuntimeError(f"预期有化学热点，实际 {hot}")
        if not task["expect_hotspot"] and not EVO.chemistry_clean(parent_seq):
            raise RuntimeError(f"洁净母株不是 0 热点: {hot}")
        interface = EVO._contacting(pose, binder_idx, target_idx, EVO.CONTACT_A)
        if len(interface) < 5:
            raise RuntimeError(f"界面接触残基只有 {len(interface)} 个")
        shell = EVO._second_shell(pose, binder_idx, interface, EVO.SECOND_SHELL_A)
        hot_rows, anchor = _hotspot_scan(pose, binder_idx, parent_seq, task["seed"] + 17) if hot["chem_hotspot_count"] else ([], [])
        if hot["chem_hotspot_count"] and not anchor:
            raise RuntimeError("化学热点饱和没有得到任何 0 热点替换")
        try:
            unsat_idx = _unsat_polar_sites(pose, interface)
        except Exception as exc:  # noqa: BLE001
            print(f"  UNSAT detect failed ({type(exc).__name__}: {exc}); fallback to polar interface", flush=True)
            unsat_idx = [i for i in interface if pose.residue(i).name1() in POLAR]
        rim_idx = _rim_sites(pose, interface, target_idx)
        priority_idx = []
        for pose_index in unsat_idx + rim_idx:
            if pose_index not in priority_idx:
                priority_idx.append(pose_index)
        unsat_locals = [EVO._binder_local_index(binder_idx, i) for i in unsat_idx]
        priority_locals = [EVO._binder_local_index(binder_idx, i) for i in priority_idx]
        print(
            f"  FOCUS iface={len(interface)} unsat_polar={unsat_locals} rim={[EVO._binder_local_index(binder_idx, i) for i in rim_idx]}",
            flush=True,
        )
        scanned = _scan_interface(pose, binder_idx, interface, parent_seq, anchor, task["seed"])
        singles, combos = _pick_singles_and_combos(
            pose,
            binder_idx,
            scanned,
            parent_seq,
            anchor,
            priority_locals,
            unsat_locals,
            task["n_singles"],
            task["n_combos"],
            task["seed"] + 97,
        )
        work = pose.clone()
        for local, aa in anchor:
            EVO._mutate(work, binder_idx[local], aa)
        anchor_idx = {binder_idx[local] for local, _ in anchor}
        design_all = [i for i in interface + shell if i not in set(interface) or True]
        design_all = [i for i in list(dict.fromkeys(interface + shell)) if i not in anchor_idx]
        repack = [i for i in binder_idx if i not in set(design_all)]
        seen = {parent_seq} | {row["sequence"] for row in hot_rows + singles + combos}
        n_broad = max(2, task["n_fastdesign"] // 2)
        n_focus = task["n_fastdesign"] - n_broad
        designs = _focused_fastdesign(
            work, design_all, repack, binder_idx, target_idx, task["seed"], n_broad, seen, parent_seq
        )
        focus_design = [i for i in priority_idx if i not in anchor_idx]
        if focus_design and n_focus:
            focus_repack = [i for i in binder_idx if i not in set(focus_design)]
            designs.extend(
                _focused_fastdesign(
                    work,
                    focus_design,
                    focus_repack,
                    binder_idx,
                    target_idx,
                    task["seed"] + 5000,
                    n_focus,
                    seen,
                    parent_seq,
                )
            )
        exposed = EVO._exposed_binder(pose, binder_idx, set(interface))
        pdb_dir = Path(task["pdb_dir"])
        pdb_dir.mkdir(parents=True, exist_ok=True)
        pdb_path = pdb_dir / f"{task['novelty_safe_id']}.pdb"
        work.dump_pdb(str(pdb_path))
        anchor_tokens = [EVO._pdb_token(pose, binder_idx[local]) for local, _ in anchor]
        candidates = hot_rows + singles + combos + designs
        dirty = [row["sequence"] for row in candidates if not EVO.chemistry_clean(row["sequence"])]
        if dirty:
            raise RuntimeError(f"提名产生了 {len(dirty)} 条未清除热点的候选")
        record.update(
            {
                "status": "ok",
                "error": None,
                "target_chain": target_chain,
                "binder_chain": binder_chain,
                "parent_sequence": parent_seq,
                "parent_hotspots": hot,
                "anchor": [f"{parent_seq[i]}{i + 1}{aa}" for i, aa in anchor],
                "anchor_tokens": anchor_tokens,
                "target_sequence": EVO._sequence(pose, target_idx),
                "n_interface": len(interface),
                "n_second_shell": len(shell),
                "unsat_locals": unsat_locals,
                "priority_locals": priority_locals,
                "interface_pdb": [EVO._pdb_token(pose, i) for i in interface],
                "exposed_noncontact_pdb": [EVO._pdb_token(pose, i) for i in exposed],
                "pdb_path": str(pdb_path),
                "candidates": candidates,
                "n_hotspot": len(hot_rows),
                "n_fastdesign": len(designs),
                "elapsed_sec": round(time.perf_counter() - started, 1),
            }
        )
        print(
            f"NOMINATE done {task['novelty_safe_id']} iface={len(interface)} shell={len(shell)} "
            f"hot={len(hot_rows)} singles={len(singles)} combos={len(combos)} fd={len(designs)} "
            f"exposed={len(exposed)} {record['elapsed_sec']}s",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
        print(f"NOMINATE FAIL {task['novelty_safe_id']}: {record['error']}", flush=True)
    EVO._atomic_write_json(out_path, record)
    return record


def _sample_mpnn(model, aa_order, pdb_path, exposed_pdb, temperature, hydrophilic, parent, taken, n_keep, seed, engine, extra_fix):
    kept = []
    extra_fix = list(extra_fix or [])
    for round_index in range(8):
        if len(kept) >= n_keep:
            break
        model.set_seed(seed + round_index * 101)
        if exposed_pdb is None:
            fix_pos = "A"
            if extra_fix:
                fix_pos = "A," + ",".join(extra_fix)
        else:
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
            for token in extra_fix:
                if token not in binder_tokens:
                    binder_tokens.append(token)
            fix_pos = "A," + ",".join(binder_tokens) if binder_tokens else "A"
        model.prep_inputs(pdb_filename=pdb_path, chain="A,B", fix_pos=fix_pos, rm_aa="C", verbose=False)
        if hydrophilic:
            fixed = set(int(i) for i in model._inputs.get("fix_pos", []))
            bias = model._inputs["bias"]
            for index in range(bias.shape[0]):
                if index in fixed:
                    continue
                for aa, value in EVO.HYDROPHILIC_BIAS.items():
                    bias[index, aa_order[aa]] += value
        sampled = model.sample(num=1, batch=8, temperature=temperature)
        for seq in sampled["seq"]:
            parts = str(seq).split("/")
            if len(parts) != 2:
                continue
            binder = parts[1]
            if binder in taken or binder == parent or not EVO.chemistry_clean(binder) or len(binder) != len(parent):
                continue
            taken.add(binder)
            kept.append(
                {
                    "sequence": binder,
                    "mutations": EVO.mutation_list(parent, binder),
                    "scan_delta_approx_dG": None,
                    "engine": engine,
                    "temperature": temperature,
                }
            )
            if len(kept) >= n_keep:
                break
    return kept


def design_mpnn(nominations: list[dict], parents: list[dict], out_dir: Path) -> dict[str, list[dict]]:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = "2"
    import jax
    from colabdesign.af.alphafold.common import residue_constants
    from colabdesign.mpnn import mk_mpnn_model

    devices = [str(device) for device in jax.devices()]
    if any("gpu" in device.lower() or "cuda" in device.lower() for device in devices):
        raise RuntimeError(f"SolubleMPNN 看到了 GPU: {devices}")
    print(f"MPNN devices={devices} weights=soluble_v_48_020 T=0.08", flush=True)
    model = mk_mpnn_model(model_name="v_48_020", backbone_noise=0.0, weights="soluble", seed=3111111)
    aa_order = residue_constants.restype_order
    by_id = {parent["novelty_safe_id"]: parent for parent in parents}
    designed: dict[str, list[dict]] = {}
    for nom in nominations:
        parent_meta = by_id[nom["novelty_safe_id"]]
        cache_path = out_dir / "cache" / "mpnn" / f"{nom['novelty_safe_id']}.json"
        cached = EVO._load_json(cache_path)
        if cached is not None:
            designed[nom["novelty_safe_id"]] = cached["candidates"]
            print(f"MPNN cache {nom['novelty_safe_id']} n={len(cached['candidates'])}", flush=True)
            continue
        parent = nom["parent_sequence"]
        taken = {parent} | {row["sequence"] for row in nom["candidates"]}
        extra_fix = list(nom.get("anchor_tokens") or [])
        surface = []
        if parent_meta["n_surface"] and nom.get("exposed_noncontact_pdb"):
            surface = _sample_mpnn(
                model,
                aa_order,
                nom["pdb_path"],
                exposed_pdb=nom["exposed_noncontact_pdb"],
                temperature=0.08,
                hydrophilic=True,
                parent=parent,
                taken=taken,
                n_keep=parent_meta["n_surface"],
                seed=3111111 + int(nom["leaderboard_rank"]) * 17,
                engine="solublempnn_surface",
                extra_fix=extra_fix,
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
            n_keep=parent_meta["n_full"],
            seed=4111111 + int(nom["leaderboard_rank"]) * 17,
            engine="solublempnn_full",
            extra_fix=extra_fix,
        )
        rows = surface + full
        designed[nom["novelty_safe_id"]] = rows
        EVO._atomic_write_json(
            cache_path,
            {
                "schema": 1,
                "status": "ok",
                "novelty_safe_id": nom["novelty_safe_id"],
                "candidates": rows,
                "n_surface": len(surface),
                "n_full": len(full),
            },
        )
        print(f"MPNN {nom['novelty_safe_id']} surface={len(surface)} full={len(full)}", flush=True)
    return designed


def iter_variant_specs(parent: dict, nom: dict, mpnn_rows: list[dict]) -> list[dict]:
    specs = [
        {
            "design_id": f"{parent['novelty_safe_id']}__parent",
            "engine": "parent",
            "sequence": nom["parent_sequence"],
            "mutations": [],
            "scan_delta_approx_dG": 0.0,
            "seed": 3111111,
        }
    ]
    prefix = {
        "hotspot_single": "hot",
        "hotspot_double": "hot2",
        "pyrosetta_ssm": "ssm",
        "pyrosetta_combo": "combo",
        "pyrosetta_fastdesign": "fd",
    }
    counters: dict[str, int] = {}
    for cand in nom["candidates"]:
        engine = cand["engine"]
        counters[engine] = counters.get(engine, 0) + 1
        specs.append(
            {
                "design_id": f"{parent['novelty_safe_id']}__{prefix[engine]}_{counters[engine]}",
                "engine": engine,
                "sequence": cand["sequence"],
                "mutations": list(cand["mutations"]),
                "scan_delta_approx_dG": cand.get("scan_delta_approx_dG"),
                "seed": 5000000 + len(specs) * 13 + int(parent["leaderboard_rank"]),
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
                "seed": 6000000 + len(specs) * 13 + int(parent["leaderboard_rank"]),
            }
        )
    return specs


EVO.iter_variant_specs = iter_variant_specs


def _qualified(row: dict) -> bool:
    return bool(
        row.get("engine") != "parent"
        and row.get("status") == "ok"
        and row.get("cys_count") == 0
        and row.get("chem_hotspot_count") == 0
        and row.get("safety_pass") is True
        and row.get("sequence")
        and isinstance(row.get("pyr_dG"), float)
    )


def _mark_elites(records: list[dict], parents: list[dict]) -> None:
    meta = {parent["novelty_safe_id"]: parent for parent in parents}
    for row in records:
        parent = meta.get(row.get("novelty_safe_id") or "")
        if parent:
            row["cluster_id"] = parent["cluster_id"]
            row["route"] = parent["route"]
            row["board_physics_score"] = parent["board_physics_score"]
            row["board_ipsae"] = parent["board_ipsae"]
        row["qualified_clean"] = _qualified(row)
        row["elite"] = False
    for parent in parents:
        family = [row for row in records if row.get("novelty_safe_id") == parent["novelty_safe_id"]]
        base = next(row for row in family if row.get("engine") == "parent")
        qualified = [row for row in family if row.get("qualified_clean")]
        chosen = set()
        for row in qualified:
            if row.get("beats_parent"):
                chosen.add(row["design_id"])
        if base.get("status") == "ok":
            improved = [
                row for row in qualified
                if row["pyr_unsat_hbonds"] <= base["pyr_unsat_hbonds"]
                or row["pyr_dG"] <= base["pyr_dG"] - 0.5
            ]
        else:
            improved = list(qualified)
        improved.sort(key=lambda row: (row["pyr_unsat_hbonds"], row["pyr_dG"], -row["pyr_sc_value"], row["n_mutations"]))
        for row in improved:
            if len(chosen) >= 4:
                break
            chosen.add(row["design_id"])
        for row in family:
            row["elite"] = row["design_id"] in chosen


def _write_fasta(records: list[dict], fasta_path: Path) -> list[dict]:
    elites = [row for row in records if row.get("elite") and row.get("sequence")]
    elites.sort(key=lambda row: (row.get("cluster_id") or 99, row["pyr_unsat_hbonds"], row["pyr_dG"], -row["pyr_sc_value"]))
    temporary = fasta_path.with_suffix(".fasta.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in elites:
            handle.write(
                f">{row['design_id']} parent={row['novelty_safe_id']} cluster={row.get('cluster_id')} "
                f"engine={row['engine']} n_mut={row['n_mutations']} dG={row['pyr_dG']} "
                f"sc={row['pyr_sc_value']} unsat={row['pyr_unsat_hbonds']} "
                f"identity={row['max_known_identity_cov80']} muts={row['mutations']}\n"
            )
            handle.write(row["sequence"] + "\n")
    temporary.replace(fasta_path)
    return elites


def _best_qualified(base: dict, variants: list[dict]) -> dict | None:
    qualified = [row for row in variants if row.get("qualified_clean")]
    if not qualified or base.get("status") != "ok":
        return None
    held = [row for row in qualified if row["pyr_unsat_hbonds"] <= base["pyr_unsat_hbonds"]]
    pool = held or qualified
    return min(pool, key=lambda row: (row["pyr_unsat_hbonds"], row["pyr_dG"], -row["pyr_sc_value"], row["n_mutations"]))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="四个独立高分簇的 12 核 CPU 定向进化")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def _smoke() -> int:
    import pyrosetta

    pyrosetta.init(
        "-mute all -ignore_unrecognized_res true -load_PDB_components false "
        f"-holes:dalphaball {EVO.DALPHABALL} -multithreading:total_threads 1",
        silent=True,
    )
    EVO._SFX = pyrosetta.create_score_function("ref2015")
    for parent in PARENTS:
        path = Path(parent["struct"])
        if not path.is_file():
            print(f"SMOKE missing {path}", flush=True)
            return 1
        pose = pyrosetta.pose_from_file(str(path))
        target_idx, binder_idx, target_chain, binder_chain = EVO._chain_indices(pose)
        seq = EVO._sequence(pose, binder_idx)
        hot = EVO.chem_hotspots(seq)
        groups = hotspot_groups(seq)
        print(
            f"SMOKE {parent['design_id']} cluster={parent['cluster_id']} "
            f"target={target_chain}:{len(target_idx)} binder={binder_chain}:{len(binder_idx)} "
            f"hot={hot} groups={[(g['kind'], [p + 1 for p in g['positions']]) for g in groups]}",
            flush=True,
        )
        if len(target_idx) != 219 or len(binder_idx) != len(seq):
            print("SMOKE length mismatch", flush=True)
            return 1
        if target_chain != "A" or binder_chain != "B":
            print(f"SMOKE unexpected chains {target_chain}/{binder_chain}", flush=True)
            return 1
        if parent["cluster_id"] in (2, 3) and not EVO.chemistry_clean(seq):
            print("SMOKE expected clean parent", flush=True)
            return 1
        if parent["cluster_id"] in (4, 7) and hot["chem_hotspot_count"] < 1:
            print("SMOKE expected hotspot parent", flush=True)
            return 1
    print("SMOKE_OK", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
        raise SystemExit("CUDA_VISIBLE_DEVICES 非空，拒绝启动")
    if args.workers < 1 or args.workers > MAX_WORKERS:
        raise SystemExit(f"workers 必须在 1–{MAX_WORKERS}，收到 {args.workers}")
    if not EVO.DALPHABALL.is_file():
        raise SystemExit(f"缺少 DAlphaBall: {EVO.DALPHABALL}")
    if not EVO.SOLUBLE_PT.is_file():
        raise SystemExit(f"缺少 SolubleMPNN 权重: {EVO.SOLUBLE_PT}")
    if args.smoke:
        return _smoke()
    n_known = 0
    from check_novelty import read_fasta

    for fasta in sorted(EVO.NOVELTY_DIR.glob("*.fasta")):
        n_known += len(read_fasta(fasta))
    if n_known != 122:
        raise SystemExit(f"原创度库应为 122 条，实际 {n_known}")
    for parent in PARENTS:
        if not Path(parent["struct"]).is_file():
            raise SystemExit(f"缺少结构 {parent['struct']}")
    EVO._nice()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "parents.json").write_text(
        json.dumps(
            {
                "workers": args.workers,
                "nproc": os.cpu_count(),
                "cuda": "",
                "cap": MAX_WORKERS,
                "skipped_cluster_6": "il7ra_wide_L92_rank_4 与已进化 PXDesign B1 L62 同簇",
                "parents": PARENTS,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"PARENTS n={len(PARENTS)} workers={args.workers} nproc={os.cpu_count()} cuda='' jax=cpu nice=10 cap={MAX_WORKERS}",
        flush=True,
    )
    nom_dir = out_dir / "cache" / "nominate"
    pdb_dir = out_dir / "parent_pdb"
    nom_tasks = []
    for index, parent in enumerate(PARENTS):
        nom_tasks.append(
            {
                **parent,
                "expect_hotspot": parent["cluster_id"] in (4, 7),
                "seed": 3111111 + index * 10007,
                "out_json": str(nom_dir / f"{parent['novelty_safe_id']}.json"),
                "pdb_dir": str(pdb_dir),
            }
        )
    print(f"STAGE nominate workers={min(args.workers, len(nom_tasks))}", flush=True)
    nominated = EVO._pool_map(min(args.workers, len(nom_tasks)), nominate_cluster, nom_tasks)
    failed = [row for row in nominated if row.get("status") != "ok"]
    if failed:
        for row in failed:
            print(f"NOMINATE_ERROR {row.get('novelty_safe_id')}: {row.get('error')}", flush=True)
            if row.get("traceback"):
                print(row["traceback"], flush=True)
        raise SystemExit("提名阶段失败，停止在 FastRelax 之前")
    nominations = {row["novelty_safe_id"]: row for row in nominated}
    for row in nominated:
        row["leaderboard_rank"] = next(
            parent["leaderboard_rank"] for parent in PARENTS if parent["novelty_safe_id"] == row["novelty_safe_id"]
        )
    print("STAGE solublempnn T=0.08", flush=True)
    mpnn = design_mpnn(nominated, PARENTS, out_dir)
    relax_dir = out_dir / "cache" / "relax"
    relax_tasks = []
    for parent in PARENTS:
        nom = nominations[parent["novelty_safe_id"]]
        pieces = iter_variant_specs(parent, nom, mpnn.get(parent["novelty_safe_id"], []))
        print(
            f"  VARIANTS {parent['novelty_safe_id']} n={len(pieces) - 1} "
            f"(with parent {len(pieces)})",
            flush=True,
        )
        if not (30 <= len(pieces) - 1 <= 45):
            print(f"  WARN variant count outside 30–40: {len(pieces) - 1}", flush=True)
        for piece in pieces:
            if piece["engine"] != "parent" and not EVO.chemistry_clean(piece["sequence"]):
                raise SystemExit(f"拒绝含热点候选 {piece['design_id']}")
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
    print(f"STAGE relax n={len(relax_tasks)} workers={args.workers}", flush=True)
    EVO._pool_map(args.workers, EVO.relax_candidate, relax_tasks)
    records = EVO.assemble(PARENTS, nominations, mpnn, relax_dir)
    _mark_elites(records, PARENTS)
    csv_path = out_dir / "evo_clusters_ranked.csv"
    fasta_path = out_dir / "evo_clusters_top_for_esmfold2.fasta"
    EVO.write_outputs(records, csv_path, fasta_path)
    elites = _write_fasta(records, fasta_path)
    ok = [row for row in records if row.get("status") == "ok"]
    print(
        f"CLUSTER_EVO_DONE records={len(records)} ok={len(ok)} elites={len(elites)} "
        f"csv={csv_path} fasta={fasta_path}",
        flush=True,
    )
    for parent in PARENTS:
        family = [row for row in records if row.get("novelty_safe_id") == parent["novelty_safe_id"]]
        base = next(row for row in family if row.get("engine") == "parent")
        variants = [row for row in family if row.get("engine") != "parent" and row.get("status") == "ok"]
        qualified = [row for row in variants if row.get("qualified_clean")]
        best = _best_qualified(base, variants)
        print(
            f"REPORT {parent['novelty_safe_id']} cluster={parent['cluster_id']} "
            f"parent_dG={base.get('pyr_dG')} parent_sc={base.get('pyr_sc_value')} "
            f"parent_unsat={base.get('pyr_unsat_hbonds')} parent_ident={base.get('max_known_identity_cov80')} "
            f"variants={len(variants)} qualified={len(qualified)}",
            flush=True,
        )
        if best:
            print(
                f"  BEST {best['design_id']} engine={best['engine']} mut={best['mutations']} "
                f"dG={best['pyr_dG']} sc={best['pyr_sc_value']} unsat={best['pyr_unsat_hbonds']} "
                f"ddG={best['delta_pyr_dG']} dSC={best['delta_pyr_sc_value']} dUnsat={best['delta_unsat_hbonds']} "
                f"nmut={best['n_mutations']} ident={best['max_known_identity_cov80']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
