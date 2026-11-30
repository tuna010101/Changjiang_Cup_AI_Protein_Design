#!/usr/bin/env python3
"""Master C3-invariant ranking of every official full-trimer ESMFold2 score.

Reads the six trimer score tables, keeps one row per exact sequence (highest
ipSAE, then the later wave), and maps each ok structure onto 2RE9 chains
A, B and C over all six chain permutations. Geometry, novelty, chemical
liability and a greedy <50% identity clustering are written to
master_trimer_ranked.csv. A 40-member orthogonal set spanning epitope tags
and generator families is written under 03_orthogonal_validation/.

Stdout prints counts and design ids only.
"""

from __future__ import annotations

import csv
import importlib.util
import re
import sys
from collections import defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
OFF = TRACK / "runs" / "02_esmfold2_official"
PX = TRACK / "runs" / "01_generation" / "pxdesign_web"
VAL = TRACK / "runs" / "03_orthogonal_validation"
sys.path.insert(0, str(ROOT / "scripts"))

from check_novelty import global_alignment_stats, read_fasta  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "tl1a_esmfold2_trimer",
    TRACK / "scripts" / "03b_score_tl1a_trimer_esmfold2.py",
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

CRYSTAL_ORDER = ("A", "B", "C")
# Union of the four trimer epitope panels (floor, DR3 DE-loop, rim10, C03V)
# after dropping A157, which is not in the C03V contact triple A103/A156/A158.
# 8 + 6 = 14.
HOTSPOT_14 = {
    "A": (103, 156, 158, 207, 208, 209, 239, 241),
    "B": (175, 176, 187, 188, 190, 192),
}
HOTSPOT_14_AA = {
    103: "R", 156: "R", 158: "M", 207: "N", 208: "W", 209: "F", 239: "T", 241: "E",
    175: "D", 176: "S", 187: "S", 188: "Y", 190: "E", 192: "T",
}
DR3DE = (187, 188, 190, 192)
C03V = (103, 156, 158)
RIM_EXTRA = (124, 156, 157, 158, 239, 240)
MIN_COVERAGE = 0.80
CLUSTER_IDENTITY = 0.50

SOURCES = (
    ("wave1", OFF / "esmfold2_trimer_wave1.csv", 0),
    ("remote_wave1", OFF / "remote_wave1" / "esmfold2_trimer_remote_wave1.csv", 1),
    ("remote_wave2_px_b2", OFF / "remote_wave2" / "esmfold2_trimer_px_b2.csv", 2),
    ("remote_wave2_rfd3_half1", OFF / "remote_wave2" / "esmfold2_trimer_rfd3_176271_half1.csv", 3),
    ("local_wave2", OFF / "local_wave2" / "esmfold2_trimer_local_wave2.csv", 4),
    ("local_slot2", OFF / "local_slot2" / "esmfold2_trimer_slot2.csv", 5),
)

STRUCT_ORDER = {
    "wave1": [OFF / "trimer" / "structures", OFF / "remote_wave1" / "structures", OFF / "remote_wave2" / "structures"],
    "remote_wave1": [OFF / "remote_wave1" / "structures", OFF / "trimer" / "structures", OFF / "remote_wave2" / "structures"],
    "remote_wave2_px_b2": [OFF / "remote_wave2" / "structures", OFF / "trimer" / "structures", OFF / "remote_wave1" / "structures"],
    "remote_wave2_rfd3_half1": [OFF / "remote_wave2" / "structures", OFF / "trimer" / "structures", OFF / "remote_wave1" / "structures"],
    "local_wave2": [OFF / "trimer" / "structures", OFF / "local_wave2" / "structures", OFF / "remote_wave2" / "structures"],
    "local_slot2": [OFF / "trimer" / "structures", OFF / "local_slot2" / "structures", OFF / "remote_wave2" / "structures"],
}

MASTER_FIELDS = [
    "design_id", "origin", "family", "source_csv", "status", "length", "n_cys",
    "sequence",
    "trimer_ipsae_max", "trimer_iptm", "trimer_ptm", "trimer_plddt_binder",
    "trimer_plddt_target", "trimer_pae_inter", "delta_ipsae_trimer_minus_dimer",
    "dimer_ipsae_max",
    "task_name", "ptx_iptm", "af2_iptm", "af2_ig_easy_success",
    "c3_perm", "c3_rmsd_ABC",
    "c3_xtal_chainC_min_A", "c3_xtal_chainC_clash_2p2", "c3_xtal_chainC_clash_2p5",
    "c3_glycan_min_A", "c3_n_hotspot_10A", "c3_n_dr3de_contacts", "c3_n_c03v_contacts",
    "epitope_tag",
    "max_identity_pct_cov80", "matched_coverage", "closest_known",
    "n_NG", "n_DG", "n_DS", "n_NS", "n_NxST",
    "cluster_id_50", "cluster_size", "is_cluster_seed",
    "structure_path", "geometry_note", "n_duplicate_records",
]

TOP_FIELDS = [
    "diversity_pick", "rank_by_ipsae", "cluster_id_50", "cluster_size",
    "design_id", "origin", "family", "task_name", "epitope_tag",
    "length", "trimer_ipsae_max", "trimer_iptm", "trimer_plddt_binder",
    "c3_perm", "c3_rmsd_ABC", "c3_xtal_chainC_min_A",
    "c3_xtal_chainC_clash_2p2", "c3_xtal_chainC_clash_2p5", "c3_glycan_min_A",
    "c3_n_hotspot_10A", "c3_n_dr3de_contacts", "c3_n_c03v_contacts",
    "ptx_iptm", "af2_iptm", "af2_ig_easy_success",
    "max_identity_pct_cov80", "n_NG", "n_DG", "n_DS", "n_NS", "n_NxST",
    "sequence",
]


def as_float(value, default: float = -1.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def clean_seq(text: str) -> str:
    return "".join((text or "").split()).upper()


def load_score_rows() -> list[dict]:
    rows = []
    for source, path, rank in SOURCES:
        if not path.is_file():
            print(f"[master] missing {source}: {path.name}", flush=True)
            continue
        with path.open(newline="", encoding="utf-8", errors="replace") as handle:
            for index, row in enumerate(csv.DictReader(handle)):
                seq = clean_seq(row.get("sequence", ""))
                if not seq:
                    continue
                row = dict(row)
                row["sequence"] = seq
                row["source_csv"] = source
                row["source_rank"] = rank
                row["row_index"] = index
                rows.append(row)
        print(f"[master] read {source} n={sum(1 for row in rows if row['source_csv']==source)}", flush=True)
    return rows


def keep_best(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["sequence"]].append(row)
    kept = []
    for seq, group in grouped.items():
        def sort_key(row: dict) -> tuple:
            ok = 1 if row.get("status") == "ok" else 0
            ipsae = as_float(row.get("trimer_ipsae_max"), -1.0) if ok else -1.0
            return (ok, ipsae, int(row["source_rank"]), int(row["row_index"]))

        winner = max(group, key=sort_key)
        winner["n_duplicate_records"] = len(group)
        kept.append(winner)
    return kept


def px_lookup() -> dict[str, dict]:
    """Sequence -> PXDesign metrics. Per-job summary fills gaps in the harvest table."""
    found: dict[str, dict] = {}

    def store(seq: str, meta: dict) -> None:
        seq = clean_seq(seq)
        if not seq:
            return
        current = found.get(seq)
        if current is None or (not current.get("ptx_iptm") and meta.get("ptx_iptm")):
            found[seq] = meta

    harvest = PX / "harvested_all_summary.csv"
    if harvest.is_file():
        with harvest.open(newline="", encoding="utf-8", errors="replace") as handle:
            for row in csv.DictReader(handle):
                store(row.get("sequence", ""), {
                    "task_name": row.get("task_name", ""),
                    "ptx_iptm": row.get("ptx_iptm", ""),
                    "af2_iptm": row.get("af2_iptm", ""),
                    "af2_ig_easy_success": row.get("af2_ig_easy_success", ""),
                })
    for path in sorted(PX.glob("acc*/design_outputs/*/summary.csv")):
        task = path.parent.name
        with path.open(newline="", encoding="utf-8", errors="replace") as handle:
            for row in csv.DictReader(handle):
                store(row.get("sequence", ""), {
                    "task_name": row.get("task_name") or task,
                    "ptx_iptm": row.get("ptx_iptm", ""),
                    "af2_iptm": row.get("af2_iptm", ""),
                    "af2_ig_easy_success": row.get("AF2-IG-easy-success", row.get("af2_ig_easy_success", "")),
                })
    return found


def find_structure(design_id: str, source: str) -> Path | None:
    roots = STRUCT_ORDER.get(source, [OFF / "trimer" / "structures"])
    for root in roots:
        for ext in (".cif", ".pdb"):
            path = root / f"{design_id}{ext}"
            if path.is_file():
                return path
    return None


def family_of(origin: str, design_id: str) -> str:
    text = f"{origin} {design_id}".lower()
    if "bindcraft" in text:
        return "bindcraft"
    if "rfd3" in text:
        return "rfd3"
    if "mosaic" in text or "boltz" in text:
        return "mosaic"
    if "pxdesign" in text or "tri_px" in text or design_id.lower().startswith("tl1a_px"):
        return "pxdesign"
    return "other"


def motif_counts(seq: str) -> dict[str, int]:
    n_nxst = 0
    for i in range(len(seq) - 2):
        if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in "ST":
            n_nxst += 1
    return {
        "n_NG": seq.count("NG"),
        "n_DG": seq.count("DG"),
        "n_DS": seq.count("DS"),
        "n_NS": seq.count("NS"),
        "n_NxST": n_nxst,
    }


def novelty_hit(seq: str, known: list[tuple[str, str]]) -> tuple[float, float, str]:
    best_id = 0.0
    best_cov = 0.0
    best_ref = ""
    for ref_id, ref_seq in known:
        ident, cov = global_alignment_stats(seq, ref_seq)
        if cov + 1e-12 >= MIN_COVERAGE and ident > best_id:
            best_id, best_cov, best_ref = ident, cov, ref_id
    return best_id, best_cov, best_ref


def assert_sites(wt: str) -> None:
    for uniprot, aa in HOTSPOT_14_AA.items():
        got = wt[uniprot - mod.UNIPROT_START]
        if got != aa:
            raise SystemExit(f"WT UniProt {uniprot} is {got}, expected {aa}")
    print("[master] hotspot-14 WT check passed", flush=True)


def heavy_of(rec, uniprot: int) -> np.ndarray:
    for res, uid in zip(rec["residues"], rec["uniprot"]):
        if uid != uniprot:
            continue
        pts = [
            [atom.pos.x, atom.pos.y, atom.pos.z]
            for atom in res
            if atom.element.name != "H"
        ]
        if not pts:
            return np.zeros((0, 3), dtype=np.float64)
        return np.asarray(pts, dtype=np.float64)
    return np.zeros((0, 3), dtype=np.float64)


def site_hit(rec, binder_ca, binder_heavy, uniprot: int, ca_cut: float, heavy_cut: float | None) -> bool:
    ca = rec["ca_u"].get(uniprot)
    if ca is not None and float(np.linalg.norm(binder_ca - ca, axis=-1).min()) <= ca_cut:
        return True
    if heavy_cut is None:
        return False
    block = heavy_of(rec, uniprot)
    if block.size == 0:
        return False
    return mod.dimer.min_dist(binder_heavy, block) <= heavy_cut


def count_sites(parsed, binder_ca, perm, table) -> int:
    total = 0
    for pred_name, xtal_name in zip(perm, CRYSTAL_ORDER):
        sites = table.get(xtal_name)
        if not sites:
            continue
        total += mod.dimer.contacts_10a(parsed[pred_name]["ca_u"], binder_ca, sites)
    return total


def c3_frame(cif_path: Path, crystal, wt: str) -> dict:
    import gemmi

    pred_st = gemmi.read_structure(str(cif_path))
    parsed = mod.parse_prediction(pred_st, wt)
    for name in CRYSTAL_ORDER:
        rec = parsed.get(name)
        if rec is None or rec["seq"] != wt:
            raise RuntimeError(f"missing WT chain {name}")
    binder = parsed.get(mod.BINDER_CHAIN)
    if binder is None or binder["seq"] == wt:
        others = [(name, rec) for name, rec in parsed.items() if rec["seq"] != wt]
        if len(others) != 1:
            raise RuntimeError("binder parse failed")
        binder = others[0][1]
    dists = sorted(
        (mod.dimer.min_dist(binder["heavy"], parsed[name]["heavy"]), name)
        for name in CRYSTAL_ORDER
    )
    uncontacted = dists[2][1]
    trials = []
    for perm in permutations(CRYSTAL_ORDER):
        mobile_parts = []
        target_parts = []
        for pred_name, xtal_name in zip(perm, CRYSTAL_ORDER):
            pred_pts = []
            xtal_pts = []
            for uniprot, xyz in parsed[pred_name]["ca_u"].items():
                if uniprot in crystal[xtal_name]["ca_u"]:
                    pred_pts.append(xyz)
                    xtal_pts.append(crystal[xtal_name]["ca_u"][uniprot])
            pred_arr = np.asarray(pred_pts, dtype=np.float64)
            xtal_arr = np.asarray(xtal_pts, dtype=np.float64)
            if pred_arr.shape[0] < 50:
                raise RuntimeError(f"perm {''.join(perm)} common CA {pred_arr.shape[0]}")
            mobile_parts.append(pred_arr)
            target_parts.append(xtal_arr)
        mobile = np.concatenate(mobile_parts, axis=0)
        target = np.concatenate(target_parts, axis=0)
        apply = mod.dimer.kabsch_apply(mobile, target)
        aligned = apply(mobile)
        rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=-1))))
        binder_h = apply(binder["heavy"])
        xtal_c = mod.dimer.min_dist(binder_h, crystal["C"]["heavy"])
        hotspot9 = count_sites(parsed, binder["ca"], perm, mod.HOTSPOT)
        trials.append({
            "perm": perm,
            "rmsd": rmsd,
            "hotspot9": hotspot9,
            "xtal_c": xtal_c,
            "clash_2p2": mod.dimer.n_close(binder_h, crystal["C"]["heavy"], 2.2),
            "clash_2p5": mod.dimer.n_close(binder_h, crystal["C"]["heavy"], 2.5),
            "apply": apply,
        })
    c3_valid = [row for row in trials if row["perm"][2] == uncontacted and row["rmsd"] < 4.5]
    pool = c3_valid or [row for row in trials if row["perm"][2] == uncontacted] or trials
    pool.sort(key=lambda row: (
        row["rmsd"],
        -row["hotspot9"],
        -(row["xtal_c"] if np.isfinite(row["xtal_c"]) else -1e9),
    ))
    best = pool[0]
    perm = best["perm"]
    chain_for = {xtal_name: pred_name for pred_name, xtal_name in zip(perm, CRYSTAL_ORDER)}
    gly_vals = []
    for xtal_name in CRYSTAL_ORDER:
        for gly in mod.dimer.GLYCANS:
            atoms = crystal[xtal_name]["heavy_u"].get(gly)
            if atoms is not None and len(atoms):
                gly_vals.append(mod.dimer.min_dist(best["apply"](binder["heavy"]), atoms))
    gly = float(min(gly_vals)) if gly_vals else float("nan")
    hotspot14 = count_sites(parsed, binder["ca"], perm, HOTSPOT_14)
    pred_b = parsed[chain_for["B"]]
    pred_a = parsed[chain_for["A"]]
    dr3 = sum(
        site_hit(pred_b, binder["ca"], binder["heavy"], uniprot, 8.0, 5.0)
        for uniprot in DR3DE
    )
    c03 = sum(
        site_hit(pred_a, binder["ca"], binder["heavy"], uniprot, 8.0, None)
        for uniprot in C03V
    )
    floor_n = count_sites(parsed, binder["ca"], perm, mod.dimer.FLOOR)
    rim_n = mod.dimer.contacts_10a(pred_a["ca_u"], binder["ca"], RIM_EXTRA)
    tag = epitope_tag(floor_n, dr3, rim_n, c03)
    return {
        "c3_perm": "".join(perm),
        "c3_rmsd_ABC": round(best["rmsd"], 3),
        "c3_xtal_chainC_min_A": None if not np.isfinite(best["xtal_c"]) else round(best["xtal_c"], 2),
        "c3_xtal_chainC_clash_2p2": int(best["clash_2p2"]),
        "c3_xtal_chainC_clash_2p5": int(best["clash_2p5"]),
        "c3_glycan_min_A": None if not np.isfinite(gly) else round(gly, 2),
        "c3_n_hotspot_10A": int(hotspot14),
        "c3_n_dr3de_contacts": int(dr3),
        "c3_n_c03v_contacts": int(c03),
        "epitope_tag": tag,
        "geometry_note": "",
    }


def epitope_tag(floor_n: int, dr3_n: int, rim_n: int, c03_n: int) -> str:
    scores = (
        ("c03v", c03_n / 3.0),
        ("dr3de", dr3_n / 4.0),
        ("rim", rim_n / 6.0),
        ("floor", floor_n / 7.0),
    )
    ranked = [item for item in scores if item[1] > 0]
    if not ranked:
        return "none"
    ranked.sort(key=lambda item: item[1], reverse=True)
    tag = ranked[0][0]
    if len(ranked) > 1 and ranked[1][1] >= 0.75 * ranked[0][1]:
        tag = f"{ranked[0][0]}+{ranked[1][0]}"
    return tag


def pairwise_identity(aligner, s1: str, s2: str) -> float:
    aln = aligner.align(s1, s2)[0]
    matches = 0
    for (a0, a1), (b0, b1) in zip(*aln.aligned):
        for i in range(a1 - a0):
            if s1[a0 + i] == s2[b0 + i]:
                matches += 1
    return matches / max(1, min(len(s1), len(s2)))


def assign_clusters(rows: list[dict]) -> None:
    from Bio import Align

    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5
    order = sorted(
        [row for row in rows if row.get("status") == "ok"],
        key=lambda row: (-as_float(row.get("trimer_ipsae_max")), row["design_id"]),
    )
    clusters: list[dict] = []
    for row in order:
        placed = None
        for cluster in clusters:
            if pairwise_identity(aligner, row["sequence"], cluster["rep"]) >= CLUSTER_IDENTITY:
                placed = cluster
                break
        if placed is None:
            clusters.append({"id": len(clusters) + 1, "rep": row["sequence"], "members": [row]})
            row["cluster_id_50"] = len(clusters)
            row["is_cluster_seed"] = 1
        else:
            placed["members"].append(row)
            row["cluster_id_50"] = placed["id"]
            row["is_cluster_seed"] = 0
    sizes = {cluster["id"]: len(cluster["members"]) for cluster in clusters}
    for row in rows:
        if row.get("cluster_id_50"):
            row["cluster_size"] = sizes[row["cluster_id_50"]]
        else:
            row["cluster_id_50"] = ""
            row["cluster_size"] = ""
            row["is_cluster_seed"] = ""
    print(f"[master] clusters={len(clusters)} ok={len(order)}", flush=True)


def geometry_or_blank(row: dict, crystal, wt: str) -> dict:
    path = find_structure(row["design_id"], row["source_csv"])
    blank = {
        "c3_perm": "",
        "c3_rmsd_ABC": "",
        "c3_xtal_chainC_min_A": "",
        "c3_xtal_chainC_clash_2p2": "",
        "c3_xtal_chainC_clash_2p5": "",
        "c3_glycan_min_A": "",
        "c3_n_hotspot_10A": "",
        "c3_n_dr3de_contacts": "",
        "c3_n_c03v_contacts": "",
        "epitope_tag": "",
        "structure_path": "",
        "geometry_note": "",
    }
    if row.get("status") != "ok":
        blank["geometry_note"] = "not_ok"
        return blank
    if path is None:
        blank["geometry_note"] = "missing_structure"
        return blank
    try:
        frame = c3_frame(path, crystal, wt)
    except Exception as exc:
        blank["structure_path"] = str(path.relative_to(TRACK))
        blank["geometry_note"] = f"{exc.__class__.__name__}"
        print(f"[master] geometry failed {row['design_id']} {exc.__class__.__name__}", flush=True)
        return blank
    frame["structure_path"] = str(path.relative_to(TRACK))
    return frame


def is_clean(row: dict) -> bool:
    if row.get("c3_xtal_chainC_clash_2p5") == "" or row.get("c3_glycan_min_A") == "":
        return False
    return int(row["c3_xtal_chainC_clash_2p5"]) == 0 and float(row["c3_glycan_min_A"]) >= 3.0


def select_top40(rows: list[dict]) -> list[dict]:
    by_cluster: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("status") != "ok" or row.get("cluster_id_50") == "":
            continue
        if is_clean(row):
            by_cluster[int(row["cluster_id_50"])].append(row)
    reps = []
    for members in by_cluster.values():
        members.sort(key=lambda row: (-as_float(row.get("trimer_ipsae_max")), row["design_id"]))
        reps.append(members[0])
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in reps:
        primary = (row.get("epitope_tag") or "none").split("+")[0]
        buckets[(row.get("family") or "other", primary)].append(row)
    for members in buckets.values():
        members.sort(key=lambda row: (-as_float(row.get("trimer_ipsae_max")), row["design_id"]))
    selected = []
    seen = set()
    keys = sorted(buckets)
    while len(selected) < 40:
        progress = False
        for key in keys:
            if not buckets[key]:
                continue
            row = buckets[key].pop(0)
            if row["design_id"] in seen:
                continue
            seen.add(row["design_id"])
            selected.append(row)
            progress = True
            if len(selected) >= 40:
                break
        if not progress:
            break
    return selected


def write_table(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def check_against_previous(rows: list[dict]) -> None:
    prev = OFF / "local_wave2" / "c3_geometry_wave1_local.csv"
    if not prev.is_file():
        return
    by_id = {row["design_id"]: row for row in rows}
    n = 0
    perm_mismatch = 0
    rmsd_delta = 0.0
    with prev.open(newline="", encoding="utf-8") as handle:
        for old in csv.DictReader(handle):
            new = by_id.get(old["design_id"])
            if new is None or new.get("c3_perm") == "":
                continue
            n += 1
            if new["c3_perm"] != old.get("c3_perm", ""):
                perm_mismatch += 1
            rmsd_delta = max(rmsd_delta, abs(float(new["c3_rmsd_ABC"]) - float(old["c3_rmsd"])))
    print(
        f"[master] qc_vs_03g n={n} perm_mismatch={perm_mismatch} max_rmsd_delta={rmsd_delta:.3f}",
        flush=True,
    )


def main() -> None:
    wt = mod.dimer.read_wt()
    mod.assert_hotspots(wt)
    assert_sites(wt)
    _path, crystal = mod.dimer.load_crystal()
    raw = load_score_rows()
    if not raw:
        raise SystemExit("no scored rows")
    kept = keep_best(raw)
    lookup = px_lookup()
    known = read_fasta(TRACK / "literature" / "known_binders_novelty_db.fasta")
    known.extend(read_fasta(TRACK / "data" / "pdbs" / "tl1a_official_wt.fasta"))
    if len(known) < 2:
        raise SystemExit(f"novelty references incomplete: {len(known)}")
    print(f"[master] rows={len(raw)} unique_seq={len(kept)} px_meta={len(lookup)}", flush=True)
    built = []
    n_geom = 0
    for index, row in enumerate(kept, start=1):
        seq = row["sequence"]
        meta = lookup.get(seq, {})
        frame = {"geometry_note": "not_ok", "structure_path": ""}
        if row.get("status") == "ok":
            frame = geometry_or_blank(row, crystal, wt)
            if frame.get("c3_perm"):
                n_geom += 1
        if index % 25 == 0:
            print(f"[master] geometry {index}/{len(kept)} ok_frames={n_geom}", flush=True)
        ident, cov, closest = novelty_hit(seq, known)
        motifs = motif_counts(seq)
        task = meta.get("task_name") or row.get("task_name") or ""
        built.append({
            "design_id": row.get("design_id", ""),
            "origin": row.get("origin", ""),
            "family": family_of(row.get("origin", ""), row.get("design_id", "")),
            "source_csv": row["source_csv"],
            "status": row.get("status", ""),
            "length": row.get("length", len(seq)),
            "n_cys": row.get("n_cys", seq.count("C")),
            "sequence": seq,
            "trimer_ipsae_max": row.get("trimer_ipsae_max", ""),
            "trimer_iptm": row.get("trimer_iptm", ""),
            "trimer_ptm": row.get("trimer_ptm", ""),
            "trimer_plddt_binder": row.get("trimer_plddt_binder", ""),
            "trimer_plddt_target": row.get("trimer_plddt_target", ""),
            "trimer_pae_inter": row.get("trimer_pae_inter", ""),
            "delta_ipsae_trimer_minus_dimer": row.get("delta_ipsae_trimer_minus_dimer", ""),
            "dimer_ipsae_max": row.get("dimer_ipsae_max", ""),
            "task_name": task,
            "ptx_iptm": meta.get("ptx_iptm", ""),
            "af2_iptm": meta.get("af2_iptm", ""),
            "af2_ig_easy_success": meta.get("af2_ig_easy_success", ""),
            **frame,
            "max_identity_pct_cov80": round(100.0 * ident, 2),
            "matched_coverage": round(cov, 4),
            "closest_known": closest,
            **motifs,
            "n_duplicate_records": row.get("n_duplicate_records", 1),
        })
    assign_clusters(built)
    built.sort(key=lambda row: (
        0 if row.get("status") == "ok" else 1,
        -as_float(row.get("trimer_ipsae_max")),
        row.get("design_id", ""),
    ))
    dest = OFF / "master_trimer_ranked.csv"
    write_table(dest, MASTER_FIELDS, built)
    check_against_previous(built)
    top = select_top40(built)
    ranked_top = sorted(top, key=lambda row: -as_float(row.get("trimer_ipsae_max")))
    rank_of = {row["design_id"]: i for i, row in enumerate(ranked_top, start=1)}
    top_rows = []
    for pick, row in enumerate(top, start=1):
        item = dict(row)
        item["diversity_pick"] = pick
        item["rank_by_ipsae"] = rank_of[row["design_id"]]
        top_rows.append(item)
    top_csv = VAL / "top40_clusters.csv"
    top_fasta = VAL / "top40_clusters.fasta"
    write_table(top_csv, TOP_FIELDS, top_rows)
    lines = []
    for row in top_rows:
        lines.append(
            f">{row['design_id']} origin={row['origin']} family={row['family']} "
            f"epitope={row['epitope_tag']} cluster={row['cluster_id_50']} "
            f"ipsae={row['trimer_ipsae_max']} task={row['task_name']}"
        )
        lines.append(row["sequence"])
    top_fasta.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok = [row for row in built if row.get("status") == "ok"]
    ipsae = [as_float(row.get("trimer_ipsae_max")) for row in ok]
    n_clusters = len({row["cluster_id_50"] for row in ok if row.get("cluster_id_50") != ""})
    clean_n = sum(is_clean(row) for row in ok)
    print(f"[master] csv={dest}", flush=True)
    print(f"[master] ok={len(ok)} geometry={n_geom} clean={clean_n} clusters={n_clusters}", flush=True)
    print(
        f"[master] ipSAE>=0.50={sum(v >= 0.50 for v in ipsae)} "
        f">=0.60={sum(v >= 0.60 for v in ipsae)} >=0.70={sum(v >= 0.70 for v in ipsae)}",
        flush=True,
    )
    print(f"[master] top40={len(top_rows)} csv={top_csv}", flush=True)
    families = sorted({row["family"] for row in top_rows})
    epitopes = sorted({(row.get("epitope_tag") or "none").split("+")[0] for row in top_rows})
    print(f"[master] top40_families={families} top40_epitopes={epitopes}", flush=True)
    print(
        "[top20] rank design_id family epitope ipSAE ipTM pLDDT perm rmsd chainC clash2.5 glycan hot14 dr3de c03v cluster",
        flush=True,
    )
    for row in ranked_top[:20]:
        print(
            f"[top20] {rank_of[row['design_id']]} {row['design_id']} {row['family']} "
            f"{row['epitope_tag']} ipSAE={row['trimer_ipsae_max']} ipTM={row['trimer_iptm']} "
            f"pLDDT={row['trimer_plddt_binder']} perm={row['c3_perm']} rmsd={row['c3_rmsd_ABC']} "
            f"chainC={row['c3_xtal_chainC_min_A']} clash2.5={row['c3_xtal_chainC_clash_2p5']} "
            f"glycan={row['c3_glycan_min_A']} hot={row['c3_n_hotspot_10A']} "
            f"dr3de={row['c3_n_dr3de_contacts']} c03v={row['c3_n_c03v_contacts']} "
            f"cluster={row['cluster_id_50']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
