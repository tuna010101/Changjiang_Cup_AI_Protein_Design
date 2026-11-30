#!/usr/bin/env python3
"""CPU-only panel for MSA Chai-1: novelty, C3 geometry, <50% clusters.

Reads the five scored full-trimer ESMFold2 CSVs. Does not print sequences.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import sys
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
OFF = TRACK / "runs" / "02_esmfold2_official"
OUT = TRACK / "runs" / "03_orthogonal_validation" / "chai1_msa"
SMOKE = (
    TRACK
    / "runs/03_orthogonal_validation/chai1_msa_smoke/boltz2_floor_L84_b001_r0_mpnn7"
)
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(TRACK / "scripts"))

from check_novelty import global_alignment_stats, read_fasta  # noqa: E402
from tl1a_trimer_geometry import (  # noqa: E402
    AA3,
    CHAIN_LEN,
    GLYCANS,
    kabsch_apply,
    load_crystal,
    min_dist,
)

STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN = 40
MAX_LEN = 100
MAX_NOVELTY = 0.70
MIN_COV = 0.80
CLUSTER_IDENT = 0.50
RMSD_MAX = 4.5
CHAIN_C_MIN = 2.5
GLYCAN_MIN = 3.0
PANEL_MAX = 30
HIGH_IPSAE = 0.50

REQUIRED = (
    "C03V",
    "DR3 DE-loop",
    "floor",
    "rim10",
    "mosaic_boltz2",
    "rfd3_176122",
    "bindcraft",
)
FILL_TAGS = ("rim10", "mosaic_boltz2", "rfd3", "bindcraft")

SOURCES = (
    ("wave1", OFF / "esmfold2_trimer_wave1.csv", (OFF / "trimer/structures", OFF / "structures")),
    (
        "remote_wave1",
        OFF / "remote_wave1/esmfold2_trimer_remote_wave1.csv",
        (OFF / "remote_wave1/structures", OFF / "trimer/structures"),
    ),
    (
        "px_b2",
        OFF / "remote_wave2/esmfold2_trimer_px_b2.csv",
        (OFF / "remote_wave2/structures", OFF / "trimer/structures"),
    ),
    (
        "rfd3_176271_half1",
        OFF / "remote_wave2/esmfold2_trimer_rfd3_176271_half1.csv",
        (OFF / "remote_wave2/structures", OFF / "trimer/structures"),
    ),
    (
        "local_wave2",
        OFF / "local_wave2/esmfold2_trimer_local_wave2.csv",
        (OFF / "trimer/structures", OFF / "structures"),
    ),
)

MANIFEST_FIELDS = [
    "design_id",
    "origin",
    "source",
    "families",
    "length",
    "n_cys",
    "trimer_ipsae_max",
    "trimer_iptm",
    "trimer_plddt_binder",
    "novelty_ident",
    "novelty_cov",
    "seq_sha256_12",
    "cif",
    "c3_perm",
    "c3_rmsd",
    "c3_rmsd_best6",
    "c3_contact_pair",
    "chain_C_min_A",
    "pred_third_min_A",
    "glycan_min_A",
    "cluster_id",
    "cluster_size",
    "is_rep",
    "phase",
    "selected",
]


def sha12(seq: str) -> str:
    return hashlib.sha256(seq.encode()).hexdigest()[:12]


def families_of(design_id: str, origin: str) -> list[str]:
    text = f"{design_id} {origin}".lower()
    tags: list[str] = []
    if "c03v" in text:
        tags.append("C03V")
    if "dr3" in text:
        tags.append("DR3 DE-loop")
    if "floor" in text:
        tags.append("floor")
    # "trimer" contains the letters rim; require a rim token.
    if re.search(r"(?<![a-z])rim(?:10)?(?![a-z])", text):
        tags.append("rim10")
    if "boltz2" in text or "mosaic_boltz2" in text:
        tags.append("mosaic_boltz2")
    if "rfd3_176122" in text:
        tags.append("rfd3_176122")
    if "rfd3" in text:
        tags.append("rfd3")
    if "bindcraft" in text or design_id.lower().startswith("tl1a_trimer_"):
        tags.append("bindcraft")
    return tags


def novelty_hit(seq: str, known: list[tuple[str, str]]) -> tuple[float, float]:
    best_id = 0.0
    best_cov = 0.0
    for _ref_id, ref_seq in known:
        ident, cov = global_alignment_stats(seq, ref_seq)
        if cov + 1e-12 >= MIN_COV and ident > best_id:
            best_id, best_cov = ident, cov
    return best_id, best_cov


def find_cif(design_id: str, dirs: tuple[Path, ...]) -> Path | None:
    name = f"{design_id}.cif"
    for folder in dirs:
        path = folder / name
        if path.is_file():
            return path
    return None


def _heavy(chain) -> np.ndarray:
    pts = []
    for res in chain:
        for atom in res:
            if atom.element.name != "H":
                pts.append([atom.pos.x, atom.pos.y, atom.pos.z])
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def _ca_uniprot(chain) -> dict[int, np.ndarray]:
    out = {}
    i = 0
    for res in chain:
        if res.name not in AA3:
            continue
        atom = res.find_atom("CA", "\0")
        if atom is None:
            continue
        out[72 + i] = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=np.float64)
        i += 1
    return out


def _common(ca_u: dict[int, np.ndarray], xtal_chain) -> tuple[np.ndarray, np.ndarray]:
    pred, xtal = [], []
    for uni, xyz in ca_u.items():
        if uni in xtal_chain["ca_u"]:
            pred.append(xyz)
            xtal.append(xtal_chain["ca_u"][uni])
    return np.asarray(pred, dtype=np.float64), np.asarray(xtal, dtype=np.float64)


def c3_geometry(cif_path: Path, crystal) -> dict:
    import gemmi

    st = gemmi.read_structure(str(cif_path))
    wt = []
    binders = []
    for chain in st[0]:
        seq = "".join(AA3[res.name] for res in chain if res.name in AA3)
        if seq.startswith("LKGQ") and len(seq) == CHAIN_LEN:
            wt.append(chain)
        elif _heavy(chain).size:
            binders.append(chain)
    note = ""
    if len(wt) != 3 or len(binders) != 1:
        return {
            "ok": False,
            "reason": f"chains wt={len(wt)} binder={len(binders)}",
        }
    binder_h = _heavy(binders[0])
    ca_cache = {chain.name: _ca_uniprot(chain) for chain in wt}
    approaches = []
    for chain in wt:
        approaches.append((min_dist(binder_h, _heavy(chain)), chain.name, chain))
    approaches.sort(key=lambda item: (item[0], item[1]))
    contacted = {approaches[0][1], approaches[1][1]}
    third = approaches[2][2]
    pred_third = min_dist(binder_h, _heavy(third))
    trials = []
    for perm in permutations(wt):
        mobile_parts = []
        target_parts = []
        short = False
        for chain, xtal_name in zip(perm, ("A", "B", "C")):
            pred_pts, xtal_pts = _common(ca_cache[chain.name], crystal[xtal_name])
            if pred_pts.shape[0] < 50:
                short = True
                break
            mobile_parts.append(pred_pts)
            target_parts.append(xtal_pts)
        if short:
            continue
        mobile = np.concatenate(mobile_parts, axis=0)
        target = np.concatenate(target_parts, axis=0)
        apply = kabsch_apply(mobile, target)
        aligned = apply(mobile)
        rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=-1))))
        trials.append(
            {
                "perm": "".join(chain.name for chain in perm),
                "rmsd": rmsd,
                "apply": apply,
                "maps_contacted": {perm[0].name, perm[1].name} == contacted,
            }
        )
    if len(trials) != 6:
        return {"ok": False, "reason": f"perms={len(trials)}"}
    best6 = min(trials, key=lambda row: row["rmsd"])
    mapped = [row for row in trials if row["maps_contacted"]]
    mapped.sort(key=lambda row: row["rmsd"])
    chosen = mapped[0]
    moved = chosen["apply"](binder_h)
    chain_c = min_dist(moved, crystal["C"]["heavy"])
    gly_vals = []
    for chain_name in ("A", "B", "C"):
        for gly in GLYCANS:
            atoms = crystal[chain_name]["heavy_u"].get(gly)
            if atoms is not None and len(atoms):
                gly_vals.append(min_dist(moved, atoms))
    glycan = float(min(gly_vals)) if gly_vals else float("nan")
    reason = ""
    if chosen["rmsd"] >= RMSD_MAX:
        reason = "c3_rmsd"
    elif not np.isfinite(chain_c) or chain_c < CHAIN_C_MIN:
        reason = "chainC_clash"
    elif not np.isfinite(glycan) or glycan < GLYCAN_MIN:
        reason = "glycan_clash"
    if reason:
        note = reason
    return {
        "ok": reason == "",
        "reason": note,
        "c3_perm": chosen["perm"],
        "c3_rmsd": round(float(chosen["rmsd"]), 3),
        "c3_rmsd_best6": round(float(best6["rmsd"]), 3),
        "c3_contact_pair": "".join(sorted(contacted)),
        "chain_C_min_A": None if not np.isfinite(chain_c) else round(float(chain_c), 2),
        "pred_third_min_A": None if not np.isfinite(pred_third) else round(float(pred_third), 2),
        "glycan_min_A": None if not np.isfinite(glycan) else round(float(glycan), 2),
    }


def load_rows() -> list[dict]:
    rows = []
    for source, path, dirs in SOURCES:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("status") != "ok":
                    continue
                seq = "".join((row.get("sequence") or "").split()).upper()
                try:
                    ipsae = float(row["trimer_ipsae_max"])
                except (TypeError, ValueError):
                    continue
                try:
                    iptm = float(row.get("trimer_iptm") or "nan")
                except ValueError:
                    iptm = float("nan")
                design_id = row["design_id"]
                origin = row.get("origin") or ""
                rows.append(
                    {
                        "design_id": design_id,
                        "origin": origin,
                        "source": source,
                        "sequence": seq,
                        "length": len(seq),
                        "n_cys": seq.count("C"),
                        "trimer_ipsae_max": ipsae,
                        "trimer_iptm": iptm,
                        "trimer_plddt_binder": row.get("trimer_plddt_binder") or "",
                        "families": families_of(design_id, origin),
                        "cif_dirs": dirs,
                        "seq_sha256_12": sha12(seq),
                    }
                )
    return rows


def pairwise_ident(a: str, b: str, cache: dict[tuple[str, str], float]) -> float:
    if a == b:
        return 1.0
    key = (a, b) if a <= b else (b, a)
    hit = cache.get(key)
    if hit is None:
        hit, _cov = global_alignment_stats(a, b)
        cache[key] = hit
    return hit


def main() -> None:
    known = read_fasta(TRACK / "literature" / "known_binders_novelty_db.fasta")
    known.extend(read_fasta(TRACK / "data" / "pdbs" / "tl1a_official_wt.fasta"))
    if len(known) < 2:
        raise SystemExit(f"novelty references incomplete: {len(known)}")
    crystal = load_crystal()
    raw = load_rows()
    print(f"[select] scored_ok={len(raw)} novelty_refs={len(known)}", flush=True)

    basic = []
    reject = {"cys": 0, "length": 0, "aa": 0, "novelty": 0}
    for row in raw:
        seq = row["sequence"]
        if row["n_cys"] != 0:
            reject["cys"] += 1
            continue
        if not (MIN_LEN <= row["length"] <= MAX_LEN):
            reject["length"] += 1
            continue
        if not seq or set(seq) - STANDARD:
            reject["aa"] += 1
            continue
        ident, cov = novelty_hit(seq, known)
        row["novelty_ident"] = round(ident, 4)
        row["novelty_cov"] = round(cov, 4)
        if ident > MAX_NOVELTY:
            reject["novelty"] += 1
            continue
        basic.append(row)
    print(f"[select] pass_basic={len(basic)} reject={reject}", flush=True)

    basic.sort(key=lambda row: (-row["trimer_ipsae_max"], -row["trimer_iptm"], row["design_id"]))
    dedup = []
    seen_seq = set()
    seen_id = set()
    n_dup_seq = 0
    n_dup_id = 0
    for row in basic:
        if row["design_id"] in seen_id:
            n_dup_id += 1
            continue
        if row["sequence"] in seen_seq:
            n_dup_seq += 1
            continue
        seen_id.add(row["design_id"])
        seen_seq.add(row["sequence"])
        cif = find_cif(row["design_id"], row["cif_dirs"])
        if cif is None:
            raise SystemExit(f"missing cif for {row['design_id']}")
        row["cif"] = str(cif)
        dedup.append(row)
    print(f"[select] unique={len(dedup)} dup_id={n_dup_id} dup_seq={n_dup_seq}", flush=True)

    clean = []
    geo_reject: dict[str, int] = {}
    for index, row in enumerate(dedup, 1):
        geo = c3_geometry(Path(row["cif"]), crystal)
        row.update(geo)
        if geo["ok"]:
            clean.append(row)
        else:
            geo_reject[geo["reason"]] = geo_reject.get(geo["reason"], 0) + 1
        if index % 40 == 0 or index == len(dedup):
            print(f"[select] geometry {index}/{len(dedup)} clean={len(clean)}", flush=True)
    print(f"[select] geometry_clean={len(clean)} reject={geo_reject}", flush=True)

    clean.sort(key=lambda row: (-row["trimer_ipsae_max"], -row["trimer_iptm"], row["design_id"]))
    ident_cache: dict[tuple[str, str], float] = {}
    reps: list[dict] = []
    clusters: list[list[dict]] = []
    for row in clean:
        placed = False
        for cluster_i, rep in enumerate(reps):
            ident = pairwise_ident(row["sequence"], rep["sequence"], ident_cache)
            if ident >= CLUSTER_IDENT:
                clusters[cluster_i].append(row)
                row["cluster_id"] = cluster_i
                row["is_rep"] = 0
                placed = True
                break
        if placed:
            continue
        row["cluster_id"] = len(reps)
        row["is_rep"] = 1
        reps.append(row)
        clusters.append([row])
    for cluster_i, members in enumerate(clusters):
        for member in members:
            member["cluster_size"] = len(members)
    print(f"[select] clusters={len(reps)} alignments={len(ident_cache)}", flush=True)

    selected: list[dict] = []
    selected_ids: set[str] = set()

    def add(row: dict, phase: str) -> bool:
        if row["design_id"] in selected_ids or len(selected) >= PANEL_MAX:
            return False
        row["phase"] = phase
        row["selected"] = 1
        selected.append(row)
        selected_ids.add(row["design_id"])
        return True

    for rep in reps:
        if rep["trimer_ipsae_max"] >= HIGH_IPSAE:
            add(rep, "ipsae>=0.50")
    print(f"[select] high_ipsae_reps={len(selected)}", flush=True)

    for fam in REQUIRED:
        if any(fam in row["families"] for row in selected):
            continue
        cand = next((rep for rep in reps if fam in rep["families"] and rep["design_id"] not in selected_ids), None)
        if cand is None:
            best_member = next((row for row in clean if fam in row["families"]), None)
            if best_member is None:
                print(f"[select] MISSING family={fam} no geometry-clean design", flush=True)
            else:
                nearest = max(
                    (pairwise_ident(best_member["sequence"], rep["sequence"], ident_cache) for rep in reps),
                    default=0.0,
                )
                print(
                    f"[select] MISSING family={fam} absorbed ident_to_rep={nearest:.3f} "
                    f"ipsae={best_member['trimer_ipsae_max']:.4f}",
                    flush=True,
                )
            continue
        add(cand, f"ensure:{fam}")

    for rep in reps:
        if len(selected) >= PANEL_MAX:
            break
        if rep["design_id"] in selected_ids:
            continue
        if any(tag in rep["families"] for tag in FILL_TAGS):
            add(rep, "fill")

    for row in clean:
        row.setdefault("phase", "")
        row.setdefault("selected", 0)

    print(f"[select] panel={len(selected)}", flush=True)
    covered = {fam: 0 for fam in REQUIRED}
    for row in selected:
        for fam in row["families"]:
            if fam in covered:
                covered[fam] += 1
    print("[select] family_counts " + " ".join(f"{fam}={n}" for fam, n in covered.items()), flush=True)
    for row in selected:
        print(
            f"[select] KEEP {row['design_id']} origin={row['origin']} source={row['source']} "
            f"L={row['length']} ipsae={row['trimer_ipsae_max']:.4f} iptm={row['trimer_iptm']:.4f} "
            f"c3={row['c3_rmsd']:.3f} perm={row['c3_perm']} best6={row['c3_rmsd_best6']:.3f} "
            f"chainC={row['chain_C_min_A']} glycan={row['glycan_min_A']} "
            f"cluster={row['cluster_id']} n={row['cluster_size']} phase={row['phase']} "
            f"fam={','.join(row['families'])}",
            flush=True,
        )

    OUT.mkdir(parents=True, exist_ok=True)
    fasta_path = OUT / "input_top_clusters.fasta"
    with fasta_path.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(f">{row['design_id']} origin={row['origin']}\n")
            seq = row["sequence"]
            for i in range(0, len(seq), 80):
                handle.write(seq[i : i + 80] + "\n")

    manifest_path = OUT / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        ordered = selected + [row for row in clean if row["design_id"] not in selected_ids]
        for row in ordered:
            writer.writerow(
                {
                    "design_id": row["design_id"],
                    "origin": row["origin"],
                    "source": row["source"],
                    "families": ",".join(row["families"]),
                    "length": row["length"],
                    "n_cys": row["n_cys"],
                    "trimer_ipsae_max": f"{row['trimer_ipsae_max']:.4f}",
                    "trimer_iptm": "" if row["trimer_iptm"] != row["trimer_iptm"] else f"{row['trimer_iptm']:.4f}",
                    "trimer_plddt_binder": row["trimer_plddt_binder"],
                    "novelty_ident": row["novelty_ident"],
                    "novelty_cov": row["novelty_cov"],
                    "seq_sha256_12": row["seq_sha256_12"],
                    "cif": row["cif"],
                    "c3_perm": row.get("c3_perm", ""),
                    "c3_rmsd": row.get("c3_rmsd", ""),
                    "c3_rmsd_best6": row.get("c3_rmsd_best6", ""),
                    "c3_contact_pair": row.get("c3_contact_pair", ""),
                    "chain_C_min_A": row.get("chain_C_min_A", ""),
                    "pred_third_min_A": row.get("pred_third_min_A", ""),
                    "glycan_min_A": row.get("glycan_min_A", ""),
                    "cluster_id": row.get("cluster_id", ""),
                    "cluster_size": row.get("cluster_size", ""),
                    "is_rep": row.get("is_rep", ""),
                    "phase": row.get("phase", ""),
                    "selected": row.get("selected", 0),
                }
            )

    smoke_id = "boltz2_floor_L84_b001_r0_mpnn7"
    copied = False
    if smoke_id in selected_ids and (SMOKE / "best_model.cif").is_file() and (SMOKE / "metrics.json").is_file():
        rec = json.loads((SMOKE / "metrics.json").read_text(encoding="utf-8"))
        settings_ok = (
            int(rec.get("num_trunk_recycles", -1)) == 3
            and int(rec.get("num_diffn_timesteps", -1)) == 150
            and int(rec.get("num_diffn_samples", -1)) == 1
            and bool(rec.get("used_msa"))
            and rec.get("status") == "ok"
            and rec.get("target_mode") == "trimer"
        )
        seq_ok = sha12(rec.get("sequence") or "") == next(
            row["seq_sha256_12"] for row in selected if row["design_id"] == smoke_id
        )
        print(f"[select] smoke settings_ok={settings_ok} seq_match={seq_ok}", flush=True)
        if settings_ok and seq_ok:
            dest = OUT / smoke_id
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(SMOKE, dest)
            rec["best_cif"] = str(dest / "best_model.cif")
            rec["best_pdb"] = str(dest / "best_model.pdb")
            (dest / "metrics.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            copied = True
    summary = {
        "scored_ok": len(raw),
        "pass_basic": len(basic),
        "unique": len(dedup),
        "geometry_clean": len(clean),
        "geometry_reject": geo_reject,
        "n_clusters": len(reps),
        "n_selected": len(selected),
        "family_counts": covered,
        "smoke_copied": copied,
        "fasta": str(fasta_path),
        "manifest": str(manifest_path),
    }
    (OUT / "selection_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[select] wrote panel={len(selected)} clusters={len(reps)} "
        f"smoke_copied={copied} fasta={fasta_path.name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
