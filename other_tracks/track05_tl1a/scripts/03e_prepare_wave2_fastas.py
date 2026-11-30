#!/usr/bin/env python3
"""Prepare Track 5 Wave-2 FASTAs for remote full-trimer ESMFold2.

PXDesign Batch 2 comes from orig_designed/rank_*.cif (binder chain C0),
joined to summary.csv for ptx_iptm / af2_iptm. Hard gates match
06_build_trimer_master_pool.py: 40-100 aa, 0 Cys, standard amino acids,
and identity <= 70% among alignments with coverage >= 80% versus
known_binders_novelty_db.fasta plus tl1a_official_wt.fasta.

Sequences already present in the Wave-1 local or remote ESMFold2 CSVs
are dropped. Stdout prints counts and design ids only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
PX = TRACK / "runs" / "01_generation" / "pxdesign_web"
OUT = TRACK / "runs" / "02_esmfold2_official" / "remote_wave2"
RFD3 = (
    TRACK
    / "runs/01_generation/asterfire/rfd3_176271/rfd3_176271_mpnn_0cys.fasta"
)
sys.path.insert(0, str(ROOT / "scripts"))

from check_novelty import global_alignment_stats, read_fasta  # noqa: E402

STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN = 40
MAX_LEN = 100
MAX_IDENTITY = 0.70
MIN_COVERAGE = 0.80
AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
BATCH2_JOBS = (
    "tl1a_tri_px1_floor_L92",
    "tl1a_tri_px2_dr3de_L76",
    "tl1a_tri_px3_rim10_L74",
    "tl1a_tri_px4_c03v_L78",
)
SCORED_CSVS = (
    TRACK / "runs/02_esmfold2_official/esmfold2_trimer_wave1.csv",
    TRACK / "runs/02_esmfold2_official/remote_wave1/esmfold2_trimer_remote_wave1.csv",
)


def sha(seq: str) -> str:
    return hashlib.sha256(seq.encode()).hexdigest()[:16]


def novelty_hit(seq: str, known: list[tuple[str, str]]) -> tuple[float, float, str]:
    best_id = 0.0
    best_cov = 0.0
    best_ref = ""
    for ref_id, ref_seq in known:
        ident, cov = global_alignment_stats(seq, ref_seq)
        if cov + 1e-12 >= MIN_COVERAGE and ident > best_id:
            best_id, best_cov, best_ref = ident, cov, ref_id
    return best_id, best_cov, best_ref


def cif_entity_seqs(path: Path) -> dict[str, str]:
    """Return {strand_id: sequence} from mmCIF entity_poly and entity_poly_seq."""
    lines = [raw.strip() for raw in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    strand_by_entity: dict[str, str] = {}
    seqs: dict[str, list[str]] = {}
    i = 0
    while i < len(lines):
        if lines[i] != "loop_":
            i += 1
            continue
        i += 1
        headers: list[str] = []
        while i < len(lines) and lines[i].startswith("_"):
            headers.append(lines[i].split(".", 1)[-1])
            i += 1
        kind = ""
        if headers[:2] == ["entity_id", "pdbx_strand_id"]:
            kind = "strand"
        elif headers[:4] == ["entity_id", "hetero", "mon_id", "num"]:
            kind = "seq"
        while i < len(lines) and lines[i] and not lines[i].startswith("#") and not lines[i].startswith("loop_") and not lines[i].startswith("_"):
            parts = lines[i].split()
            if kind == "strand" and len(parts) >= 2 and parts[0].isdigit():
                strand_by_entity[parts[0]] = parts[1]
            elif kind == "seq" and len(parts) >= 4 and parts[0].isdigit():
                mon = parts[2]
                if mon not in AA3:
                    raise SystemExit(f"nonstandard monomer {mon} in {path.name}")
                seqs.setdefault(parts[0], []).append(AA3[mon])
            i += 1
    if not seqs:
        raise SystemExit(f"no polymer sequence in {path}")
    return {
        strand_by_entity.get(entity, f"entity{entity}"): "".join(residues)
        for entity, residues in seqs.items()
    }


def load_summary(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    rows = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rank = str(row.get("rank") or "").strip()
            if rank:
                rows[rank] = row
    return rows


def scored_sequences() -> set[str]:
    found: set[str] = set()
    for path in SCORED_CSVS:
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                seq = "".join((row.get("sequence") or "").split()).upper()
                if seq:
                    found.add(seq)
    return found


def collect_px(known: list[tuple[str, str]], already: set[str]) -> tuple[list[dict], dict]:
    stats = {
        "c03v_extracted": False,
        "jobs": {},
        "raw_cif": 0,
        "cif_summary_mismatch": 0,
        "drop": {
            "nonstandard": 0,
            "length": 0,
            "cys": 0,
            "novelty": 0,
            "already_scored": 0,
            "duplicate": 0,
        },
        "pass": 0,
    }
    passed: list[dict] = []
    seen_seq: set[str] = set()
    for job in BATCH2_JOBS:
        hits = sorted(PX.glob(f"acc*/design_outputs/{job}"))
        job_stat = {"dirs": len(hits), "cif": 0, "summary_rows": 0, "pass": 0}
        if job == "tl1a_tri_px4_c03v_L78" and hits:
            stats["c03v_extracted"] = True
        for job_dir in hits:
            summary = load_summary(job_dir / "summary.csv")
            job_stat["summary_rows"] += len(summary)
            cif_dir = job_dir / "orig_designed"
            cifs = sorted(cif_dir.glob("rank_*.cif"), key=lambda p: int(p.stem.split("_")[-1]))
            job_stat["cif"] += len(cifs)
            seen_ranks = set()
            for cif in cifs:
                rank = cif.stem.split("_")[-1]
                seen_ranks.add(rank)
                chains = cif_entity_seqs(cif)
                if "C0" not in chains:
                    raise SystemExit(f"{cif} has no binder chain C0; chains={sorted(chains)}")
                seq = chains["C0"]
                meta = summary.get(rank, {})
                summary_seq = "".join((meta.get("sequence") or "").split()).upper()
                if summary_seq and summary_seq != seq:
                    stats["cif_summary_mismatch"] += 1
                rec = {
                    "design_id": f"{job}_rank{rank}",
                    "sequence": seq,
                    "origin": "pxdesign_batch2",
                    "task_name": job,
                    "rank": int(rank),
                    "length": len(seq),
                    "n_cys": seq.count("C"),
                    "ptx_iptm": meta.get("ptx_iptm", ""),
                    "af2_iptm": meta.get("af2_iptm", ""),
                    "af2_ig_easy_success": meta.get("AF2-IG-easy-success", ""),
                    "source_cif": str(cif.relative_to(TRACK)),
                }
                reason = gate(rec, known, already, seen_seq)
                rec["filter"] = reason or "pass"
                if reason:
                    stats["drop"][reason] += 1
                else:
                    seen_seq.add(seq)
                    passed.append(rec)
                    job_stat["pass"] += 1
                stats["raw_cif"] += 1
            for rank, meta in summary.items():
                if rank in seen_ranks:
                    continue
                seq = "".join((meta.get("sequence") or "").split()).upper()
                rec = {
                    "design_id": f"{job}_rank{rank}",
                    "sequence": seq,
                    "origin": "pxdesign_batch2",
                    "task_name": job,
                    "rank": int(rank),
                    "length": len(seq),
                    "n_cys": seq.count("C"),
                    "ptx_iptm": meta.get("ptx_iptm", ""),
                    "af2_iptm": meta.get("af2_iptm", ""),
                    "af2_ig_easy_success": meta.get("AF2-IG-easy-success", ""),
                    "source_cif": "",
                }
                reason = gate(rec, known, already, seen_seq)
                rec["filter"] = reason or "pass"
                if reason:
                    stats["drop"][reason] += 1
                else:
                    seen_seq.add(seq)
                    passed.append(rec)
                    job_stat["pass"] += 1
                stats["raw_cif"] += 1
        stats["jobs"][job] = job_stat
    stats["pass"] = len(passed)
    return passed, stats


def gate(rec: dict, known, already: set[str], seen_seq: set[str]) -> str:
    seq = rec["sequence"]
    if not seq or any(aa not in STANDARD for aa in seq):
        return "nonstandard"
    if not (MIN_LEN <= len(seq) <= MAX_LEN):
        return "length"
    if seq.count("C") != 0:
        return "cys"
    if seq in already or seq in seen_seq:
        return "already_scored" if seq in already else "duplicate"
    ident, cov, closest = novelty_hit(seq, known)
    rec["max_identity_pct_cov80"] = round(100.0 * ident, 2)
    rec["matched_coverage"] = round(cov, 4)
    rec["closest_known"] = closest
    if ident > MAX_IDENTITY:
        return "novelty"
    return ""


def write_fasta(path: Path, rows: list[dict]) -> None:
    lines = []
    for rec in rows:
        lines.append(f">{rec['design_id']} origin={rec['origin']}")
        lines.append(rec["sequence"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_meta(path: Path, rows: list[dict]) -> None:
    fields = [
        "design_id", "origin", "task_name", "rank", "length", "n_cys",
        "ptx_iptm", "af2_iptm", "af2_ig_easy_success",
        "max_identity_pct_cov80", "matched_coverage", "closest_known",
        "seq_sha256_16", "source_cif",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rec in rows:
            writer.writerow({
                "design_id": rec["design_id"],
                "origin": rec["origin"],
                "task_name": rec.get("task_name", ""),
                "rank": rec.get("rank", ""),
                "length": rec["length"],
                "n_cys": rec["n_cys"],
                "ptx_iptm": rec.get("ptx_iptm", ""),
                "af2_iptm": rec.get("af2_iptm", ""),
                "af2_ig_easy_success": rec.get("af2_ig_easy_success", ""),
                "max_identity_pct_cov80": rec.get("max_identity_pct_cov80", ""),
                "matched_coverage": rec.get("matched_coverage", ""),
                "closest_known": rec.get("closest_known", ""),
                "seq_sha256_16": sha(rec["sequence"]),
                "source_cif": rec.get("source_cif", ""),
            })


def prepare_rfd3(already: set[str], px_seqs: set[str]) -> tuple[list[dict], dict]:
    """First 32 FASTA records, in file order. Exact overlaps are omitted."""
    items = read_fasta(RFD3)
    first = items[:32]
    stats = {
        "n_fasta": len(items),
        "window": len(first),
        "taken": 0,
        "skipped_already": 0,
        "skipped_px": 0,
        "bad": 0,
        "lengths": [],
    }
    taken = []
    for header, seq in first:
        token = header.split()[0]
        stats["lengths"].append(len(seq))
        if any(aa not in STANDARD for aa in seq) or seq.count("C") or not (MIN_LEN <= len(seq) <= MAX_LEN):
            stats["bad"] += 1
            continue
        if seq in already:
            stats["skipped_already"] += 1
            continue
        if seq in px_seqs:
            stats["skipped_px"] += 1
            continue
        taken.append({
            "design_id": f"rfd3_176271_{token}",
            "sequence": seq,
            "origin": "rfd3_176271",
            "length": len(seq),
            "n_cys": seq.count("C"),
            "rank": len(taken) + 1,
            "task_name": "rfd3_176271",
        })
    stats["taken"] = len(taken)
    if stats["bad"]:
        raise SystemExit(f"rfd3 half1 failed length/cys/alphabet: {stats}")
    if not taken:
        raise SystemExit(f"rfd3 half1 empty after dedup: {stats}")
    return taken, stats


def main() -> None:
    known = read_fasta(TRACK / "literature" / "known_binders_novelty_db.fasta")
    known.extend(read_fasta(TRACK / "data" / "pdbs" / "tl1a_official_wt.fasta"))
    if len(known) < 2:
        raise SystemExit(f"novelty references incomplete: {len(known)}")
    already = scored_sequences()
    passed, stats = collect_px(known, already)
    if not passed:
        raise SystemExit(f"no PXDesign Batch 2 sequences passed filters: {stats}")
    OUT.mkdir(parents=True, exist_ok=True)
    write_fasta(OUT / "px2_batch.fasta", passed)
    write_meta(OUT / "px2_batch_meta.csv", passed)
    rfd3_rows, rfd3_stats = prepare_rfd3(already, {rec["sequence"] for rec in passed})
    write_fasta(OUT / "rfd3_176271_half1.fasta", rfd3_rows)
    stats["scored_sequences_blocked"] = len(already)
    stats["novelty_refs"] = [ref_id for ref_id, _seq in known]
    stats["novelty_ref_lengths"] = [len(seq) for _ref, seq in known]
    stats["rfd3"] = rfd3_stats
    stats["px_ids"] = [rec["design_id"] for rec in passed]
    stats["rfd3_ids_half1"] = [rec["design_id"] for rec in rfd3_rows]
    (OUT / "wave2_prepare_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k not in {"px_ids", "rfd3_ids_half1"}}, indent=2))
    print("px_ids", " ".join(stats["px_ids"]))
    print("rfd3_half1_first", rfd3_rows[0]["design_id"])
    print("rfd3_half1_last", rfd3_rows[-1]["design_id"])


if __name__ == "__main__":
    main()
