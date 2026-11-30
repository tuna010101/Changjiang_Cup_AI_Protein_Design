#!/usr/bin/env python3
"""Deduplicate Track 5 Wave-1 binders and apply the hard sequence filter.

Sources, in canonical-ID priority order:
  pxdesign_web, rfd3_176122, mosaic_boltz2, bindcraft_trimer, bindcraft dimer.

Hard gates: 40-100 aa, 0 Cys, standard amino acids, and max identity <= 70%
at coverage >= 80% versus the TL1A novelty FASTA plus official WT.
Chain-C clashers are dropped only when a finished full-trimer ESMFold2 run
already showed that clash (or a colab_a100_floor design scored ipSAE 0.0).
Unscored 0-Cys sequences stay in the pool.

Stdout never prints raw sequences.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
GEN = TRACK / "runs" / "01_generation"
OUT_DIR = TRACK / "runs" / "02_esmfold2_official"
sys.path.insert(0, str(ROOT / "scripts"))

from check_novelty import global_alignment_stats, read_fasta  # noqa: E402
from ipsae_utils import compute_sequence_developability  # noqa: E402

STANDARD = set("ACDEFGHIKLMNPQRSTVWY")
MIN_LEN = 40
MAX_LEN = 100
MAX_IDENTITY = 0.70
MIN_COVERAGE = 0.80

PRIORITY = {
    "pxdesign_web": 0,
    "rfd3_176122": 1,
    "mosaic_boltz2": 2,
    "bindcraft_trimer": 3,
    "bindcraft": 4,
}

CSV_FIELDS = [
    "design_id",
    "origin",
    "sources",
    "source_ids",
    "n_sources",
    "length",
    "n_cys",
    "sequence",
    "af2_iptm",
    "ptx_iptm",
    "af2_ig_easy_success",
    "max_identity_pct_cov80",
    "matched_coverage",
    "closest_known",
    "n_NG",
    "n_DG",
    "n_DS",
    "n_NS",
    "n_NxST",
    "net_charge",
    "gravy",
    "pass_length",
    "pass_cys",
    "pass_novelty",
    "pass_hard",
    "group_index",
]


def read_table(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def clean_seq(text: str) -> str:
    return "".join(str(text).split()).upper()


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


def as_float(value, default: float = -1.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def as_int(value) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def add_record(bucket: list[dict], design_id: str, seq: str, origin: str, **extra) -> None:
    design_id = design_id.strip().split()[0].replace("/", "_")
    seq = clean_seq(seq)
    if not design_id or not seq:
        return
    bucket.append({
        "design_id": design_id,
        "sequence": seq,
        "origin": origin,
        "priority": PRIORITY[origin],
        "metric": float(extra.get("metric") or 0.0),
        "af2_iptm": extra.get("af2_iptm", ""),
        "ptx_iptm": extra.get("ptx_iptm", ""),
        "af2_ig_easy_success": extra.get("af2_ig_easy_success", ""),
        "group_index": int(extra.get("group_index") or 0),
    })


def load_pxdesign(bucket: list[dict]) -> dict:
    summary = read_table(GEN / "pxdesign_web" / "harvested_summary.csv")
    by_key = {}
    by_seq = {}
    for row in summary:
        seq = clean_seq(row.get("sequence", ""))
        meta = {
            "task_name": row.get("task_name", ""),
            "rank": row.get("rank", ""),
            "af2_iptm": row.get("af2_iptm", ""),
            "ptx_iptm": row.get("ptx_iptm", ""),
            "af2_ig_easy_success": row.get("af2_ig_easy_success", ""),
            "sequence": seq,
        }
        by_key[(meta["task_name"], str(meta["rank"]))] = meta
        by_seq[seq] = meta
    fasta = read_fasta(GEN / "pxdesign_web" / "harvested_designs.fasta")
    joined = 0
    unjoined = []
    for index, (header, seq) in enumerate(fasta):
        parts = header.split("|")
        task = parts[0]
        rank = ""
        for part in parts:
            if part.startswith("rank"):
                rank = part.replace("rank", "")
                break
        meta = by_key.get((task, rank))
        if meta is None or meta["sequence"] != seq:
            meta = by_seq.get(seq)
        if meta is None:
            unjoined.append(f"{task}_rank{rank or index + 1}")
            design_id = f"{task}_rank{rank or index + 1}"
            add_record(bucket, design_id, seq, "pxdesign_web", group_index=index)
            continue
        joined += 1
        design_id = f"{meta['task_name']}_rank{meta['rank']}"
        add_record(
            bucket,
            design_id,
            seq,
            "pxdesign_web",
            metric=as_float(meta.get("af2_iptm")),
            af2_iptm=meta.get("af2_iptm", ""),
            ptx_iptm=meta.get("ptx_iptm", ""),
            af2_ig_easy_success=meta.get("af2_ig_easy_success", ""),
            group_index=index,
        )
    return {"n_fasta": len(fasta), "n_summary": len(summary), "joined": joined, "unjoined": unjoined}


def load_rfd3(bucket: list[dict]) -> int:
    items = read_fasta(GEN / "asterfire" / "rfd3_176122" / "rfd3_176122_mpnn_0cys.fasta")
    for index, (header, seq) in enumerate(items):
        token = header.split("|")[0]
        add_record(bucket, f"rfd3_176122_{token}", seq, "rfd3_176122", group_index=index)
    return len(items)


def load_bindcraft_trimer(bucket: list[dict]) -> dict:
    n_fasta = 0
    seq_dir = GEN / "bindcraft_trimer" / "MPNN" / "Sequences"
    if seq_dir.is_dir():
        for path in sorted(seq_dir.glob("*.fasta")):
            for header, seq in read_fasta(path):
                add_record(bucket, header.split("|")[0], seq, "bindcraft_trimer", group_index=n_fasta)
                n_fasta += 1
    n_final = 0
    for row in read_table(GEN / "bindcraft_trimer" / "final_design_stats.csv"):
        design_id = (row.get("Design") or "").strip()
        seq = row.get("Sequence") or ""
        if not design_id or not clean_seq(seq):
            continue
        n_final += 1
        add_record(
            bucket,
            design_id,
            seq,
            "bindcraft_trimer",
            metric=as_float(row.get("Average_i_pTM"), 0.0) + 1.0,
            group_index=1000 + n_final,
        )
    return {"n_fasta": n_fasta, "n_final": n_final}


def load_mosaic(bucket: list[dict]) -> int:
    items = read_fasta(GEN / "mosaic_boltz2" / "designs.fasta")
    for index, (header, seq) in enumerate(items):
        add_record(bucket, header.split("|")[0], seq, "mosaic_boltz2", group_index=index)
    return len(items)


def load_bindcraft_dimer(bucket: list[dict]) -> int:
    n = 0
    for path in sorted((GEN / "bindcraft").glob("*.fasta")):
        for header, seq in read_fasta(path):
            add_record(bucket, header.split("|")[0], seq, "bindcraft", group_index=n)
            n += 1
    return n


def failed_trimer_sequences() -> tuple[set[str], list[str]]:
    """Sequences already shown to fail the full trimer, keyed privately."""
    blocked: set[str] = set()
    ids: list[str] = []
    paths = [
        OUT_DIR / "esmfold2_trimer_pilot.csv",
        OUT_DIR / "esmfold2_trimer_bindcraft.csv",
    ]
    for path in paths:
        for row in read_table(path):
            origin = row.get("origin") or ""
            design_id = row.get("design_id") or ""
            if origin.startswith("bindcraft_trimer") or design_id.startswith("tl1a_trimer_"):
                continue
            ipsae = as_float(row.get("trimer_ipsae_max"), default=float("nan"))
            pred_clash = as_int(row.get("n_pred_chainC_clash_2p2"))
            xtal_clash = as_int(row.get("n_crystal_chainC_clash_2p2"))
            colab_zero = design_id.startswith("colab_a100_floor") and ipsae == 0.0
            clash = pred_clash > 0 or xtal_clash > 0
            if not colab_zero and not clash:
                continue
            seq = clean_seq(row.get("sequence", ""))
            if not seq:
                continue
            blocked.add(seq)
            ids.append(design_id)
    return blocked, ids


def novelty_hit(seq: str, known: list[tuple[str, str]]) -> tuple[float, float, str]:
    best_id = 0.0
    best_cov = 0.0
    best_ref = ""
    for ref_id, ref_seq in known:
        ident, cov = global_alignment_stats(seq, ref_seq)
        if cov + 1e-12 >= MIN_COVERAGE and ident > best_id:
            best_id, best_cov, best_ref = ident, cov, ref_id
    return best_id, best_cov, best_ref


def load_known() -> list[tuple[str, str]]:
    known = read_fasta(TRACK / "literature" / "known_binders_novelty_db.fasta")
    known.extend(read_fasta(TRACK / "data" / "pdbs" / "tl1a_official_wt.fasta"))
    if len(known) < 2:
        raise SystemExit(f"novelty references incomplete: {len(known)}")
    return known


def dedup(records: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for rec in records:
        groups.setdefault(rec["sequence"], []).append(rec)
    merged = []
    for seq, group in groups.items():
        group.sort(key=lambda rec: (rec["priority"], -rec["metric"], rec["group_index"], rec["design_id"]))
        best = group[0]
        origins = []
        source_ids = []
        for rec in group:
            if rec["origin"] not in origins:
                origins.append(rec["origin"])
            if rec["design_id"] not in source_ids:
                source_ids.append(rec["design_id"])
        merged.append({
            **best,
            "sequence": seq,
            "sources": ",".join(origins),
            "source_ids": ",".join(source_ids),
            "n_sources": len(origins),
        })
    return merged


def annotate(rec: dict, known: list[tuple[str, str]], blocked: set[str]) -> tuple[dict, str]:
    seq = rec["sequence"]
    length = len(seq)
    n_cys = seq.count("C")
    standard = bool(seq) and set(seq) <= STANDARD
    ident, cov, closest = novelty_hit(seq, known)
    dev = compute_sequence_developability(seq)
    motifs = motif_counts(seq)
    pass_length = standard and MIN_LEN <= length <= MAX_LEN
    pass_cys = n_cys == 0
    pass_novelty = ident <= MAX_IDENTITY
    reason = ""
    if seq in blocked:
        reason = "trimer_chainC_or_colab0"
    elif not standard:
        reason = "nonstandard_aa"
    elif not pass_length:
        reason = "length"
    elif not pass_cys:
        reason = "cys"
    elif not pass_novelty:
        reason = "novelty"
    row = {
        "design_id": rec["design_id"],
        "origin": rec["origin"],
        "sources": rec["sources"],
        "source_ids": rec["source_ids"],
        "n_sources": rec["n_sources"],
        "length": length,
        "n_cys": n_cys,
        "sequence": seq,
        "af2_iptm": rec.get("af2_iptm", ""),
        "ptx_iptm": rec.get("ptx_iptm", ""),
        "af2_ig_easy_success": rec.get("af2_ig_easy_success", ""),
        "max_identity_pct_cov80": round(100.0 * ident, 2),
        "matched_coverage": round(cov, 4),
        "closest_known": closest,
        "n_NG": motifs["n_NG"],
        "n_DG": motifs["n_DG"],
        "n_DS": motifs["n_DS"],
        "n_NS": motifs["n_NS"],
        "n_NxST": motifs["n_NxST"],
        "net_charge": dev["net_charge_pH74"],
        "gravy": dev["gravy"],
        "pass_length": int(pass_length),
        "pass_cys": int(pass_cys),
        "pass_novelty": int(pass_novelty),
        "pass_hard": int(reason == ""),
        "group_index": rec["group_index"],
    }
    return row, reason


def write_fasta(path: Path, rows: list[dict]) -> None:
    lines = []
    for row in rows:
        lines.append(
            f">{row['design_id']} origin={row['origin']} sources={row['sources']} L={row['length']}"
        )
        seq = row["sequence"]
        for i in range(0, len(seq), 60):
            lines.append(seq[i:i + 60])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    records: list[dict] = []
    px = load_pxdesign(records)
    n_rfd = load_rfd3(records)
    bc_trimer = load_bindcraft_trimer(records)
    n_mosaic = load_mosaic(records)
    n_dimer = load_bindcraft_dimer(records)
    blocked, blocked_ids = failed_trimer_sequences()
    known = load_known()
    unique = dedup(records)

    passed = []
    rejects: dict[str, list[str]] = {}
    ident_max = 0.0
    for rec in unique:
        row, reason = annotate(rec, known, blocked)
        ident_max = max(ident_max, float(row["max_identity_pct_cov80"]))
        if reason:
            rejects.setdefault(reason, []).append(row["design_id"])
            continue
        passed.append(row)

    passed.sort(key=lambda row: (PRIORITY.get(row["origin"], 9), int(row["group_index"]), row["design_id"]))
    for index, row in enumerate(passed):
        row["group_index"] = index

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUT_DIR / "master_pool_wave1.csv"
    fasta_path = OUT_DIR / "master_pool_wave1.fasta"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(passed)
    write_fasta(fasta_path, passed)

    by_origin: dict[str, int] = {}
    for row in passed:
        by_origin[row["origin"]] = by_origin.get(row["origin"], 0) + 1
    summary = {
        "collected": {
            "pxdesign_fasta": px["n_fasta"],
            "pxdesign_summary": px["n_summary"],
            "pxdesign_joined": px["joined"],
            "pxdesign_unjoined": px["unjoined"],
            "rfd3_176122": n_rfd,
            "bindcraft_trimer_fasta": bc_trimer["n_fasta"],
            "bindcraft_trimer_final": bc_trimer["n_final"],
            "mosaic_boltz2": n_mosaic,
            "bindcraft_dimer_fasta": n_dimer,
            "records_before_dedup": len(records),
            "unique_sequences": len(unique),
        },
        "excluded_trimer_fail_ids": blocked_ids,
        "rejects": {key: values for key, values in sorted(rejects.items())},
        "reject_counts": {key: len(values) for key, values in sorted(rejects.items())},
        "passed": len(passed),
        "passed_by_origin": by_origin,
        "novelty_db_n": len(known),
        "max_identity_pct_cov80_among_unique": round(ident_max, 2),
        "identity_gate_pct": 70,
        "coverage_gate": 0.80,
        "csv": str(csv_path),
        "fasta": str(fasta_path),
    }
    summary_path = OUT_DIR / "master_pool_wave1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        "[pool] collected "
        f"px={px['n_fasta']} joined={px['joined']} unjoined={len(px['unjoined'])} "
        f"rfd3={n_rfd} bc_trimer_fasta={bc_trimer['n_fasta']} bc_trimer_final={bc_trimer['n_final']} "
        f"mosaic={n_mosaic} bc_dimer={n_dimer} raw={len(records)} unique={len(unique)}",
        flush=True,
    )
    print(
        "[pool] excluded_trimer_fail=" + ",".join(blocked_ids),
        flush=True,
    )
    print(
        "[pool] rejects " + " ".join(f"{key}={len(values)}" for key, values in sorted(rejects.items())),
        flush=True,
    )
    print(
        "[pool] pass=" + str(len(passed)) + " "
        + " ".join(f"{key}={value}" for key, value in sorted(by_origin.items()))
        + f" max_id_pct_cov80={ident_max:.2f} known={len(known)}",
        flush=True,
    )
    print(f"[pool] wrote {csv_path} {fasta_path}", flush=True)


if __name__ == "__main__":
    main()
