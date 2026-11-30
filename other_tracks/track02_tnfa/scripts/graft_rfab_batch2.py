#!/usr/bin/env python3
"""Batch 2 CDR grafting of RFantibody 185472 + remaining 185246 hits onto clean VHH frameworks.

Reads all 32 designs from rfantibody_185472_vhh.fasta plus any remaining parents
in rfantibody_185246_official.csv (iptm >= 0.72) not yet grafted onto both
3eakCleanFR and vhh_lla3_kqrel_L123. Applies conservative CDR liability
scrubbing, deduplicates by scrubbed (CDR1, CDR2, CDR3), and grafts each unique
CDR set onto 3eakCleanFR, vhh_lla3_kqrel_L123, and alternating
vhh_cam1_cAb_L124 / vhh_alp6_y37_sol_L122 with tune_fr_novelty(..., max_nov=67.5)
so every output sequence satisfies cys=2, chem=0, and nov<=67.5%.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track02_tnfa"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(TRACK / "scripts"))

from check_novelty import read_fasta  # noqa: E402
from graft_rfab_clean import (  # noqa: E402
    EAK_FR1,
    EAK_FR2,
    EAK_FR3,
    EAK_FR4,
    EAK_SURFACE_MUTS,
    FW_SURFACE_MUTS,
    chem_count,
    parse_rfab_cdrs,
    scrub_cdr_conservative,
    tune_fr_novelty,
)

# Additional conservative exposed surface mutations (outside VHH hallmarks / core)
# used only when EAK_SURFACE_MUTS / FW_SURFACE_MUTS alone leave novelty > 67.5%.
EAK_SURFACE_MUTS_EXT = EAK_SURFACE_MUTS + [
    ("fr1", 2, "K"),
    ("fr1", 12, "K"),
    ("fr3", 1, "R"),
    ("fr3", 2, "T"),
    ("fr3", 3, "T"),
    ("fr3", 17, "K"),
    ("fr3", 22, "E"),
    ("fr3", 29, "D"),
    ("fr4", 2, "K"),
    ("fr4", 4, "S"),
]

FW_SURFACE_MUTS_EXT = FW_SURFACE_MUTS + [
    ("fr1", 2, "K"),
    ("fr1", 12, "K"),
    ("fr1", 13, "T"),
    ("fr1", 16, "A"),
    ("fr3", 3, "T"),
    ("fr3", 5, "R"),
    ("fr3", 17, "K"),
    ("fr3", 18, "V"),
    ("fr3", 22, "E"),
    ("fr3", 25, "T"),
    ("fr3", 29, "D"),
    ("fr3", 30, "E"),
    ("fr4", 4, "S"),
]


def short_parent_tag(prefix: str, design_id: str) -> str:
    m = re.search(r"design_(\d+)_dldesign_(\d+)", design_id)
    if m:
        return f"{prefix}_d{m.group(1)}_{m.group(2)}"
    return f"{prefix}_{design_id}"


def load_existing_grafts(fasta_path: Path) -> tuple[set[tuple[str, str]], set[str]]:
    """Return {(parent_id, fw_name)} and set of existing sequences from batch 1."""
    done_pairs: set[tuple[str, str]] = set()
    existing_seqs: set[str] = set()
    if not fasta_path.exists():
        return done_pairs, existing_seqs
    for line in fasta_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(">"):
            mp = re.search(r"\bparent=(\S+)", s)
            mf = re.search(r"\bfw=(\S+)", s)
            if mp and mf:
                done_pairs.add((mp.group(1), mf.group(1)))
        else:
            existing_seqs.add(s.upper())
    return done_pairs, existing_seqs


def main() -> None:
    fws = {fw["name"]: fw for fw in json.loads((TRACK / "data" / "vhh_frameworks.json").read_text())}
    known = read_fasta(TRACK / "literature" / "known_binders_novelty_db.fasta")

    batch1_fasta = TRACK / "runs" / "02_esmfold2_vhh" / "rfab_grafted_clean.fasta"
    done_pairs, seen_seqs = load_existing_grafts(batch1_fasta)

    candidates: list[tuple[str, str, str, str]] = []
    # 1. All 32 designs from rfantibody_185472
    fa_185472 = TRACK / "runs" / "rfantibody_185472" / "rfantibody_185472_vhh.fasta"
    for pid, seq in read_fasta(fa_185472):
        candidates.append(("rf472", pid, seq, "rfantibody_185472"))

    # 2. Remaining parents in rfantibody_185246_official.csv with iptm >= 0.72
    csv_185246 = TRACK / "runs" / "03_esmfold2_official" / "rfantibody_185246" / "rfantibody_185246_official.csv"
    with csv_185246.open(encoding="utf-8") as fh:
        rows_246 = [r for r in csv.DictReader(fh) if float(r["iptm"]) >= 0.72]
    rows_246.sort(key=lambda r: -float(r["iptm"]))
    for r in rows_246:
        pid = r["design_id"]
        if (pid, "3eakCleanFR") in done_pairs and (pid, "vhh_lla3_kqrel_L123") in done_pairs:
            continue
        candidates.append(("rf185", pid, r["sequence"], "rfantibody_185246"))

    out_fasta = TRACK / "runs" / "02_esmfold2_vhh" / "rfab_grafted_batch2.fasta"
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    fasta_lines: list[str] = []
    seen_cdrs: set[tuple[str, str, str]] = set()
    n_written = 0

    div_fws = ["vhh_cam1_cAb_L124", "vhh_alp6_y37_sol_L122"]

    for idx, (prefix, pid, raw_seq, src) in enumerate(candidates):
        c1_raw, c2_raw, c3_raw = parse_rfab_cdrs(raw_seq)
        c1 = scrub_cdr_conservative(c1_raw)
        c2 = scrub_cdr_conservative(c2_raw)
        c3 = scrub_cdr_conservative(c3_raw)
        cdr_scrubbed = (c1, c2, c3) != (c1_raw, c2_raw, c3_raw)

        if (c1, c2, c3) in seen_cdrs:
            print(f"[skip-dup-cdr] {prefix}:{pid}")
            continue
        seen_cdrs.add((c1, c2, c3))

        # Select target frameworks: both core frameworks + diversity framework(s)
        # If from 185246 and already grafted on 3eakCleanFR, skip re-generating that one.
        if src == "rfantibody_185246" and (pid, "3eakCleanFR") in done_pairs:
            target_fws = ["vhh_lla3_kqrel_L123", "vhh_cam1_cAb_L124", "vhh_alp6_y37_sol_L122"]
        else:
            target_fws = ["3eakCleanFR", "vhh_lla3_kqrel_L123", div_fws[idx % 2]]

        short_tag = short_parent_tag(prefix, pid)
        for fw_name in target_fws:
            if src == "rfantibody_185246" and (pid, fw_name) in done_pairs:
                continue

            if fw_name == "3eakCleanFR":
                fr1, fr2, fr3, fr4 = EAK_FR1, EAK_FR2, EAK_FR3, EAK_FR4
                muts = EAK_SURFACE_MUTS_EXT
                fw_tag = "eakclean"
            else:
                fw = fws[fw_name]
                fr1 = list(fw["fr1"])
                fr2 = list(fw["fr2"][:16])
                fr3 = list(fw["fr3"][1:])
                fr4 = list(fw["fr4"])
                muts = FW_SURFACE_MUTS_EXT
                parts = fw_name.split("_")
                fw_tag = f"{parts[1]}_{parts[2]}"

            seq, nov, hit, edits = tune_fr_novelty(fr1, c1, fr2, c2, fr3, c3, fr4, muts, known, max_nov=67.5)
            n_cys = seq.count("C")
            n_chem = chem_count(seq)
            assert n_cys == 2, f"cys={n_cys} for {pid} on {fw_name}"
            assert n_chem == 0, f"chem={n_chem} for {pid} on {fw_name}"
            assert nov <= 67.5, f"nov={nov}% (>67.5%) for {pid} on {fw_name} ({hit})"
            assert seq not in seen_seqs, f"duplicate sequence for {pid} on {fw_name}"
            seen_seqs.add(seq)

            suffix = "_cdrscrub" if cdr_scrubbed else ""
            did = f"rfg_{short_tag}_{fw_tag}{suffix}"
            fasta_lines.append(
                f">{did} parent={pid} src={src} fw={fw_name} L={len(seq)} cys={n_cys} chem={n_chem} nov={nov:.2f}%({hit}) fr_edits={edits}"
            )
            fasta_lines.append(seq)
            n_written += 1
            print(
                f"{did:38s} L={len(seq)} cys={n_cys} chem={n_chem} nov={nov:5.2f}% ({hit:11s}) fr_edits={edits}"
            )

    out_fasta.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
    print(f"\nWrote {n_written} clean grafted sequences ({len(seen_cdrs)} unique CDR sets) to {out_fasta}")


if __name__ == "__main__":
    main()
