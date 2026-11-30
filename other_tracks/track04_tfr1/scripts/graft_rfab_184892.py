#!/usr/bin/env python3
"""Rescue top RFantibody 184892 TfR1 hits via clean, liability-free VHH FR grafting.

Takes the top 8 designs by ipTM from rfantibody_184892_official.csv, scrubs any
CDR chemical liabilities conservatively, and grafts each onto 3eakCleanFR,
vhh_alp6_y37_sol_L122, vhh_cam1_cAb_L124, and vhh_lla3_kqrel_L123 (32 sequences
total), verifying cys=2, chem=0, and novelty <= 48% against Track 4's novelty DB.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK2 = ROOT / "other_tracks" / "track02_tnfa"
TRACK4 = ROOT / "other_tracks" / "track04_tfr1"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(TRACK2 / "scripts"))

from check_novelty import read_fasta  # noqa: E402
from graft_rfab_batch2 import EAK_SURFACE_MUTS_EXT, FW_SURFACE_MUTS_EXT  # noqa: E402
from graft_rfab_clean import (  # noqa: E402
    EAK_FR1,
    EAK_FR2,
    EAK_FR3,
    EAK_FR4,
    chem_count,
    parse_rfab_cdrs,
    scrub_cdr_conservative,
    tune_fr_novelty,
)

TARGET_FRAMEWORKS = [
    "3eakCleanFR",
    "vhh_alp6_y37_sol_L122",
    "vhh_cam1_cAb_L124",
    "vhh_lla3_kqrel_L123",
]


def short_tag(design_id: str) -> str:
    m = re.search(r"design_(\d+)_dldesign_(\d+)", design_id)
    if m:
        return f"rf489_d{m.group(1)}_{m.group(2)}"
    return f"rf489_{design_id}"


def main() -> None:
    fws = {fw["name"]: fw for fw in json.loads((TRACK2 / "data" / "vhh_frameworks.json").read_text())}
    known = read_fasta(TRACK4 / "literature" / "known_binders_novelty_db.fasta")

    in_csv = TRACK4 / "runs" / "03_esmfold2_official" / "rfantibody_184892" / "rfantibody_184892_official.csv"
    with in_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rows.sort(key=lambda r: -float(r["iptm"]))
    top8 = rows[:8]

    out_fasta = TRACK4 / "runs" / "02_esmfold2_vhh" / "rfab_184892_grafted_clean.fasta"
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    fasta_lines: list[str] = []
    seen_seqs: set[str] = set()

    for r in top8:
        pid = r["design_id"]
        c1_raw, c2_raw, c3_raw = parse_rfab_cdrs(r["sequence"])
        c1 = scrub_cdr_conservative(c1_raw)
        c2 = scrub_cdr_conservative(c2_raw)
        c3 = scrub_cdr_conservative(c3_raw)
        cdr_scrubbed = (c1, c2, c3) != (c1_raw, c2_raw, c3_raw)

        stag = short_tag(pid)
        for fw_name in TARGET_FRAMEWORKS:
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

            seq, nov, hit, edits = tune_fr_novelty(fr1, c1, fr2, c2, fr3, c3, fr4, muts, known, max_nov=48.0)
            n_cys = seq.count("C")
            n_chem = chem_count(seq)
            assert n_cys == 2, f"cys={n_cys} for {pid} on {fw_name}"
            assert n_chem == 0, f"chem={n_chem} for {pid} on {fw_name}"
            assert nov <= 48.0, f"nov={nov}% (>48%) for {pid} on {fw_name} ({hit})"
            assert seq not in seen_seqs, f"duplicate sequence for {pid} on {fw_name}"
            seen_seqs.add(seq)

            suffix = "_cdrscrub" if cdr_scrubbed else ""
            did = f"rfg_{stag}_{fw_tag}{suffix}"
            fasta_lines.append(
                f">{did} parent={pid} fw={fw_name} L={len(seq)} cys={n_cys} chem={n_chem} nov={nov:.2f}%({hit}) fr_edits={edits}"
            )
            fasta_lines.append(seq)
            print(
                f"{did:38s} L={len(seq)} cys={n_cys} chem={n_chem} nov={nov:5.2f}% ({hit}) fr_edits={edits}"
            )

    out_fasta.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
    print(f"\nWrote {len(seen_seqs)} clean grafted sequences to {out_fasta}")


if __name__ == "__main__":
    main()
