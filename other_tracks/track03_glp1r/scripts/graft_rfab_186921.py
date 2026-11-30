#!/usr/bin/env python3
"""Graft RFantibody 186921 (32 designs) onto clean GLP-1R VHH frameworks
(3eakCleanFR, vhh_syn4_glew_sol_L126, vhh_alp6_y37_sol_L122, vhh_cam1_cAb_L124)
with cys=2, chem=0, and novelty <= 48.0% against Track 3 novelty DB.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK2 = ROOT / "other_tracks" / "track02_tnfa"
TRACK3 = ROOT / "other_tracks" / "track03_glp1r"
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
    "vhh_syn4_glew_sol_L126",
    "vhh_alp6_y37_sol_L122",
    "vhh_cam1_cAb_L124",
]


def short_tag(design_id: str) -> str:
    m = re.search(r"design_(\d+)_dldesign_(\d+)", design_id)
    if m:
        return f"rf921_d{m.group(1)}_{m.group(2)}"
    return f"rf921_{design_id}"


def main() -> None:
    fws = {fw["name"]: fw for fw in json.loads((TRACK2 / "data" / "vhh_frameworks.json").read_text())}
    known = read_fasta(TRACK3 / "literature" / "known_binders_novelty_db.fasta")
    fa_in = TRACK3 / "runs" / "01_cloud_inputs" / "rfantibody_186921" / "rfantibody_186921_vhh.fasta"

    out_fasta = TRACK3 / "runs" / "02_esmfold2_vhh" / "rfab_186921_grafted_clean.fasta"
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    fasta_lines: list[str] = []
    seen_seqs: set[str] = set()
    seen_cdrs: set[tuple[str, str, str]] = set()

    for pid, raw_seq in read_fasta(fa_in):
        c1_raw, c2_raw, c3_raw = parse_rfab_cdrs(raw_seq)
        c1 = scrub_cdr_conservative(c1_raw)
        c2 = scrub_cdr_conservative(c2_raw)
        c3 = scrub_cdr_conservative(c3_raw)
        cdrs = (c1, c2, c3)
        if cdrs in seen_cdrs:
            continue
        seen_cdrs.add(cdrs)
        cdr_scrubbed = cdrs != (c1_raw, c2_raw, c3_raw)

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
                f">{did} parent={pid} src=rfantibody_186921 fw={fw_name} L={len(seq)} cys={n_cys} chem={n_chem} nov={nov:.2f}%({hit}) fr_edits={edits}"
            )
            fasta_lines.append(seq)

    out_fasta.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(seen_seqs)} clean grafted sequences ({len(seen_cdrs)} unique CDR sets) to {out_fasta}")


if __name__ == "__main__":
    main()
