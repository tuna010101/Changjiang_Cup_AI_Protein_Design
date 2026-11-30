#!/usr/bin/env python3
"""Batch 3 CDR grafting of RFantibody 186481 onto top-performing VHH frameworks.

Reads all 32 designs from rfantibody_186481_vhh.fasta, applies conservative CDR
liability scrubbing, deduplicates by scrubbed (CDR1, CDR2, CDR3), and grafts each
unique CDR set onto vhh_alp6_y37_sol_L122, vhh_cam1_cAb_L124,
vhh_lla3_kqrel_L123, and 3eakCleanFR with tune_fr_novelty(..., max_nov=67.5)
so every output sequence satisfies cys=2, chem=0, and nov<=67.5%.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track02_tnfa"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(TRACK / "scripts"))

from check_novelty import read_fasta  # noqa: E402
from graft_rfab_batch2 import (  # noqa: E402
    EAK_SURFACE_MUTS_EXT,
    FW_SURFACE_MUTS_EXT,
    load_existing_grafts,
    short_parent_tag,
)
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
    "vhh_alp6_y37_sol_L122",
    "vhh_cam1_cAb_L124",
    "vhh_lla3_kqrel_L123",
    "3eakCleanFR",
]


def main() -> None:
    fws = {fw["name"]: fw for fw in json.loads((TRACK / "data" / "vhh_frameworks.json").read_text())}
    known = read_fasta(TRACK / "literature" / "known_binders_novelty_db.fasta")

    _, seen_b1 = load_existing_grafts(TRACK / "runs" / "02_esmfold2_vhh" / "rfab_grafted_clean.fasta")
    _, seen_b2 = load_existing_grafts(TRACK / "runs" / "02_esmfold2_vhh" / "rfab_grafted_batch2.fasta")
    seen_seqs = seen_b1 | seen_b2

    fa_186481 = TRACK / "runs" / "rfantibody_186481" / "rfantibody_186481_vhh.fasta"
    candidates = read_fasta(fa_186481)

    out_fasta = TRACK / "runs" / "02_esmfold2_vhh" / "rfab_grafted_batch3.fasta"
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    fasta_lines: list[str] = []
    seen_cdrs: set[tuple[str, str, str]] = set()
    n_written = 0

    for pid, raw_seq in candidates:
        c1_raw, c2_raw, c3_raw = parse_rfab_cdrs(raw_seq)
        c1 = scrub_cdr_conservative(c1_raw)
        c2 = scrub_cdr_conservative(c2_raw)
        c3 = scrub_cdr_conservative(c3_raw)
        cdr_scrubbed = (c1, c2, c3) != (c1_raw, c2_raw, c3_raw)

        if (c1, c2, c3) in seen_cdrs:
            print(f"[skip-dup-cdr] rf481:{pid}")
            continue
        seen_cdrs.add((c1, c2, c3))

        short_tag = short_parent_tag("rf481", pid)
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
                f">{did} parent={pid} src=rfantibody_186481 fw={fw_name} L={len(seq)} cys={n_cys} chem={n_chem} nov={nov:.2f}%({hit}) fr_edits={edits}"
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
