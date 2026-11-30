#!/usr/bin/env python3
"""Batch 5 CDR grafting for Track 2: expand remaining 185472 & 186481 CDRs
onto vhh_syn4_glew_sol_L126, vhh_alp2_keref_L128, and vhh_cam5_ferg_long_L129.

Deduplicates against Batches 1-4 and enforces cys=2, chem=0, novelty<=67.5%.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track02_tnfa"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(TRACK / "scripts"))

from check_novelty import read_fasta  # noqa: E402
from graft_rfab_batch2 import short_parent_tag  # noqa: E402
from graft_rfab_batch4 import load_parent_seq_map, make_graft, scan_existing_batches  # noqa: E402
from graft_rfab_clean import chem_count, parse_rfab_cdrs, scrub_cdr_conservative  # noqa: E402

TARGET_FRAMEWORKS = [
    "vhh_syn4_glew_sol_L126",
    "vhh_alp2_keref_L128",
    "vhh_cam5_ferg_long_L129",
]


def main() -> None:
    fws = {fw["name"]: fw for fw in json.loads((TRACK / "data" / "vhh_frameworks.json").read_text())}
    known = read_fasta(TRACK / "literature" / "known_binders_novelty_db.fasta")
    parent_seqs = load_parent_seq_map()
    done_cdr_fw, seen_seqs, _ = scan_existing_batches(parent_seqs)

    # Also include Batch 4 in done_cdr_fw and seen_seqs
    b4 = TRACK / "runs" / "02_esmfold2_vhh" / "rfab_grafted_batch4.fasta"
    if b4.exists():
        lines = [ln.strip() for ln in b4.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for i in range(0, len(lines), 2):
            hdr, seq = lines[i], lines[i + 1].upper()
            seen_seqs.add(seq)
            mp = re.search(r"\bparent=(\S+)", hdr).group(1)
            mf = re.search(r"\bfw=(\S+)", hdr).group(1)
            ms = re.search(r"\bsrc=(\S+)", hdr)
            src = ms.group(1).replace("rfantibody_", "") if ms else "185246"
            cdrs = tuple(scrub_cdr_conservative(x) for x in parse_rfab_cdrs(parent_seqs[(src, mp)]))
            done_cdr_fw.add((cdrs, mf))

    out_fasta = TRACK / "runs" / "02_esmfold2_vhh" / "rfab_grafted_batch5.fasta"
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    fasta_lines: list[str] = []
    n_written = 0

    for batch, prefix in [("185472", "rf472"), ("186481", "rf481")]:
        fa_path = TRACK / "runs" / f"rfantibody_{batch}" / f"rfantibody_{batch}_vhh.fasta"
        for pid, raw_seq in read_fasta(fa_path):
            c1_raw, c2_raw, c3_raw = parse_rfab_cdrs(raw_seq)
            c1 = scrub_cdr_conservative(c1_raw)
            c2 = scrub_cdr_conservative(c2_raw)
            c3 = scrub_cdr_conservative(c3_raw)
            cdrs = (c1, c2, c3)
            cdr_scrubbed = cdrs != (c1_raw, c2_raw, c3_raw)
            stag = short_parent_tag(prefix, pid)

            for fw_name in TARGET_FRAMEWORKS:
                if (cdrs, fw_name) in done_cdr_fw:
                    continue
                seq, nov, hit, edits, fw_tag = make_graft(cdrs, fw_name, fws, known)
                n_cys = seq.count("C")
                n_chem = chem_count(seq)
                assert n_cys == 2, f"cys={n_cys} for {pid} on {fw_name}"
                assert n_chem == 0, f"chem={n_chem} for {pid} on {fw_name}"
                assert nov <= 67.5, f"nov={nov}% (>67.5%) for {pid} on {fw_name} ({hit})"
                if seq in seen_seqs:
                    done_cdr_fw.add((cdrs, fw_name))
                    continue
                seen_seqs.add(seq)
                done_cdr_fw.add((cdrs, fw_name))

                suffix = "_cdrscrub" if cdr_scrubbed else ""
                did = f"rfg_{stag}_{fw_tag}{suffix}"
                fasta_lines.append(
                    f">{did} parent={pid} src=rfantibody_{batch} fw={fw_name} L={len(seq)} cys={n_cys} chem={n_chem} nov={nov:.2f}%({hit}) fr_edits={edits}"
                )
                fasta_lines.append(seq)
                n_written += 1

    out_fasta.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
    print(f"Wrote {n_written} Batch 5 sequences to {out_fasta}")


if __name__ == "__main__":
    main()
