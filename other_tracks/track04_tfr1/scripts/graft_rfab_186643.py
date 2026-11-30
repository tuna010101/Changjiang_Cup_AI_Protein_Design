#!/usr/bin/env python3
"""Graft RFantibody 186643 (32 designs) + remaining 24 ungrafted 184892 designs
onto clean TfR1 VHH frameworks (cys=2, chem=0, novelty<=48%).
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
from graft_rfab_batch2 import FW_SURFACE_MUTS_EXT  # noqa: E402
from graft_rfab_clean import (  # noqa: E402
    chem_count,
    parse_rfab_cdrs,
    scrub_cdr_conservative,
    tune_fr_novelty,
)

ALL_4_FWS = [
    "vhh_alp6_y37_sol_L122",
    "vhh_cam1_cAb_L124",
    "vhh_syn4_glew_sol_L126",
    "vhh_alp2_keref_L128",
]


def short_tag(prefix: str, design_id: str) -> str:
    m = re.search(r"design_(\d+)_dldesign_(\d+)", design_id)
    if m:
        return f"{prefix}_d{m.group(1)}_{m.group(2)}"
    return f"{prefix}_{design_id}"


def main() -> None:
    fws = {fw["name"]: fw for fw in json.loads((TRACK2 / "data" / "vhh_frameworks.json").read_text())}
    known = read_fasta(TRACK4 / "literature" / "known_binders_novelty_db.fasta")

    # Load existing 184892 grafted parents & sequences to avoid duplicates
    existing_fa = TRACK4 / "runs" / "02_esmfold2_vhh" / "rfab_184892_grafted_clean.fasta"
    done_489_parents: set[str] = set()
    seen_seqs: set[str] = set()
    if existing_fa.exists():
        for ln in existing_fa.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s:
                continue
            if s.startswith(">"):
                m = re.search(r"\bparent=(\S+)", s)
                if m:
                    done_489_parents.add(m.group(1))
            else:
                seen_seqs.add(s.upper())

    out_fasta = TRACK4 / "runs" / "02_esmfold2_vhh" / "rfab_186643_grafted_clean.fasta"
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    fasta_lines: list[str] = []
    n_written = 0

    def emit(prefix: str, pid: str, src: str, raw_seq: str, fw_name: str) -> None:
        nonlocal n_written
        c1_raw, c2_raw, c3_raw = parse_rfab_cdrs(raw_seq)
        c1 = scrub_cdr_conservative(c1_raw)
        c2 = scrub_cdr_conservative(c2_raw)
        c3 = scrub_cdr_conservative(c3_raw)
        cdr_scrubbed = (c1, c2, c3) != (c1_raw, c2_raw, c3_raw)

        fw = fws[fw_name]
        fr1 = list(fw["fr1"])
        fr2 = list(fw["fr2"][:16])
        fr3 = list(fw["fr3"][1:])
        fr4 = list(fw["fr4"])
        parts = fw_name.split("_")
        fw_tag = f"{parts[1]}_{parts[2]}"

        seq, nov, hit, edits = tune_fr_novelty(fr1, c1, fr2, c2, fr3, c3, fr4, FW_SURFACE_MUTS_EXT, known, max_nov=48.0)
        n_cys = seq.count("C")
        n_chem = chem_count(seq)
        assert n_cys == 2, f"cys={n_cys} for {pid} on {fw_name}"
        assert n_chem == 0, f"chem={n_chem} for {pid} on {fw_name}"
        assert nov <= 48.0, f"nov={nov}% (>48%) for {pid} on {fw_name} ({hit})"
        if seq in seen_seqs:
            return
        seen_seqs.add(seq)

        stag = short_tag(prefix, pid)
        suffix = "_cdrscrub" if cdr_scrubbed else ""
        did = f"rfg_{stag}_{fw_tag}{suffix}"
        fasta_lines.append(
            f">{did} parent={pid} src={src} fw={fw_name} L={len(seq)} cys={n_cys} chem={n_chem} nov={nov:.2f}%({hit}) fr_edits={edits}"
        )
        fasta_lines.append(seq)
        n_written += 1

    # 1. All 32 designs from rfantibody_186643 -> alp6_y37, cam1_cAb, + alternating syn4_glew / alp2_keref (96 seqs)
    fa_643 = TRACK4 / "runs" / "01_cloud_inputs" / "rfantibody_186643" / "rfantibody_186643_vhh.fasta"
    for idx, (pid, raw_seq) in enumerate(read_fasta(fa_643)):
        ext_fw = "vhh_syn4_glew_sol_L126" if idx % 2 == 0 else "vhh_alp2_keref_L128"
        for fw_name in ["vhh_alp6_y37_sol_L122", "vhh_cam1_cAb_L124", ext_fw]:
            emit("rf643", pid, "rfantibody_186643", raw_seq, fw_name)

    # 2. Remaining 24 ungrafted designs from rfantibody_184892 -> 1 diverse framework each (24 seqs)
    csv_489 = TRACK4 / "runs" / "03_esmfold2_official" / "rfantibody_184892" / "rfantibody_184892_official.csv"
    with csv_489.open(encoding="utf-8") as fh:
        rows_489 = [r for r in csv.DictReader(fh) if r["design_id"] not in done_489_parents]
    rows_489.sort(key=lambda r: -float(r["iptm"]))
    for idx, r in enumerate(rows_489):
        fw_name = ALL_4_FWS[idx % len(ALL_4_FWS)]
        emit("rf489", r["design_id"], "rfantibody_184892", r["sequence"], fw_name)

    out_fasta.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
    print(f"Wrote {n_written} clean grafted sequences to {out_fasta}")


if __name__ == "__main__":
    main()
