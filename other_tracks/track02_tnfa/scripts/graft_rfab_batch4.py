#!/usr/bin/env python3
"""Batch 4 CDR grafting for Track 2: exhaust remaining 179594 & 185246 core grafts
and expand top 20 CDR sets across all batches onto syn4_glew & alp2_keref.

Part A: Take all unique CDR sets from rfantibody_179594_scores.csv and
rfantibody_185246_official.csv and graft onto any missing core framework among
(3eakCleanFR, vhh_lla3_kqrel_L123, vhh_cam1_cAb_L124, vhh_alp6_y37_sol_L122).
Part B: Take the top 20 CDR sets (by best trimer_ipsae_max, iptm across
Batches 1-3) and graft onto any missing framework among
(vhh_syn4_glew_sol_L126, vhh_alp2_keref_L128).

Every output sequence is verified for cys=2, chem=0, novelty<=67.5%, and
deduplicated against Batches 1-3.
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
from graft_rfab_batch2 import EAK_SURFACE_MUTS_EXT, FW_SURFACE_MUTS_EXT, short_parent_tag  # noqa: E402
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

CORE_4 = [
    "3eakCleanFR",
    "vhh_lla3_kqrel_L123",
    "vhh_cam1_cAb_L124",
    "vhh_alp6_y37_sol_L122",
]
EXT_2 = [
    "vhh_syn4_glew_sol_L126",
    "vhh_alp2_keref_L128",
]


def load_parent_seq_map() -> dict[tuple[str, str], str]:
    m: dict[tuple[str, str], str] = {}
    for n, s in read_fasta(TRACK / "runs" / "rfantibody_179594" / "rfantibody_179594_vhh.fasta"):
        m[("179594", n)] = s
    with (TRACK / "runs" / "03_esmfold2_official" / "rfantibody_179594_scores.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            m[("179594", r["design_id"])] = r["sequence"]
    with (TRACK / "runs" / "03_esmfold2_official" / "rfantibody_185246" / "rfantibody_185246_official.csv").open(
        encoding="utf-8"
    ) as fh:
        for r in csv.DictReader(fh):
            m[("185246", r["design_id"])] = r["sequence"]
    for n, s in read_fasta(TRACK / "runs" / "rfantibody_185472" / "rfantibody_185472_vhh.fasta"):
        m[("185472", n)] = s
    for n, s in read_fasta(TRACK / "runs" / "rfantibody_186481" / "rfantibody_186481_vhh.fasta"):
        m[("186481", n)] = s
    return m


def scan_existing_batches(
    parent_seqs: dict[tuple[str, str], str],
) -> tuple[set[tuple[tuple[str, str, str], str]], set[str], dict[str, tuple[tuple[str, str, str], str, str]]]:
    done_cdr_fw: set[tuple[tuple[str, str, str], str]] = set()
    seen_seqs: set[str] = set()
    did_info: dict[str, tuple[tuple[str, str, str], str, str]] = {}

    for fn in ["rfab_grafted_clean.fasta", "rfab_grafted_batch2.fasta", "rfab_grafted_batch3.fasta"]:
        p = TRACK / "runs" / "02_esmfold2_vhh" / fn
        if not p.exists():
            continue
        lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for i in range(0, len(lines), 2):
            hdr, seq = lines[i], lines[i + 1].upper()
            seen_seqs.add(seq)
            did = hdr[1:].split()[0]
            mp = re.search(r"\bparent=(\S+)", hdr).group(1)
            mf = re.search(r"\bfw=(\S+)", hdr).group(1)
            ms = re.search(r"\bsrc=(\S+)", hdr)
            src = ms.group(1).replace("rfantibody_", "") if ms else ("179594" if "rfa179594" in mp else "185246")
            pseq = parent_seqs[(src, mp)]
            cdrs = tuple(scrub_cdr_conservative(x) for x in parse_rfab_cdrs(pseq))
            done_cdr_fw.add((cdrs, mf))
            did_info[did] = (cdrs, src, mp)
    return done_cdr_fw, seen_seqs, did_info


def make_graft(
    cdrs: tuple[str, str, str],
    fw_name: str,
    fws: dict[str, dict],
    known: list[tuple[str, str]],
) -> tuple[str, float, str, int, str]:
    c1, c2, c3 = cdrs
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
    return seq, nov, hit, edits, fw_tag


def main() -> None:
    fws = {fw["name"]: fw for fw in json.loads((TRACK / "data" / "vhh_frameworks.json").read_text())}
    known = read_fasta(TRACK / "literature" / "known_binders_novelty_db.fasta")
    parent_seqs = load_parent_seq_map()
    done_cdr_fw, seen_seqs, did_info = scan_existing_batches(parent_seqs)

    out_fasta = TRACK / "runs" / "02_esmfold2_vhh" / "rfab_grafted_batch4.fasta"
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    fasta_lines: list[str] = []
    n_written = 0

    def emit(prefix: str, pid: str, src: str, raw_seq: str, fw_name: str) -> None:
        nonlocal n_written
        c1_raw, c2_raw, c3_raw = parse_rfab_cdrs(raw_seq)
        c1 = scrub_cdr_conservative(c1_raw)
        c2 = scrub_cdr_conservative(c2_raw)
        c3 = scrub_cdr_conservative(c3_raw)
        cdrs = (c1, c2, c3)
        if (cdrs, fw_name) in done_cdr_fw:
            return
        cdr_scrubbed = cdrs != (c1_raw, c2_raw, c3_raw)
        seq, nov, hit, edits, fw_tag = make_graft(cdrs, fw_name, fws, known)
        n_cys = seq.count("C")
        n_chem = chem_count(seq)
        assert n_cys == 2, f"cys={n_cys} for {pid} on {fw_name}"
        assert n_chem == 0, f"chem={n_chem} for {pid} on {fw_name}"
        assert nov <= 67.5, f"nov={nov}% (>67.5%) for {pid} on {fw_name} ({hit})"
        if seq in seen_seqs:
            done_cdr_fw.add((cdrs, fw_name))
            return
        seen_seqs.add(seq)
        done_cdr_fw.add((cdrs, fw_name))
        stag = short_parent_tag(prefix, pid)
        suffix = "_cdrscrub" if cdr_scrubbed else ""
        did = f"rfg_{stag}_{fw_tag}{suffix}"
        fasta_lines.append(
            f">{did} parent={pid} src={src} fw={fw_name} L={len(seq)} cys={n_cys} chem={n_chem} nov={nov:.2f}%({hit}) fr_edits={edits}"
        )
        fasta_lines.append(seq)
        n_written += 1
        print(f"{did:38s} L={len(seq)} cys={n_cys} chem={n_chem} nov={nov:5.2f}% ({hit:11s}) fr_edits={edits}")

    # Part A: Exhaust remaining 179594_scores.csv and 185246_official.csv CDRs onto CORE_4
    with (TRACK / "runs" / "03_esmfold2_official" / "rfantibody_179594_scores.csv").open(encoding="utf-8") as fh:
        rows_179 = sorted(csv.DictReader(fh), key=lambda r: -float(r["iptm"]))
    seen_part_a_cdrs: set[tuple[str, str, str]] = set()
    for r in rows_179:
        cdrs = tuple(scrub_cdr_conservative(x) for x in parse_rfab_cdrs(r["sequence"]))
        if cdrs in seen_part_a_cdrs:
            continue
        seen_part_a_cdrs.add(cdrs)
        for fw_name in CORE_4:
            emit("rf179", r["design_id"], "rfantibody_179594", r["sequence"], fw_name)

    with (TRACK / "runs" / "03_esmfold2_official" / "rfantibody_185246" / "rfantibody_185246_official.csv").open(
        encoding="utf-8"
    ) as fh:
        rows_246 = sorted(csv.DictReader(fh), key=lambda r: -float(r["iptm"]))
    for r in rows_246:
        cdrs = tuple(scrub_cdr_conservative(x) for x in parse_rfab_cdrs(r["sequence"]))
        if cdrs in seen_part_a_cdrs:
            continue
        seen_part_a_cdrs.add(cdrs)
        for fw_name in CORE_4:
            emit("rf185", r["design_id"], "rfantibody_185246", r["sequence"], fw_name)

    part_a_count = n_written

    # Part B: Top 20 CDR sets across Batches 1-3 onto EXT_2 (syn4_glew & alp2_keref)
    cdr_best: dict[tuple[str, str, str], tuple[tuple[float, float], str, str]] = {}
    for csvp in [
        TRACK / "runs" / "03_esmfold2_official" / "rfab_grafted_clean_scores.csv",
        TRACK / "runs" / "03_esmfold2_official" / "rfab_grafted_batch2_scores.csv",
        TRACK / "runs" / "03_esmfold2_official" / "rfab_grafted_batch3_scores.csv",
    ]:
        with csvp.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                cdrs, src, mp = did_info[r["design_id"]]
                sc = (float(r["trimer_ipsae_max"]), float(r["iptm"]))
                if cdrs not in cdr_best or sc > cdr_best[cdrs][0]:
                    cdr_best[cdrs] = (sc, src, mp)

    top20 = sorted(cdr_best.items(), key=lambda kv: (-kv[1][0][0], -kv[1][0][1]))[:20]
    prefix_map = {
        "179594": "rf179",
        "185246": "rf185",
        "185472": "rf472",
        "186481": "rf481",
    }
    for cdrs, (sc, src, mp) in top20:
        raw_seq = parent_seqs[(src, mp)]
        pref = prefix_map[src]
        full_src = f"rfantibody_{src}"
        for fw_name in EXT_2:
            emit(pref, mp, full_src, raw_seq, fw_name)

    out_fasta.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
    print(f"\nWrote {n_written} Batch 4 sequences (Part A={part_a_count}, Part B={n_written - part_a_count}) to {out_fasta}")


if __name__ == "__main__":
    main()
