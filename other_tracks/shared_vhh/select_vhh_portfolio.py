#!/usr/bin/env python3
"""Select a <=20-seat diverse VHH portfolio via MILP and write audit artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from Bio import Align
from scipy.optimize import Bounds, LinearConstraint, milp


def make_aligner() -> Align.PairwiseAligner:
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.match_score = 2.0
    al.mismatch_score = -1.0
    al.open_gap_score = -5.0
    al.extend_gap_score = -0.5
    return al


def pw_ident(al: Align.PairwiseAligner, s1: str, s2: str) -> float:
    if not s1 or not s2:
        return 0.0
    aln = al.align(s1, s2)[0]
    matches = sum(
        sum(1 for i in range(a1 - a0) if s1[a0 + i] == s2[b0 + i])
        for (a0, a1), (b0, b1) in zip(*aln.aligned)
    )
    return matches / max(1, min(len(s1), len(s2)))


def chem_liabilities(seq: str) -> int:
    n_seq = len(seq)
    ng = sum(1 for i in range(n_seq - 1) if seq[i : i + 2] in ("NG", "NS", "DG", "DS"))
    gly = sum(
        1
        for i in range(n_seq - 2)
        if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in "ST"
    )
    return ng + gly


def match_framework(design_id: str, seq: str, fws: list[dict]) -> dict | None:
    for fw in fws:
        if fw["name"] in design_id and len(seq) == fw["length"]:
            return fw
    best = None
    best_fr_matches = -1
    for fw in fws:
        if len(seq) != fw["length"]:
            continue
        cdr_set = set(fw["cdr_indices"])
        fr_matches = sum(
            1
            for i, (a, b) in enumerate(zip(seq, fw["masked_sequence"]))
            if i not in cdr_set and a == b
        )
        if fr_matches > best_fr_matches:
            best_fr_matches = fr_matches
            best = fw
    if best is not None and best_fr_matches >= 65:
        return best
    return None


def extract_cdrs(seq: str, fw: dict | None) -> tuple[str, str, str, str]:
    if fw is not None:
        idx = fw["cdr_indices"]
        n1, n2 = fw["cdr1_len"], fw["cdr2_len"]
        cdr1 = "".join(seq[i] for i in idx[:n1])
        cdr2 = "".join(seq[i] for i in idx[n1 : n1 + n2])
        cdr3 = "".join(seq[i] for i in idx[n1 + n2 :])
        return cdr1, cdr2, cdr3, cdr1 + cdr2 + cdr3
    # Fallback canonical VHH slicing if non-framework scaffold
    return seq[25:34], seq[50:58], seq[96:-11], seq[25:34] + seq[50:58] + seq[96:-11]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores-csv", nargs="+", required=True, type=Path)
    ap.add_argument(
        "--frameworks-json",
        type=Path,
        default=Path("/root/autodl-tmp/changjiang/other_tracks/track02_tnfa/data/vhh_frameworks.json"),
    )
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--seats", type=int, default=20)
    ap.add_argument("--min-frameworks", type=int, default=4)
    ap.add_argument("--max-cdr-id", type=float, default=0.50)
    ap.add_argument("--min-ipsae", type=float, default=0.0)
    args = ap.parse_args()

    fws = json.loads(args.frameworks_json.read_text())
    rows_raw = []
    for p in args.scores_csv:
        with p.open(encoding="utf-8") as fh:
            rows_raw.extend(csv.DictReader(fh))

    seen_seq = {}
    rejected = Counter()
    for r in rows_raw:
        seq = (r.get("sequence") or "").strip().upper()
        if not seq or not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]{100,150}", seq):
            rejected["len_or_aa"] += 1
            continue
        if seq.count("C") != 2:
            rejected["cys"] += 1
            continue
        if chem_liabilities(seq) != 0:
            rejected["chem"] += 1
            continue
        nov = float(r.get("max_known_id_pct") or 0.0)
        if nov > 70.0:
            rejected["novelty"] += 1
            continue
        ipsae = float(r.get("trimer_ipsae_max") or r.get("ipsae_max") or 0.0)
        iptm = float(r.get("iptm") or 0.0)
        if ipsae < args.min_ipsae:
            rejected["min_ipsae"] += 1
            continue
        fw = match_framework(r["design_id"], seq, fws)
        fw_name = fw["name"] if fw else f"other_L{len(seq)}"
        cdr1, cdr2, cdr3, cdr123 = extract_cdrs(seq, fw)
        rec = dict(r)
        rec["_seq"] = seq
        rec["_ipsae"] = ipsae
        rec["_iptm"] = iptm
        rec["_nov"] = nov
        rec["_fw"] = fw_name
        rec["_cdr3"] = cdr3
        rec["_cdr123"] = cdr123
        prev = seen_seq.get(seq)
        if prev is None or (ipsae, iptm) > (prev["_ipsae"], prev["_iptm"]):
            seen_seq[seq] = rec

    pool = sorted(seen_seq.values(), key=lambda x: (-x["_ipsae"], -x["_iptm"]))
    print(f"[vhh-mip] raw={len(rows_raw)} unique_valid={len(pool)} rejected={dict(rejected)}", flush=True)
    if not pool:
        raise SystemExit("No valid VHH candidates passed hard filters.")

    al = make_aligner()
    n = len(pool)
    conflicts = []
    for i in range(n):
        for j in range(i + 1, n):
            id123 = pw_ident(al, pool[i]["_cdr123"], pool[j]["_cdr123"])
            id3 = pw_ident(al, pool[i]["_cdr3"], pool[j]["_cdr3"])
            if id123 >= args.max_cdr_id - 1e-12 or id3 >= args.max_cdr_id - 1e-12:
                conflicts.append((i, j))

    fw_list = sorted({r["_fw"] for r in pool})
    m = len(fw_list)
    total_vars = n + m
    # Maximize seat count first (weight 10.0 per seat), then ipsae + 0.1*iptm
    obj = np.zeros(total_vars)
    for i, r in enumerate(pool):
        obj[i] = -(10.0 + r["_ipsae"] + 0.1 * r["_iptm"])

    rows_A = []
    lb = []
    ub = []

    # 1. Total seats <= args.seats
    row_tot = np.zeros(total_vars)
    row_tot[:n] = 1.0
    rows_A.append(row_tot)
    lb.append(0.0)
    ub.append(float(args.seats))

    # 2. Pairwise diversity conflicts: x_i + x_j <= 1
    for i, j in conflicts:
        row = np.zeros(total_vars)
        row[i] = 1.0
        row[j] = 1.0
        rows_A.append(row)
        lb.append(0.0)
        ub.append(1.0)

    # 3. Framework indicator links: y_k <= sum_{i in fw_k} x_i  =>  y_k - sum x_i <= 0
    for k, fw_name in enumerate(fw_list):
        row = np.zeros(total_vars)
        row[n + k] = 1.0
        for i, r in enumerate(pool):
            if r["_fw"] == fw_name:
                row[i] = -1.0
        rows_A.append(row)
        lb.append(-np.inf)
        ub.append(0.0)

    # 4. Require >= min(min_frameworks, m) distinct frameworks
    req_fw = min(args.min_frameworks, m)
    row_fw = np.zeros(total_vars)
    row_fw[n:] = 1.0
    rows_A.append(row_fw)
    lb.append(float(req_fw))
    ub.append(float(m))

    res = milp(
        c=obj,
        integrality=np.ones(total_vars, dtype=int),
        bounds=Bounds(np.zeros(total_vars), np.ones(total_vars)),
        constraints=LinearConstraint(np.vstack(rows_A), np.asarray(lb), np.asarray(ub)),
        options={"time_limit": 30.0},
    )
    if getattr(res, "x", None) is None:
        raise SystemExit(f"MILP failed status={getattr(res, 'status', None)}")

    chosen = [pool[i] for i in range(n) if res.x[i] > 0.5]
    chosen.sort(key=lambda r: (-r["_ipsae"], -r["_iptm"]))

    max_123, max_3 = 0.0, 0.0
    for i in range(len(chosen)):
        for j in range(i + 1, len(chosen)):
            max_123 = max(max_123, pw_ident(al, chosen[i]["_cdr123"], chosen[j]["_cdr123"]))
            max_3 = max(max_3, pw_ident(al, chosen[i]["_cdr3"], chosen[j]["_cdr3"]))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    export_keys = [k for k in chosen[0].keys() if not k.startswith("_")]
    out_rows = [{k: r[k] for k in export_keys} for r in chosen]
    with (args.out_dir / "portfolio_20.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=export_keys)
        w.writeheader()
        w.writerows(out_rows)

    with (args.out_dir / "portfolio_20.fasta").open("w", encoding="utf-8") as fh:
        for r in chosen:
            fh.write(f">{r['design_id']}\n{r['_seq']}\n")

    ipsaes = [r["_ipsae"] for r in chosen]
    iptms = [r["_iptm"] for r in chosen]
    audit = {
        "n_seats": len(chosen),
        "target_seats": args.seats,
        "pool_valid_unique": len(pool),
        "cys2_pass": sum(1 for r in chosen if r["_seq"].count("C") == 2),
        "chem0_pass": sum(1 for r in chosen if chem_liabilities(r["_seq"]) == 0),
        "max_novelty_pct": round(max(r["_nov"] for r in chosen), 2),
        "len_range": [min(len(r["_seq"]) for r in chosen), max(len(r["_seq"]) for r in chosen)],
        "ipsae_min_med_max": [round(min(ipsaes), 4), round(float(np.median(ipsaes)), 4), round(max(ipsaes), 4)],
        "iptm_min_med_max": [round(min(iptms), 4), round(float(np.median(iptms)), 4), round(max(iptms), 4)],
        "max_pairwise_cdr123_id_pct": round(max_123 * 100, 2),
        "max_pairwise_cdr3_id_pct": round(max_3 * 100, 2),
        "n_frameworks": len({r["_fw"] for r in chosen}),
        "framework_counts": dict(Counter(r["_fw"] for r in chosen)),
    }
    (args.out_dir / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"[vhh-mip] audit={json.dumps(audit)}", flush=True)


if __name__ == "__main__":
    main()
