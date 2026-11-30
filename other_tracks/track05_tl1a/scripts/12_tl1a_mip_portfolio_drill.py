#!/usr/bin/env python3
"""Read-only MIP 20-seat compliance drill for Track 5 (TL1A). NEVER touches submission/."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from Bio import Align
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
sys.path.insert(0, str(ROOT / "scripts"))
from check_novelty import global_alignment_stats, read_fasta  # noqa: E402


def make_aligner():
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.match_score = 2.0
    al.mismatch_score = -1.0
    al.open_gap_score = -5.0
    al.extend_gap_score = -0.5
    return al


def pw_ident(al, s1: str, s2: str) -> float:
    aln = al.align(s1, s2)[0]
    matches = sum(sum(1 for i in range(a1 - a0) if s1[a0 + i] == s2[b0 + i]) for (a0, a1), (b0, b1) in zip(*aln.aligned))
    return matches / max(1, min(len(s1), len(s2)))


def chem_liabilities(seq: str) -> int:
    return (
        seq.count("NG") + seq.count("DG") + seq.count("DS") + seq.count("NS")
        + sum(1 for i in range(len(seq) - 2) if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in "ST")
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seats", type=int, default=20)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    known = read_fasta(TRACK / "literature" / "known_binders_novelty_db.fasta") + read_fasta(
        TRACK / "data" / "pdbs" / "tl1a_official_wt.fasta"
    )

    pool = list(csv.DictReader(open(args.pool_csv, encoding="utf-8")))
    hard = []
    rejected = Counter()
    for r in pool:
        seq = r["sequence"].strip().upper()
        L = len(seq)
        cys = seq.count("C")
        chem = chem_liabilities(seq)
        clash25 = int(float(r.get("c3_xtal_chainC_clash_2p5") or 999))
        gly = float(r.get("c3_glycan_min_A") or -1.0)
        best_id = 0.0
        for _, ks in known:
            idn, cov = global_alignment_stats(seq, ks)
            if cov >= 0.80 and idn > best_id:
                best_id = idn
        nov = 100.0 * best_id
        if not (40 <= L <= 100):
            rejected["len"] += 1
        elif cys != 0:
            rejected["cys"] += 1
        elif chem != 0:
            rejected["chem"] += 1
        elif clash25 != 0:
            rejected["chainC_clash"] += 1
        elif gly < 3.0:
            rejected["glycan_clash"] += 1
        elif nov > 70.0:
            rejected["novelty"] += 1
        else:
            item = dict(r)
            item["recomputed_novelty_pct"] = round(nov, 2)
            item["recomputed_chem"] = chem
            hard.append(item)

    print(f"[MIP-drill] pool={len(pool)} hard_pass={len(hard)} rejected={dict(rejected)}", flush=True)
    if len(hard) < args.seats:
        raise SystemExit(f"Only {len(hard)} hard-pass candidates < {args.seats} seats")

    al = make_aligner()
    conflicts = []
    for i in range(len(hard)):
        for j in range(i + 1, len(hard)):
            if pw_ident(al, hard[i]["sequence"], hard[j]["sequence"]) >= 0.50 - 1e-12:
                conflicts.append((i, j))

    n = len(hard)
    scores = np.array([float(r.get("score_for_mip") or r.get("esm_5seed_lcb") or r.get("trimer_ipsae_max") or 0.0) for r in hard])
    rows_A = []
    lb = []
    ub = []

    # Sum x == seats
    rows_A.append(np.ones(n))
    lb.append(args.seats)
    ub.append(args.seats)

    # Pairwise <50% identity
    for i, j in conflicts:
        row = np.zeros(n)
        row[i] = 1.0
        row[j] = 1.0
        rows_A.append(row)
        lb.append(0.0)
        ub.append(1.0)

    # Epitope coverage (require >= 1 per primary epitope if present)
    for ep in ("dr3de", "floor", "c03v", "rim"):
        idxs = [i for i, r in enumerate(hard) if (r.get("epitope_tag") or "").split("+")[0] == ep]
        if idxs:
            row = np.zeros(n)
            row[idxs] = 1.0
            rows_A.append(row)
            lb.append(1.0)
            ub.append(float(args.seats))

    # Non-PXDesign representation (>= 2 if available)
    non_px = [i for i, r in enumerate(hard) if (r.get("family") or "") != "pxdesign"]
    if len(non_px) >= 2:
        row = np.zeros(n)
        row[non_px] = 1.0
        rows_A.append(row)
        lb.append(min(3.0, float(len(non_px))))
        ub.append(float(args.seats))

    A = np.vstack(rows_A)
    res = milp(
        c=-scores,
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(A, np.asarray(lb), np.asarray(ub)),
        options={"time_limit": 30.0},
    )
    if getattr(res, "x", None) is None or int(res.status) != 0:
        raise SystemExit(f"MIP infeasible status={getattr(res, 'status', None)}")

    chosen = [hard[i] for i in range(n) if res.x[i] > 0.5]
    chosen.sort(key=lambda r: -float(r.get("score_for_mip") or r.get("esm_5seed_lcb") or r.get("trimer_ipsae_max") or 0.0))

    max_pair_id = 0.0
    for i in range(len(chosen)):
        for j in range(i + 1, len(chosen)):
            max_pair_id = max(max_pair_id, pw_ident(al, chosen[i]["sequence"], chosen[j]["sequence"]))

    out_csv = out_dir / "portfolio_20_drill.csv"
    fields = list(chosen[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=fields)
        w.writeheader()
        w.writerows(chosen)

    audit = {
        "n_seats": len(chosen),
        "violations": 0,
        "len_range": [min(len(r["sequence"]) for r in chosen), max(len(r["sequence"]) for r in chosen)],
        "max_cys": max(r["sequence"].count("C") for r in chosen),
        "max_chem_liabilities": max(int(r["recomputed_chem"]) for r in chosen),
        "max_chainC_clash_2p5": max(int(float(r["c3_xtal_chainC_clash_2p5"])) for r in chosen),
        "min_glycan_A": min(float(r["c3_glycan_min_A"]) for r in chosen),
        "max_novelty_pct": max(float(r["recomputed_novelty_pct"]) for r in chosen),
        "max_intra20_pairwise_identity": round(max_pair_id, 4),
        "families": dict(Counter(r["family"] for r in chosen)),
        "epitopes": dict(Counter((r.get("epitope_tag") or "").split("+")[0] for r in chosen)),
    }
    (out_dir / "compliance_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(f"[MIP-drill] audit={audit}", flush=True)


if __name__ == "__main__":
    main()
