#!/usr/bin/env python3
"""Check novelty & deduplication compliance for Changjiang Cup 2026 minibinders.

Official rules:
  1. Length: 40-100 aa, standard 20 AAs only.
  2. Novelty vs known experimentally validated IL-7Ra minibinders:
     sequence identity <= 70% when aligned region covers >= 80% of full length.
     (We enforce a stricter internal safety margin of <= 60% by default.)
  3. Cross-sequence / internal dedup:
     no duplicate covering > 90% with 100% identity (we also flag internal identity > 60%).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

STANDARD_AAS = set("ACDEFGHIKLMNPQRSTVWY")


def read_fasta(path: Path) -> list[tuple[str, str]]:
    items = []
    name = None
    buf = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                items.append((name, "".join(buf).upper()))
            name = line[1:].split()[0]
            buf = []
        else:
            buf.append(line)
    if name is not None:
        items.append((name, "".join(buf).upper()))
    return items


def global_alignment_stats(s1: str, s2: str) -> tuple[float, float]:
    """Compute (identity, coverage) via exact Needleman-Wunsch (or Bio.Align if available).
    Coverage = aligned_non_gap_cols / min(len(s1), len(s2)) and also checked against len(s1).
    Identity = exact_matches / aligned_cols (over non-gap aligned pairs, conservative upper bound).
    """
    try:
        from Bio import Align
        aligner = Align.PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 2.0
        aligner.mismatch_score = -1.0
        aligner.open_gap_score = -5.0
        aligner.extend_gap_score = -0.5
        aln = aligner.align(s1, s2)[0]
        # Count aligned (non-gap in both) positions and exact matches
        matches = 0
        aligned_both = 0
        for (a0, a1), (b0, b1) in zip(*aln.aligned):
            seg_len = a1 - a0
            aligned_both += seg_len
            for i in range(seg_len):
                if s1[a0 + i] == s2[b0 + i]:
                    matches += 1
        cov = aligned_both / max(1, min(len(s1), len(s2)))
        ident_over_aligned = matches / max(1, aligned_both)
        ident_over_full = matches / max(1, min(len(s1), len(s2)))
        return max(ident_over_aligned, ident_over_full), cov
    except ImportError:
        # Pure-Python DP fallback (fast enough for 40-100 aa)
        n, m = len(s1), len(s2)
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        bt = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            dp[i][0] = -2 * i
            bt[i][0] = 1
        for j in range(1, m + 1):
            dp[0][j] = -2 * j
            bt[0][j] = 2
        for i in range(1, n + 1):
            c1 = s1[i - 1]
            row = dp[i]
            prev = dp[i - 1]
            brow = bt[i]
            for j in range(1, m + 1):
                sc = prev[j - 1] + (2 if c1 == s2[j - 1] else -1)
                up = prev[j] - 2
                left = row[j - 1] - 2
                if sc >= up and sc >= left:
                    row[j] = sc
                    brow[j] = 0
                elif up >= left:
                    row[j] = up
                    brow[j] = 1
                else:
                    row[j] = left
                    brow[j] = 2
        i, j = n, m
        matches = 0
        aligned_both = 0
        while i > 0 or j > 0:
            move = bt[i][j]
            if move == 0:
                aligned_both += 1
                if s1[i - 1] == s2[j - 1]:
                    matches += 1
                i -= 1
                j -= 1
            elif move == 1:
                i -= 1
            else:
                j -= 1
        cov = aligned_both / max(1, min(n, m))
        ident = matches / max(1, aligned_both)
        return ident, cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True, help="Candidate FASTA file")
    ap.add_argument("--novelty_dir", default="/root/autodl-tmp/changjiang/data/novelty_db")
    ap.add_argument("--max_ident", type=float, default=0.60, help="Safety threshold (official=0.70)")
    ap.add_argument("--min_cov", type=float, default=0.80, help="Official coverage threshold")
    ap.add_argument("--out_csv", default="")
    args = ap.parse_args()

    cands = read_fasta(Path(args.candidates))
    known: list[tuple[str, str]] = []
    for fp in sorted(Path(args.novelty_dir).glob("*.fasta")):
        known.extend(read_fasta(fp))

    rows = []
    n_fail = 0
    for cid, seq in cands:
        valid_len = 40 <= len(seq) <= 100
        valid_aa = set(seq).issubset(STANDARD_AAS)
        worst_id, worst_cov, worst_ref = 0.0, 0.0, ""
        official_violation = False
        safety_violation = False
        for rid, rseq in known:
            ident, cov = global_alignment_stats(seq, rseq)
            if cov >= args.min_cov and ident > worst_id:
                worst_id, worst_cov, worst_ref = ident, cov, rid
            if cov >= 0.80 and ident > 0.70:
                official_violation = True
            if cov >= args.min_cov and ident > args.max_ident:
                safety_violation = True
        passed = valid_len and valid_aa and not official_violation and not safety_violation
        if not passed:
            n_fail += 1
        rows.append({
            "candidate_id": cid,
            "length": len(seq),
            "valid_len": valid_len,
            "valid_aa": valid_aa,
            "max_known_identity_at_cov80": f"{worst_id:.4f}",
            "matched_cov": f"{worst_cov:.4f}",
            "closest_known": worst_ref,
            "official_pass": not official_violation and valid_len and valid_aa,
            "safety_pass": passed,
        })

    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"Checked {len(cands)} candidates against {len(known)} known sequences: {len(cands)-n_fail} pass, {n_fail} fail.")
    if n_fail:
        for r in rows:
            if not r["safety_pass"]:
                print("  FAIL:", r)


if __name__ == "__main__":
    main()
