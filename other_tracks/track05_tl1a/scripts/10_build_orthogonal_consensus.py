#!/usr/bin/env python3
"""Merge Track 5 (TL1A) multi-oracle orthogonal validation outputs into a unified table."""

from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
OFF = TRACK / "runs" / "02_esmfold2_official"
VAL = TRACK / "runs" / "03_orthogonal_validation"


def fnum(v):
    if v is None:
        return None
    s = str(v).strip()
    if not s or s.lower() in {"nan", "none", "na", "null"}:
        return None
    try:
        x = float(s)
        return x if math.isfinite(x) else None
    except ValueError:
        return None


def load_csv_by_id(path: Path, id_col: str = "design_id") -> dict[str, dict]:
    if not path.is_file():
        return {}
    out = {}
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        for row in csv.DictReader(handle):
            key = (row.get(id_col) or "").strip()
            if key:
                out[key.split()[0]] = row
    return out


def avg_ranks(rows: list[dict], cols: list[tuple[str, bool]]) -> None:
    n = len(rows)
    for row in rows:
        row["_rank_sum"] = 0.0
        row["_n_ranks"] = 0
    for col, higher_better in cols:
        valid = [(i, fnum(r.get(col))) for i, r in enumerate(rows) if fnum(r.get(col)) is not None]
        if not valid:
            continue
        valid.sort(key=lambda item: -item[1] if higher_better else item[1])
        pos = 0
        while pos < len(valid):
            end = pos + 1
            while end < len(valid) and abs(valid[end][1] - valid[pos][1]) <= 1e-12:
                end += 1
            avg_r = 0.5 * (pos + 1 + end)
            for k in range(pos, end):
                rows[valid[k][0]]["_rank_sum"] += avg_r
                rows[valid[k][0]]["_n_ranks"] += 1
            pos = end
        # Missing entries get worst tie rank
        valid_idx = {i for i, _ in valid}
        miss_r = float(n)
        for i, r in enumerate(rows):
            if i not in valid_idx:
                r["_rank_sum"] += miss_r
                r["_n_ranks"] += 1


def main() -> None:
    master = load_csv_by_id(OFF / "master_trimer_ranked.csv")
    prio = list(csv.DictReader((VAL / "priority_orthogonal_pool.csv").open(encoding="utf-8")))

    chai1 = load_csv_by_id(VAL / "chai1_msa" / "chai1_msa_scores.csv")
    chai2 = load_csv_by_id(VAL / "chai1_msa" / "chai1_msa_part2_scores.csv")
    chai = {**chai1, **chai2}

    boltz = load_csv_by_id(VAL / "boltz2_trimer" / "boltz2_trimer_scores.csv")
    af2ig = load_csv_by_id(VAL / "af2ig_trimer" / "af2ig_scores.csv")
    netsolp = load_csv_by_id(VAL / "netsolp_priority54.csv", id_col="sid")

    venus = {}
    for vp in sorted(VAL.glob("venusg_batch*.csv")):
        venus.update(load_csv_by_id(vp))

    # Merge any extra scored Chai1 entries too, prioritizing priority_orthogonal_pool
    all_ids = [r["design_id"] for r in prio]
    for did in chai:
        if did not in set(all_ids) and did in master:
            all_ids.append(did)

    merged = []
    for did in all_ids:
        m = master.get(did, {})
        c = chai.get(did, {})
        b = boltz.get(did, {})
        a = af2ig.get(did, {})
        ns = netsolp.get(did, {})
        vn = venus.get(did, {})

        esm_ipsae = fnum(m.get("trimer_ipsae_max"))
        btz_ipsae = fnum(b.get("boltz2_ipsae_max")) if b.get("status") == "ok" else None
        chai_ipsae = fnum(c.get("chai1_ipSAE")) if c.get("status") == "ok" else None
        af_iptm = fnum(a.get("true_ig_iptm_mean")) if a.get("status") == "ok" else None
        af_ipae = fnum(a.get("true_ig_ipae_A_mean")) if a.get("status") == "ok" else None

        ipsaes = [x for x in (esm_ipsae, btz_ipsae, chai_ipsae) if x is not None]
        mean_3 = sum(ipsaes) / len(ipsaes) if ipsaes else None
        pos_oracles = (
            (1 if (esm_ipsae or 0) >= 0.45 else 0)
            + (1 if (btz_ipsae or 0) >= 0.30 else 0)
            + (1 if (chai_ipsae or 0) >= 0.30 else 0)
            + (1 if (af_iptm or 0) >= 0.50 else 0)
        )
        merged.append({
            "design_id": did,
            "family": m.get("family", ""),
            "origin": m.get("origin", ""),
            "epitope_tag": m.get("epitope_tag", ""),
            "cluster_id_50": m.get("cluster_id_50", ""),
            "length": m.get("length", ""),
            "n_cys": m.get("n_cys", ""),
            "chem_liabilities": sum(int(m.get(k) or 0) for k in ("n_NG", "n_DG", "n_DS", "n_NS", "n_NxST")),
            "max_identity_pct_cov80": m.get("max_identity_pct_cov80", ""),
            "esm_ipsae": "" if esm_ipsae is None else f"{esm_ipsae:.4f}",
            "esm_iptm": m.get("trimer_iptm", ""),
            "esm_plddt": m.get("trimer_plddt_binder", ""),
            "esm_chainC_min": m.get("c3_xtal_chainC_min_A", ""),
            "esm_glycan_min": m.get("c3_glycan_min_A", ""),
            "esm_hot14": m.get("c3_n_hotspot_10A", ""),
            "btz_ipsae": "" if btz_ipsae is None else f"{btz_ipsae:.4f}",
            "btz_iptm": b.get("boltz2_iptm", ""),
            "btz_plddt": b.get("boltz2_plddt_binder", ""),
            "btz_rmsd_AB": b.get("align_rmsd_AB", ""),
            "btz_chainC_min": b.get("chain_C_min_dist", ""),
            "chai_ipsae": "" if chai_ipsae is None else f"{chai_ipsae:.4f}",
            "chai_iptm": c.get("chai1_ipTM", ""),
            "chai_plddt": c.get("chai1_plddt_binder", ""),
            "chai_rmsd_AB": c.get("align_rmsd_AB", ""),
            "chai_chainC_min": c.get("chain_C_min_dist", ""),
            "af2ig_iptm": "" if af_iptm is None else f"{af_iptm:.4f}",
            "af2ig_ipae_A": "" if af_ipae is None else f"{af_ipae:.3f}",
            "af2ig_plddt": a.get("true_ig_binder_plddt_mean", ""),
            "af2ig_c_rmsd": a.get("true_ig_complex_rmsd_A", ""),
            "ptx_iptm": m.get("ptx_iptm", ""),
            "netsolp_sol": ns.get("predicted_solubility", ""),
            "venus_sol_class": vn.get("sol_class", ""),
            "venus_sol_conf": vn.get("sol_conf", ""),
            "venus_tm_C": vn.get("tm_C", ""),
            "mean_3oracle_ipsae": "" if mean_3 is None else f"{mean_3:.4f}",
            "n_oracles_positive": pos_oracles,
        })

    avg_ranks(
        merged,
        [
            ("esm_ipsae", True),
            ("btz_ipsae", True),
            ("chai_ipsae", True),
            ("af2ig_iptm", True),
            ("af2ig_ipae_A", False),
        ],
    )
    for row in merged:
        row["consensus_rank_sum"] = f"{row['_rank_sum']:.1f}"
        del row["_rank_sum"], row["_n_ranks"]

    merged.sort(key=lambda r: (
        -int(r["n_oracles_positive"]),
        -(fnum(r["mean_3oracle_ipsae"]) or -1.0),
        fnum(r["consensus_rank_sum"]) or 1e9,
    ))

    out_csv = VAL / "orthogonal_consensus.csv"
    fields = list(merged[0].keys()) if merged else []
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(merged)

    print(f"[consensus] rows={len(merged)} out={out_csv}")
    for i, r in enumerate(merged[:20], 1):
        print(
            f"[top{i:02d}] {r['design_id']} ({r['family']}, {r['epitope_tag']}) "
            f"pos={r['n_oracles_positive']} mean3={r['mean_3oracle_ipsae']} "
            f"esm={r['esm_ipsae']} btz={r['btz_ipsae']} chai={r['chai_ipsae']} "
            f"af2_iptm={r['af2ig_iptm']} af2_ipae={r['af2ig_ipae_A']} netsolp={r['netsolp_sol']}"
        )


if __name__ == "__main__":
    main()
