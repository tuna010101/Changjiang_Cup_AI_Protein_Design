#!/usr/bin/env python3
"""Merge 5-seed ESMFold2 + 4-oracle + NetSolP scores and build finalist_pool.csv."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path
import numpy as np

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
OFF = TRACK / "runs" / "02_esmfold2_official"
VAL = TRACK / "runs" / "03_orthogonal_validation"
R1 = TRACK / "runs" / "04_r1_evolution"
S5 = R1 / "esmfold2_5seed"
DRILL = TRACK / "runs" / "05_portfolio_drill"

spec = importlib.util.spec_from_file_location("m07", TRACK / "scripts/07_build_master_trimer_ranked.py")
m07 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m07)


def read_fa(p: Path) -> list[tuple[str, str]]:
    out, cur, buf = [], None, []
    for ln in p.read_text().splitlines():
        s = ln.strip()
        if not s: continue
        if s.startswith(">"):
            if cur: out.append((cur, "".join(buf).upper()))
            cur = s[1:].split()[0]; buf = []
        else:
            buf.append(s)
    if cur: out.append((cur, "".join(buf).upper()))
    return out


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main() -> None:
    DRILL.mkdir(parents=True, exist_ok=True)
    master = {r["design_id"]: r for r in csv.DictReader((OFF / "master_trimer_ranked.csv").open())}
    r1_eval = {r["design_id"]: r for r in csv.DictReader((R1 / "esmfold2_r1_c3_evaluated.csv").open())}

    # Oracles
    chai = {}
    for cp in (VAL / "chai1_msa/chai1_msa_scores.csv", VAL / "chai1_msa/chai1_msa_part2_scores.csv", VAL / "chai1_msa/chai1_msa_r1_scores.csv"):
        if cp.is_file():
            for r in csv.DictReader(cp.open()):
                if r.get("status") == "ok":
                    chai[r["design_id"]] = r

    boltz = {}
    for bp in (VAL / "boltz2_trimer/boltz2_trimer_scores.csv", VAL / "boltz2_trimer/boltz2_r1_scores.csv"):
        if bp.is_file():
            for r in csv.DictReader(bp.open()):
                if r.get("status") == "ok":
                    boltz[r["design_id"]] = r

    af2 = {}
    for ap in (VAL / "af2ig_trimer/af2ig_scores.csv", VAL / "af2ig_trimer/af2ig_r1_scores.csv"):
        if ap.is_file():
            for r in csv.DictReader(ap.open()):
                if r.get("status") == "ok":
                    af2[r["design_id"]] = r

    netsolp = {}
    for np_path in (VAL / "netsolp_priority54.csv", VAL / "netsolp_r1_6.csv"):
        if np_path.is_file():
            for r in csv.DictReader(np_path.open()):
                netsolp[r["sid"].split()[0]] = r.get("predicted_solubility", "")

    # Seed 1..4 CSVs + metrics/*.json fallback
    import json
    seed_tables = {}
    for s in (1, 2, 3, 4):
        tbl = {}
        p = S5 / f"seed_{s}" / f"esmfold2_trimer_seed_{s}.csv"
        if p.is_file():
            for r in csv.DictReader(p.open()):
                if r.get("status") == "ok":
                    tbl[r["design_id"]] = r
        mdir = S5 / f"seed_{s}" / "metrics"
        if mdir.is_dir():
            for jp in mdir.glob("*.json"):
                d = json.loads(jp.read_text())
                did = d.get("design_id") or jp.stem
                if did not in tbl and "ipsae_max" in d:
                    tbl[did] = {"design_id": did, "trimer_ipsae_max": d["ipsae_max"], "status": "ok"}
        seed_tables[s] = tbl

    # Pool = 22 5-seed finalists + remaining clean 0-liability clusters from master
    items_22 = read_fa(R1 / "finalists_22.fasta")
    seen_ids = {d for d, _ in items_22}
    extra = []
    for r in master.values():
        if r["design_id"] in seen_ids or r.get("status") != "ok":
            continue
        chem = sum(int(r.get(k) or 0) for k in ("n_NG", "n_DG", "n_DS", "n_NS", "n_NxST"))
        if int(r.get("n_cys") or 1) == 0 and chem == 0 and int(r.get("c3_xtal_chainC_clash_2p5") or 999) == 0 and float(r.get("c3_glycan_min_A") or -1) >= 3.0:
            if float(r.get("trimer_ipsae_max") or 0) >= 0.40 or r.get("family") != "pxdesign":
                extra.append(r["design_id"])

    summary_5seed = []
    pool_rows = []
    for did in [d for d, _ in items_22] + extra:
        base = master.get(did) or r1_eval.get(did)
        if not base:
            continue
        parent_id = did.split("__r1_")[0] if "__r1_" in did else did
        pmeta = master.get(parent_id, base)

        s0 = fnum(base["trimer_ipsae_max"])
        svals = [s0] if s0 is not None else []
        seed_map = {0: s0}
        for s in (1, 2, 3, 4):
            row_s = seed_tables[s].get(did)
            v = fnum(row_s.get("trimer_ipsae_max")) if row_s else None
            seed_map[s] = v
            if v is not None:
                svals.append(v)

        esm_mean = float(np.mean(svals)) if svals else 0.0
        esm_sd = float(np.std(svals, ddof=0)) if len(svals) > 1 else 0.0
        esm_min = float(np.min(svals)) if svals else 0.0
        esm_lcb = esm_mean - esm_sd

        b = boltz.get(did, {})
        c = chai.get(did, {})
        a = af2.get(did, {})
        btz_ip = fnum(b.get("boltz2_ipsae_max"))
        chai_ip = fnum(c.get("chai1_ipSAE"))
        af_iptm = fnum(a.get("true_ig_iptm_mean"))
        af_ipae = fnum(a.get("true_ig_ipae_A_mean"))

        # Composite MIP objective: 5-seed LCB + consensus bonus for multi-oracle agreement
        ortho_bonus = 0.0
        if btz_ip is not None and btz_ip >= 0.45:
            ortho_bonus += 0.12 * btz_ip
        if chai_ip is not None and chai_ip >= 0.40:
            ortho_bonus += 0.15 * chai_ip
        if af_iptm is not None and af_iptm >= 0.50:
            ortho_bonus += 0.10 * af_iptm
        if did in seen_ids:
            ortho_bonus += 0.05  # mild preference for 5-seed verified finalists

        rec = {
            "design_id": did,
            "parent_id": parent_id,
            "family": pmeta.get("family", ""),
            "origin": pmeta.get("origin", ""),
            "epitope_tag": base.get("epitope_tag") or pmeta.get("epitope_tag", ""),
            "length": len(base["sequence"]),
            "n_seeds": len(svals),
            "esm_s0": "" if seed_map[0] is None else f"{seed_map[0]:.4f}",
            "esm_s1": "" if seed_map[1] is None else f"{seed_map[1]:.4f}",
            "esm_s2": "" if seed_map[2] is None else f"{seed_map[2]:.4f}",
            "esm_s3": "" if seed_map[3] is None else f"{seed_map[3]:.4f}",
            "esm_s4": "" if seed_map[4] is None else f"{seed_map[4]:.4f}",
            "esm_5seed_mean": f"{esm_mean:.4f}",
            "esm_5seed_sd": f"{esm_sd:.4f}",
            "esm_5seed_min": f"{esm_min:.4f}",
            "esm_5seed_lcb": f"{esm_lcb:.4f}",
            "boltz2_ipsae": "" if btz_ip is None else f"{btz_ip:.4f}",
            "boltz2_iptm": b.get("boltz2_iptm", ""),
            "chai1_ipsae": "" if chai_ip is None else f"{chai_ip:.4f}",
            "chai1_iptm": c.get("chai1_ipTM", ""),
            "af2ig_iptm": "" if af_iptm is None else f"{af_iptm:.4f}",
            "af2ig_ipae_A": "" if af_ipae is None else f"{af_ipae:.3f}",
            "netsolp_sol": netsolp.get(did, ""),
            "c3_perm": base.get("c3_perm", ""),
            "c3_xtal_chainC_min_A": base.get("c3_xtal_chainC_min_A", ""),
            "c3_xtal_chainC_clash_2p5": base.get("c3_xtal_chainC_clash_2p5", ""),
            "c3_glycan_min_A": base.get("c3_glycan_min_A", ""),
            "trimer_ipsae_max": base.get("trimer_ipsae_max", ""),
            "score_for_mip": f"{esm_lcb + ortho_bonus:.4f}",
            "structure_path": base.get("structure_path", ""),
            "sequence": base["sequence"],
        }
        pool_rows.append(rec)
        if did in seen_ids:
            summary_5seed.append(rec)

    s5_csv = S5 / "esmfold2_5seed_summary.csv"
    with s5_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_5seed[0].keys()))
        w.writeheader(); w.writerows(summary_5seed)

    pool_csv = DRILL / "finalist_pool.csv"
    with pool_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pool_rows[0].keys()))
        w.writeheader(); w.writerows(pool_rows)

    print(f"[merge] 5seed_summary={len(summary_5seed)} finalist_pool={len(pool_rows)}")
    for r in sorted(summary_5seed, key=lambda x: -float(x["esm_5seed_lcb"]))[:15]:
        print(
            f"  {r['design_id']:<40} n={r['n_seeds']} mean={r['esm_5seed_mean']} sd={r['esm_5seed_sd']} "
            f"lcb={r['esm_5seed_lcb']} btz={r['boltz2_ipsae']} chai={r['chai1_ipsae']} af2={r['af2ig_iptm']}"
        )


if __name__ == "__main__":
    main()
