#!/usr/bin/env python3
"""P0: Build read-only v4 unified leaderboard, 51-cluster manifest, outsider triage,
and expanded novelty audit (including Claude IL-7Ra, Cao2022, Overath2025, ProteinBase).

Read-only with respect to master_ranked_v3.csv, scripts/16, scripts/19.
NEVER prints raw amino acid sequences.
"""
from __future__ import annotations

import glob
import json
import math
import pathlib
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from Bio import Align

ROOT = pathlib.Path("/root/autodl-tmp/changjiang")
OUT_V4 = ROOT / "runs/leaderboard_v4_readonly"
OUT_PORT = ROOT / "runs/portfolio_nov30"
OUT_V4.mkdir(parents=True, exist_ok=True)
OUT_PORT.mkdir(parents=True, exist_ok=True)

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def make_aligner() -> Align.PairwiseAligner:
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.match_score = 1.0
    al.mismatch_score = 0.0
    al.open_gap_score = -1.0
    al.extend_gap_score = -0.5
    return al


def make_local_aligner() -> Align.PairwiseAligner:
    al = Align.PairwiseAligner()
    al.mode = "local"
    al.match_score = 2.0
    al.mismatch_score = -1.0
    al.open_gap_score = -2.0
    al.extend_gap_score = -0.5
    return al


def global_identity(al: Align.PairwiseAligner, s1: str, s2: str) -> float:
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0
    # Upper bound by length ratio
    if min(len(s1), len(s2)) / max(len(s1), len(s2)) < 0.35:
        return 0.0
    aln = al.align(s1, s2)[0]
    # Exact matches
    matches = 0
    for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
        for i, j in zip(range(a0, a1), range(b0, b1)):
            if s1[i] == s2[j]:
                matches += 1
    return matches / max(len(s1), len(s2))


def official_cov_ident(al: Align.PairwiseAligner, query: str, ref: str) -> Tuple[float, float]:
    """Compute aligned coverage (fraction of query aligned) and identity over aligned positions."""
    if not query or not ref:
        return 0.0, 0.0
    if query == ref:
        return 1.0, 1.0
    aln = al.align(query, ref)[0]
    aligned_q = 0
    matches = 0
    for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
        seg_len = a1 - a0
        aligned_q += seg_len
        for i, j in zip(range(a0, a1), range(b0, b1)):
            if query[i] == ref[j]:
                matches += 1
    cov = aligned_q / len(query)
    ident = matches / max(len(query), len(ref))
    ident_aligned = matches / aligned_q if aligned_q > 0 else 0.0
    # Use the stricter (higher) identity definition when cov >= 0.80 so we never under-flag risk
    return cov, max(ident, ident_aligned if cov >= 0.80 else 0.0)


def read_fasta(path: pathlib.Path) -> Dict[str, str]:
    seqs = {}
    cur = None
    buf = []
    if not path.exists():
        return seqs
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur is not None:
                seqs[cur] = "".join(buf).upper()
            cur = line[1:].split()[0]
            buf = []
        else:
            buf.append(line)
    if cur is not None:
        seqs[cur] = "".join(buf).upper()
    return seqs


def write_fasta(path: pathlib.Path, items: List[Tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for did, seq in items:
            f.write(f">{did}\n{seq}\n")


def load_all_esm() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(ROOT / "runs/esmfold2_*/esmfold2_summary.csv"))):
        p = pathlib.Path(f)
        src = p.parent.name
        try:
            d = pd.read_csv(p)
        except Exception:
            continue
        if "design_id" not in d.columns:
            continue
        c_max = "esmfold2_ipsae_max" if "esmfold2_ipsae_max" in d.columns else ("ipsae_max" if "ipsae_max" in d.columns else None)
        c_b2t = "esmfold2_ipsae_b2t" if "esmfold2_ipsae_b2t" in d.columns else ("ipsae_b2t" if "ipsae_b2t" in d.columns else None)
        c_t2b = "esmfold2_ipsae_t2b" if "esmfold2_ipsae_t2b" in d.columns else ("ipsae_t2b" if "ipsae_t2b" in d.columns else None)
        if not c_max:
            continue
        out = pd.DataFrame({"design_id": d["design_id"].astype(str)})
        out["v4_esm_source"] = src
        out["v4_esm_max"] = pd.to_numeric(d[c_max], errors="coerce")
        out["v4_esm_b2t"] = pd.to_numeric(d[c_b2t], errors="coerce") if c_b2t else np.nan
        out["v4_esm_t2b"] = pd.to_numeric(d[c_t2b], errors="coerce") if c_t2b else np.nan
        out["v4_esm_min"] = out[["v4_esm_b2t", "v4_esm_t2b"]].min(axis=1)
        out["v4_esm_iptm"] = pd.to_numeric(d["esmfold2_iptm"], errors="coerce") if "esmfold2_iptm" in d.columns else (pd.to_numeric(d["iptm"], errors="coerce") if "iptm" in d.columns else np.nan)
        for col in ["sequence", "length", "n_cys", "n_deamidation", "n_isomerization", "n_nxst_sequon", "esmfold2_n_il7_epitope_contacts", "esmfold2_n_glycan_clashes_8A"]:
            out[col] = d[col] if col in d.columns else np.nan
        # Locate CIF path
        cif_dir = p.parent / "esmfold2/structures"
        out["v4_esm_cif"] = out["design_id"].map(lambda x: str(cif_dir / f"{x}.cif") if (cif_dir / f"{x}.cif").exists() else "")
        rows.append(out)
    df = pd.concat(rows, ignore_index=True).dropna(subset=["design_id", "v4_esm_max"])
    # Prefer rows with cif present and non-null esm_min
    df["_prio"] = (df["v4_esm_cif"].str.len() > 0).astype(int) * 2 + df["v4_esm_min"].notna().astype(int)
    df = df.sort_values(["_prio", "v4_esm_max"], ascending=False).drop_duplicates(subset=["design_id"], keep="first").drop(columns=["_prio"])
    return df


def load_all_orth() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(ROOT / "runs/orthogonal_*/orthogonal_summary.csv"))):
        p = pathlib.Path(f)
        src = p.parent.name
        try:
            d = pd.read_csv(p)
        except Exception:
            continue
        if "design_id" not in d.columns:
            continue
        out = pd.DataFrame({"design_id": d["design_id"].astype(str)})
        out["v4_orth_source"] = src
        for col in [
            "protenix_ipsae_b2t", "protenix_ipsae_t2b", "protenix_ipsae_max", "protenix_iptm",
            "boltz2_ipsae_b2t", "boltz2_ipsae_t2b", "boltz2_ipsae_max", "boltz2_iptm",
        ]:
            out[f"v4_{col}"] = pd.to_numeric(d[col], errors="coerce") if col in d.columns else np.nan
        out["v4_ptx_min"] = out[["v4_protenix_ipsae_b2t", "v4_protenix_ipsae_t2b"]].min(axis=1)
        out["v4_ptx_max"] = out[["v4_protenix_ipsae_max", "v4_protenix_ipsae_b2t", "v4_protenix_ipsae_t2b"]].max(axis=1)
        out["v4_btz_min"] = out[["v4_boltz2_ipsae_b2t", "v4_boltz2_ipsae_t2b"]].min(axis=1)
        out["v4_btz_max"] = out[["v4_boltz2_ipsae_max", "v4_boltz2_ipsae_b2t", "v4_boltz2_ipsae_t2b"]].max(axis=1)
        out["_mtime"] = p.stat().st_mtime
        out["_complete"] = (out["v4_ptx_min"].notna() & out["v4_btz_min"].notna()).astype(int)
        rows.append(out)
    df = pd.concat(rows, ignore_index=True).dropna(subset=["design_id"])
    df = df.sort_values(["_complete", "_mtime"], ascending=False).drop_duplicates(subset=["design_id"], keep="first").drop(columns=["_complete", "_mtime"])
    return df


def load_all_chai() -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(ROOT / "runs/chai1_*/chai1_summary.csv"))):
        p = pathlib.Path(f)
        src = p.parent.name
        try:
            d = pd.read_csv(p)
        except Exception:
            continue
        if "design_id" not in d.columns or "chai1_iptm" not in d.columns:
            continue
        out = pd.DataFrame({"design_id": d["design_id"].astype(str)})
        out["v4_chai1_source"] = src
        out["v4_chai1_iptm"] = pd.to_numeric(d["chai1_iptm"], errors="coerce")
        out["v4_chai1_ptm"] = pd.to_numeric(d["chai1_ptm"], errors="coerce") if "chai1_ptm" in d.columns else np.nan
        out["v4_chai1_agg"] = pd.to_numeric(d["chai1_aggregate_score"], errors="coerce") if "chai1_aggregate_score" in d.columns else np.nan
        out["_mtime"] = p.stat().st_mtime
        out["_ok"] = out["v4_chai1_iptm"].notna().astype(int)
        rows.append(out)
    df = pd.concat(rows, ignore_index=True).dropna(subset=["design_id"])
    df = df.sort_values(["_ok", "_mtime"], ascending=False).drop_duplicates(subset=["design_id"], keep="first").drop(columns=["_ok", "_mtime"])
    return df


def load_pxdesign_server_metrics() -> Dict[str, dict]:
    lookup: Dict[str, dict] = {}
    sources = [
        ROOT / "runs/gen_pxdesign/pxdesign_all_800.csv",
        ROOT / "runs/esmfold2_pxdesign_b3/pxdesign_b3_all.csv",
        ROOT / "runs/gen_pxdesign/pxdesign_batch2_40.csv",
        ROOT / "runs/gen_pxdesign/pxdesign_batch1_40.csv",
    ]
    for p in sources:
        if not p.exists():
            continue
        try:
            d = pd.read_csv(p)
        except Exception:
            continue
        for _, r in d.iterrows():
            rec = {
                "pxd_af2_ipAE": pd.to_numeric(r.get("af2_ipAE", r.get("af2_ipae", np.nan)), errors="coerce"),
                "pxd_af2_plddt": pd.to_numeric(r.get("af2_plddt", np.nan), errors="coerce"),
                "pxd_af2_binder_rmsd": pd.to_numeric(r.get("af2_binder_pred_design_rmsd", np.nan), errors="coerce"),
                "pxd_af2_complex_rmsd": pd.to_numeric(r.get("af2_complex_pred_design_rmsd", np.nan), errors="coerce"),
                "pxd_ptx_ptm_binder": pd.to_numeric(r.get("ptx_ptm_binder", np.nan), errors="coerce"),
                "pxd_ptx_pred_design_rmsd": pd.to_numeric(r.get("ptx_pred_design_rmsd", np.nan), errors="coerce"),
                "pxd_AF2_IG_success": r.get("AF2-IG-success", np.nan),
                "pxd_Protenix_success": r.get("Protenix-success", np.nan),
                "pxd_orig_cif": str(r.get("orig_cif_path", "")) if pd.notna(r.get("orig_cif_path", np.nan)) else "",
            }
            for key_col in ("design_id", "short_id", "name"):
                val = r.get(key_col)
                if pd.notna(val):
                    k = str(val)
                    if k not in lookup:
                        lookup[k] = rec
    return lookup


def load_cloud_dev() -> Tuple[Dict[str, dict], Dict[str, float]]:
    venus: Dict[str, dict] = {}
    netsol: Dict[str, float] = {}
    cdir = ROOT / "runs/cloud_submissions_nov25"
    for fn, tm_col, sol_col in [
        ("venusg_top40.tsv", "tm_C", "sol_class"),
        ("venusg_wave2.tsv", "tm", "solubility"),
        ("venusg_harvest_20261126.tsv", "tm_C", "sol_class"),
    ]:
        p = cdir / fn
        if not p.exists():
            continue
        try:
            d = pd.read_csv(p, sep="\t")
        except Exception:
            continue
        for _, r in d.iterrows():
            did = str(r.get("design_id", "")).strip()
            if not did:
                continue
            tm = pd.to_numeric(r.get(tm_col, np.nan), errors="coerce")
            sol = r.get(sol_col, np.nan)
            if did not in venus or pd.isna(venus[did].get("v4_venusg_tm_C")):
                venus[did] = {"v4_venusg_tm_C": tm, "v4_venusg_sol": sol, "v4_venusg_src": fn}
    for fn in ["netsolp_top40.tsv", "netsolp_wave2_60.tsv", "netsolp_front5.tsv", "netsolp_l86_rank61.tsv"]:
        p = cdir / fn
        if not p.exists():
            continue
        try:
            d = pd.read_csv(p, sep="\t")
        except Exception:
            continue
        for _, r in d.iterrows():
            did = str(r.get("design_id", "")).strip()
            val = pd.to_numeric(r.get("predicted_solubility", np.nan), errors="coerce")
            if did and pd.notna(val) and did not in netsol:
                netsol[did] = float(val)
    return venus, netsol


def load_expanded_known_db() -> List[Tuple[str, str, str]]:
    """Return list of (known_id, source_name, sequence)."""
    records: List[Tuple[str, str, str]] = []
    seen_seqs: set = set()

    def add(kid: str, src: str, seq: str) -> None:
        s = str(seq).strip().upper()
        if not s or len(s) < 20 or not set(s).issubset(VALID_AA):
            return
        if s in seen_seqs:
            return
        seen_seqs.add(s)
        records.append((kid, src, s))

    # 1. Original novelty_db fastas
    for fp in sorted((ROOT / "data/novelty_db").glob("*.fasta")):
        for k, s in read_fasta(fp).items():
            add(k, f"novelty_db/{fp.name}", s)

    # 2. Claude IL-7Ra 90
    p = ROOT / "data/experimental/claude_il7ra/il7ra_90.csv"
    if p.exists():
        d = pd.read_csv(p)
        for _, r in d.iterrows():
            add(str(r.get("full_name", "")), "claude_il7ra", r.get("sequence", ""))

    # 3. Overath 2025 (171) — SeqB or SeqA (binders are shorter than 219aa target)
    p = ROOT / "data/experimental/overath_2025/il7ra_171.csv"
    if p.exists():
        d = pd.read_csv(p)
        for i, r in d.iterrows():
            for col in ("SeqA", "SeqB"):
                s = str(r.get(col, "")).strip().upper()
                if 30 <= len(s) <= 150:
                    add(f"overath_{i}_{col}", "overath_2025", s)

    # 4. ProteinBase IL-7R (96)
    p = ROOT / "data/experimental/proteinbase/il7r_96.csv"
    if p.exists():
        d = pd.read_csv(p)
        for _, r in d.iterrows():
            add(str(r.get("name", r.get("id", ""))), "proteinbase", r.get("sequence", ""))

    # 5. Blind-42 benchmark
    for k, s in read_fasta(ROOT / "data/benchmark/blind_42_sequences.fasta").items():
        add(k, "blind_42", s)

    # 6. Cao 2022 yeast screen (14,999 seqs)
    p = ROOT / "data/experimental/cao2022/il7ra_yeast_screen.csv"
    if p.exists():
        d = pd.read_csv(p, usecols=["description", "sequence"])
        for _, r in d.iterrows():
            add(str(r.get("description", "")), "cao2022", r.get("sequence", ""))

    return records


def audit_novelty_fast(candidates: List[Tuple[str, str]], known_db: List[Tuple[str, str, str]]) -> pd.DataFrame:
    """Fast 4-mer indexed + exact global alignment novelty check against full expanded DB (~15.5k seqs)."""
    # Build 4-mer inverted index over known_db
    kmer_idx: Dict[str, List[int]] = defaultdict(list)
    for idx, (_, _, seq) in enumerate(known_db):
        kmers = {seq[i : i + 4] for i in range(len(seq) - 3)}
        for km in kmers:
            kmer_idx[km].append(idx)

    # Always also check all non-cao2022 sequences (~450) exhaustively
    always_check = {idx for idx, (_, src, _) in enumerate(known_db) if src != "cao2022"}
    al = make_aligner()

    rows = []
    for cid, cseq in candidates:
        hits: Dict[int, int] = defaultdict(int)
        q_kmers = {cseq[i : i + 4] for i in range(len(cseq) - 3)}
        for km in q_kmers:
            for idx in kmer_idx.get(km, ()):
                hits[idx] += 1
        # Select top 80 cao2022 candidates by shared 4-mers + all non-cao2022
        top_cao = sorted([i for i in hits if i not in always_check and hits[i] >= 3], key=lambda i: hits[i], reverse=True)[:80]
        check_indices = list(always_check) + top_cao

        best_ident_cov80 = 0.0
        best_cov = 0.0
        best_kid = ""
        best_src = ""
        best_global = 0.0
        cross_team_exact = False

        for idx in check_indices:
            kid, src, kseq = known_db[idx]
            if cseq == kseq:
                best_ident_cov80 = 1.0
                best_cov = 1.0
                best_global = 1.0
                best_kid = kid
                best_src = src
                cross_team_exact = True
                break
            g_id = global_identity(al, cseq, kseq)
            if g_id > best_global:
                best_global = g_id
            cov, ident = official_cov_ident(al, cseq, kseq)
            if cov > 0.90 and ident >= 0.999:
                cross_team_exact = True
            if cov >= 0.80 and ident > best_ident_cov80:
                best_ident_cov80 = ident
                best_cov = cov
                best_kid = kid
                best_src = src

        rows.append(
            {
                "design_id": cid,
                "length": len(cseq),
                "expanded_max_ident_cov80": round(best_ident_cov80, 4),
                "expanded_matched_cov": round(best_cov, 4),
                "expanded_max_global_ident": round(best_global, 4),
                "expanded_closest_known": best_kid,
                "expanded_closest_source": best_src,
                "pass_official_70": best_ident_cov80 <= 0.70,
                "pass_cross_team_100": not cross_team_exact,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    master_path = ROOT / "runs/master_leaderboard_v3/master_ranked_v3.csv"
    df_m = pd.read_csv(master_path)
    assert len(df_m) == 528, f"Expected 528 master rows, got {len(df_m)}"

    df_esm = load_all_esm()
    df_orth = load_all_orth()
    df_chai = load_all_chai()
    pxd_lookup = load_pxdesign_server_metrics()
    venus_map, netsol_map = load_cloud_dev()

    # Merge into read-only v4
    v4 = df_m.copy()
    v4["design_id"] = v4["design_id"].astype(str)
    v4 = v4.merge(
        df_esm[["design_id", "v4_esm_source", "v4_esm_max", "v4_esm_b2t", "v4_esm_t2b", "v4_esm_min", "v4_esm_cif"]],
        on="design_id",
        how="left",
    )
    v4 = v4.merge(df_orth, on="design_id", how="left")
    v4 = v4.merge(df_chai, on="design_id", how="left")

    # Fill fallbacks from original master columns if any
    v4["v4_ptx_max_final"] = v4["v4_ptx_max"].fillna(v4["protenix_ipsae_max"])
    v4["v4_btz_max_final"] = v4["v4_btz_max"].fillna(v4["boltz2_ipsae_max"])
    v4["v4_chai1_iptm_final"] = v4["v4_chai1_iptm"].fillna(v4["chai1_iptm"])
    v4["v4_min3_ipsae"] = v4[["v4_esm_min", "v4_ptx_min", "v4_btz_min"]].min(axis=1)
    v4["v4_min4_with_chai"] = v4[["v4_esm_min", "v4_ptx_min", "v4_btz_min", "v4_chai1_iptm_final"]].min(axis=1)

    # Attach PXDesign server metrics (self or parent)
    pxd_cols = [
        "pxd_af2_ipAE", "pxd_af2_plddt", "pxd_af2_binder_rmsd", "pxd_af2_complex_rmsd",
        "pxd_ptx_ptm_binder", "pxd_ptx_pred_design_rmsd", "pxd_AF2_IG_success", "pxd_Protenix_success",
    ]
    pxd_rows = []
    for did in v4["design_id"]:
        if did in pxd_lookup:
            rec = dict(pxd_lookup[did])
            rec["pxd_metric_scope"] = "self"
        elif "__" in did and did.split("__", 1)[0] in pxd_lookup:
            rec = dict(pxd_lookup[did.split("__", 1)[0]])
            rec["pxd_metric_scope"] = "parent"
        else:
            rec = {c: np.nan for c in pxd_cols}
            rec["pxd_metric_scope"] = ""
        pxd_rows.append(rec)
    v4 = pd.concat([v4, pd.DataFrame(pxd_rows)[["pxd_metric_scope"] + pxd_cols]], axis=1)

    # Attach latest cloud VenusG / NetSolP
    v4["v4_venusg_tm_C"] = v4["venusg_tm_C"].fillna(v4["design_id"].map(lambda x: venus_map.get(x, {}).get("v4_venusg_tm_C", np.nan)))
    v4["v4_venusg_sol"] = v4["venusg_sol_class"].fillna(v4["design_id"].map(lambda x: venus_map.get(x, {}).get("v4_venusg_sol", np.nan)))
    v4["v4_netsolp"] = v4["netsolp_solubility"].fillna(v4["design_id"].map(lambda x: netsol_map.get(x, np.nan)))

    # Mark strict clean + 4-model gate and newly_unlocked
    v4["pass_strict_clean_4m"] = (
        (v4["cys_count"] == 0)
        & (v4["chem_hotspot_count"] == 0)
        & (v4["n_glycan_clashes_8A"] == 0)
        & (v4["n_il7_epitope_contacts"] >= 8)
        & (v4["pass_length_40_100"] == True)
        & (v4["valid_aa"] == True)
        & (v4["max_known_identity_cov80"].fillna(0) <= 0.70)
        & (v4["v4_ptx_min"] >= 0.75)
        & (v4["v4_btz_min"] >= 0.75)
        & (v4["v4_chai1_iptm_final"] >= 0.60)
    )
    v4["newly_unlocked"] = v4["pass_strict_clean_4m"] & (
        v4["protenix_ipsae_max"].isna() | v4["boltz2_ipsae_max"].isna() | v4["chai1_iptm"].isna()
    )

    v4_out = OUT_V4 / "master_joined_v4.csv"
    v4.to_csv(v4_out, index=False)

    # Verify hard acceptance criteria
    n_esm = int(v4["esmfold2_ipsae"].notna().sum())
    n_ptx = int(v4["v4_ptx_min"].notna().sum())
    n_btz = int(v4["v4_btz_min"].notna().sum())
    n_chai = int(v4["v4_chai1_iptm_final"].notna().sum())
    clean4 = v4[v4["pass_strict_clean_4m"]].copy()
    print(f"[P0-V4] master_joined_v4.csv written: rows={len(v4)}, ESM={n_esm}/528, PTX_min={n_ptx}/528, BTZ_min={n_btz}/528, Chai={n_chai}/528")
    print(f"[P0-V4] pass_strict_clean_4m: {len(clean4)} designs across {clean4['cluster_id'].nunique()} distinct clusters")

    # Select best representative per cluster (sorted by esmfold2_ipsae desc, chai desc, v4_min3 desc)
    cluster_sizes = clean4.groupby("cluster_id")["design_id"].count().to_dict()
    rep51 = (
        clean4.sort_values(["esmfold2_ipsae", "v4_chai1_iptm_final", "v4_min3_ipsae"], ascending=False)
        .groupby("cluster_id", as_index=False)
        .first()
        .sort_values(["esmfold2_ipsae", "v4_chai1_iptm_final"], ascending=False)
        .reset_index(drop=True)
    )
    rep51["cluster_passing_n"] = rep51["cluster_id"].map(cluster_sizes)
    rep51["needs_af2ig_self"] = rep51["pxd_metric_scope"] != "self"
    rep51["needs_ptx_binder_ptm_self"] = rep51["pxd_metric_scope"] != "self"
    rep51["needs_chai_extra_seed"] = rep51["v4_chai1_iptm_final"] < 0.75
    rep51["needs_btz_extra_seed"] = rep51["v4_btz_min"] < 0.83
    rep51["needs_venusg"] = rep51["v4_venusg_tm_C"].isna()
    rep51["needs_netsolp"] = rep51["v4_netsolp"].isna()

    print(
        f"[P0-51] Distinct passing clusters={len(rep51)}, newly_unlocked={int(rep51['newly_unlocked'].sum())}, "
        f"needs_af2ig_self={int(rep51['needs_af2ig_self'].sum())}, needs_venusg={int(rep51['needs_venusg'].sum())}, "
        f"needs_chai_seed(<0.75)={int(rep51['needs_chai_extra_seed'].sum())}, needs_btz_seed(<0.83)={int(rep51['needs_btz_extra_seed'].sum())}"
    )

    # Expanded novelty audit on the 51 cluster reps against ALL known IL-7Ra DBs
    print("[P0-NOVELTY] Loading expanded known IL-7Ra database...")
    known_db = load_expanded_known_db()
    src_counts = defaultdict(int)
    for _, src, _ in known_db:
        src_counts[src] += 1
    print(f"[P0-NOVELTY] Total unique known sequences={len(known_db)}, breakdown={dict(src_counts)}")

    cand_list = list(zip(rep51["design_id"].astype(str), rep51["sequence"].astype(str)))
    nov_df = audit_novelty_fast(cand_list, known_db)
    nov_df.to_csv(OUT_PORT / "novelty_expanded_audit.tsv", sep="\t", index=False)
    print(
        f"[P0-NOVELTY] 51 reps: pass_official_70={int(nov_df['pass_official_70'].sum())}/{len(nov_df)}, "
        f"pass_cross_team_100={int(nov_df['pass_cross_team_100'].sum())}/{len(nov_df)}, "
        f"max_ident_cov80={nov_df['expanded_max_ident_cov80'].max():.4f}"
    )

    # Merge novelty back into manifest_51 (without raw sequence column in TSV!)
    rep51_m = rep51.merge(nov_df.drop(columns=["length"]), on="design_id", how="left")
    manifest_cols = [
        "rank", "cluster_id", "cluster_passing_n", "design_id", "route", "length",
        "esmfold2_ipsae", "v4_esm_min", "v4_ptx_min", "v4_btz_min", "v4_chai1_iptm_final",
        "v4_min3_ipsae", "v4_min4_with_chai", "physics_score",
        "pyr_sc_value", "pyr_dG", "dev_monomer_sap_per_res", "dev_surface_hydrophobic_frac",
        "v4_venusg_tm_C", "v4_venusg_sol", "v4_netsolp",
        "pxd_metric_scope", "pxd_af2_ipAE", "pxd_af2_plddt", "pxd_af2_binder_rmsd",
        "pxd_af2_complex_rmsd", "pxd_ptx_ptm_binder", "pxd_ptx_pred_design_rmsd",
        "expanded_max_ident_cov80", "expanded_closest_source", "pass_official_70", "pass_cross_team_100",
        "newly_unlocked", "needs_af2ig_self", "needs_chai_extra_seed", "needs_btz_extra_seed",
        "needs_venusg", "needs_netsolp", "v4_esm_cif",
    ]
    manifest_cols = [c for c in manifest_cols if c in rep51_m.columns]
    rep51_m[manifest_cols].to_csv(OUT_PORT / "manifest_51.tsv", sep="\t", index=False)
    write_fasta(OUT_PORT / "manifest_51.fasta", cand_list)
    # Also write FASTA for the missing VenusG clusters
    missing_v = rep51_m[rep51_m["needs_venusg"]]
    write_fasta(
        OUT_PORT / "manifest_51_missing_venusg.fasta",
        list(zip(missing_v["design_id"].astype(str), missing_v["sequence"].astype(str))),
    )
    print(f"[P0-51] Wrote manifest_51.tsv, manifest_51.fasta, manifest_51_missing_venusg.fasta ({len(missing_v)} seqs)")

    # Pairwise identity matrix check among the 51 cluster reps
    al = make_aligner()
    max_pair_id = 0.0
    over_50_pairs = []
    seqs51 = list(rep51_m["sequence"].astype(str))
    ids51 = list(rep51_m["design_id"].astype(str))
    for i in range(len(seqs51)):
        for j in range(i + 1, len(seqs51)):
            gid = global_identity(al, seqs51[i], seqs51[j])
            if gid > max_pair_id:
                max_pair_id = gid
            if gid >= 0.50:
                over_50_pairs.append((ids51[i], ids51[j], round(gid, 4)))
    print(f"[P0-51] Pairwise identity check among 51 reps: max={max_pair_id:.4f}, pairs>=0.50: {len(over_50_pairs)}")
    if over_50_pairs:
        print("  Pairs >= 0.50:", over_50_pairs[:10])

    # Outsider triage: scan all unique ESMFold2 designs outside master_ranked_v3 (excluding experimental/literature benchmarks)
    master_ids = set(v4["design_id"])
    exclude_srcs = {"esmfold2_experimental_labeled", "esmfold2_literature_ipsae_repro", "esmfold2_blind42"}
    out_esm = df_esm[(~df_esm["design_id"].isin(master_ids)) & (~df_esm["v4_esm_source"].isin(exclude_srcs))].copy()
    out_esm = out_esm.merge(df_orth[["design_id", "v4_ptx_min", "v4_btz_min"]], on="design_id", how="left")
    out_esm = out_esm.merge(df_chai[["design_id", "v4_chai1_iptm"]], on="design_id", how="left")

    # Apply P0 outsider promotion criteria: ESM >= 0.85, clean hard gates, distinct cluster (<0.50 id to all 51 reps)
    out_esm["chem_sum"] = (
        out_esm["n_deamidation"].fillna(99) + out_esm["n_isomerization"].fillna(99) + out_esm["n_nxst_sequon"].fillna(99)
    )
    cand_out = out_esm[
        (out_esm["v4_esm_max"] >= 0.85)
        & (out_esm["n_cys"] == 0)
        & (out_esm["chem_sum"] == 0)
        & (out_esm["esmfold2_n_glycan_clashes_8A"] == 0)
        & (out_esm["esmfold2_n_il7_epitope_contacts"] >= 8)
        & (out_esm["length"] >= 40)
        & (out_esm["length"] <= 100)
    ].copy()
    print(f"[P0-OUTSIDER] Outside master_v3 passing ESM>=0.85 + clean gates: {len(cand_out)} designs")

    triage_rows = []
    promoted: List[Tuple[str, str]] = []
    promoted_seqs: List[str] = []
    for _, r in cand_out.sort_values("v4_esm_max", ascending=False).iterrows():
        s = str(r["sequence"]).strip().upper()
        if not s or not set(s).issubset(VALID_AA):
            continue
        max_id_51 = max(global_identity(al, s, ref) for ref in seqs51)
        is_new_cluster = max_id_51 < 0.50
        # Also deduplicate among promoted outsiders
        if is_new_cluster and promoted_seqs:
            max_id_prom = max(global_identity(al, s, ref) for ref in promoted_seqs)
            if max_id_prom >= 0.50:
                is_new_cluster = False
        action = "PROMOTE" if (is_new_cluster and len(promoted) < 10) else ("SAME_CLUSTER_AS_51" if max_id_51 >= 0.50 else "CAP_10_OR_DUP")
        if action == "PROMOTE":
            promoted.append((str(r["design_id"]), s))
            promoted_seqs.append(s)
        triage_rows.append(
            {
                "design_id": str(r["design_id"]),
                "esm_source": r["v4_esm_source"],
                "length": int(r["length"]),
                "esm_max": round(float(r["v4_esm_max"]), 4),
                "ptx_min": round(float(r["v4_ptx_min"]), 4) if pd.notna(r["v4_ptx_min"]) else np.nan,
                "btz_min": round(float(r["v4_btz_min"]), 4) if pd.notna(r["v4_btz_min"]) else np.nan,
                "chai1_iptm": round(float(r["v4_chai1_iptm"]), 4) if pd.notna(r["v4_chai1_iptm"]) else np.nan,
                "max_ident_to_51": round(max_id_51, 4),
                "decision": action,
            }
        )
    df_tri = pd.DataFrame(triage_rows)
    df_tri.to_csv(OUT_PORT / "outsider_triage.tsv", sep="\t", index=False)
    if promoted:
        write_fasta(OUT_PORT / "outsider_promote.fasta", promoted)
    print(f"[P0-OUTSIDER] Triage complete: total_evaluated={len(df_tri)}, PROMOTED_NEW_CLUSTERS={len(promoted)}")
    if len(df_tri):
        print(df_tri["decision"].value_counts().to_dict())

    # Route & length breakdown of the 51 clusters
    print("\n=== 51 CLUSTERS ROUTE BREAKDOWN ===")
    print(rep51_m["route"].value_counts().to_string())
    print("\n=== 51 CLUSTERS LENGTH BANDS ===")
    bins = pd.cut(rep51_m["length"], bins=[0, 70, 80, 90, 120], labels=["<=70", "71-80", "81-90", ">=91"])
    print(bins.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
