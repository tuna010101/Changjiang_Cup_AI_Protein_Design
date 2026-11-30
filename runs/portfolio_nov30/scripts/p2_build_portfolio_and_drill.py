#!/usr/bin/env python3
"""P2 public-slate builder. CPU only. Sequences never go to stdout or logs.

Merges whatever P1 files exist, marks the run partial when a protocol is short,
and solves 6/8/6 vs 8/8/4 vs free with scipy.optimize.milp. Safe to rerun after
later seeds land; missing inputs are left blank rather than filled with zero.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Align
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path("/root/autodl-tmp/changjiang")
PORT = ROOT / "runs/portfolio_nov30"
V4 = ROOT / "runs/leaderboard_v4_readonly/master_joined_v4.csv"
MANIFEST = PORT / "manifest_51.tsv"
FASTA = PORT / "p1_pool_53.fasta"
AUDIT = PORT / "novelty_expanded_audit.tsv"
MULTIPDB = PORT / "multi_pdb_panel/multipdb_candidate_summary_53.tsv"
AF2 = PORT / "p1_af2ig/af2ig_summary.csv"
TRUE_AF2IG = PORT / "p1_af2ig_true_ig/af2ig_true_summary.csv"
OUTSIDER_TRIAGE = PORT / "outsider_triage.tsv"
MD = PORT / "p1_md_openmm/md_summary.csv"
PACK = PORT / "pack_drill"

OUTSIDER_META = {
    "t3c016__r2step_2": ("16", "Directed Evolution", "PXDesign"),
    "c036__mpnn_surf_8": ("36", "Directed Evolution", "PXDesign"),
}

TAUS = (0.8299, 0.8434, 0.8884)
TAU_TAG = {0.8299: "08299", 0.8434: "08434", 0.8884: "08884"}
PTX_THR, BTZ_THR, CHAI_THR = 0.75, 0.75, 0.60
AA20 = set("ACDEFGHIKLMNPQRSTVWY")
FAMILY_CAP0 = 10
N_SLATE, N_ALT = 20, 8
MUTEX_CLUSTERS = ("6", "178")
CST = timezone(timedelta(hours=8))


def nice10() -> None:
    try:
        os.nice(10)
    except OSError:
        pass


def fnum(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    s = str(v).strip()
    if s == "" or s.lower() in {"nan", "none", "na"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def as_bool(v) -> bool:
    return str(v).strip().lower() in {"1", "true", "t", "yes", "y"}


def cluster_key(v) -> str:
    x = fnum(v) if not isinstance(v, (int, np.integer)) else float(v)
    if x is None:
        s = "" if v is None else str(v).strip()
        return "" if s.lower() in {"", "nan", "none"} else s
    return str(int(x))


def read_table(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    sep = "\t" if path.suffix.lower() in {".tsv", ".txt"} else ","
    df = pd.read_csv(path, sep=sep)
    drop = [c for c in df.columns if str(c).lower() == "sequence"]
    return df.drop(columns=drop)


def read_fasta(path: Path):
    order, seqs, buf, name = [], {}, [], None
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                seqs[name] = "".join(buf)
            name = line[1:].split()[0]
            order.append(name)
            buf = []
        else:
            buf.append(line)
    if name is not None:
        seqs[name] = "".join(buf)
    return order, seqs


def make_aligner():
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.match_score = 1.0
    al.mismatch_score = 0.0
    al.open_gap_score = -1.0
    al.extend_gap_score = -0.5
    return al


def global_identity(al, s1: str, s2: str) -> float:
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0
    if min(len(s1), len(s2)) / max(len(s1), len(s2)) < 0.35:
        return 0.0
    aln = al.align(s1, s2)[0]
    matches = 0
    for (a0, a1), (b0, b1) in zip(aln.aligned[0], aln.aligned[1]):
        for i, j in zip(range(a0, a1), range(b0, b1)):
            if s1[i] == s2[j]:
                matches += 1
    return matches / max(len(s1), len(s2))


def origin_family(design_id: str, route: str) -> str:
    did = design_id or ""
    low = did.lower()
    rt = (route or "").lower()
    if "rfd3" in low or "rfd3" in rt or "rfdiffusion" in rt:
        return "Other"
    if low.startswith("boltz2_") or low.startswith("boltz_") or "mosaic-boltz" in rt or "mosaic_boltz" in rt:
        return "Mosaic-Boltz2"
    if "protenix" in low or "mosaic-protenix" in rt or "mosaic_protenix" in rt:
        return "Mosaic-Protenix"
    if re.search(r"_l\d+_s\d+", low) or "bindcraft" in rt:
        return "BindCraft"
    if "_rank_" in low or low.startswith("run_0_il7ra") or "pxdesign" in rt:
        return "PXDesign"
    return "Unknown"


def backbone_of(design_id: str) -> str:
    s = re.sub(r"__(?:mpnn|ng|hot).*$", "", design_id)
    s = re.sub(r"__N\d+[A-Z]$", "", s)
    return s


def dir_min(row, prefix: str):
    vals = [fnum(row.get(f"{prefix}_ipsae_b2t")), fnum(row.get(f"{prefix}_ipsae_t2b"))]
    vals = [v for v in vals if v is not None]
    if vals:
        return min(vals)
    return fnum(row.get(f"{prefix}_ipsae_max"))


def median(xs):
    if not xs:
        return None
    return float(np.median(np.asarray(xs, dtype=float)))


def sample_std(xs):
    if len(xs) < 2:
        return None
    return float(np.std(np.asarray(xs, dtype=float), ddof=1))


def midrank_pct(values: dict) -> dict:
    items = [(k, v) for k, v in values.items() if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not items:
        return {}
    vals = np.array([v for _, v in items], dtype=float)
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(len(vals), dtype=float)
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        # average rank, 1-based, of the tied block
        avg = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    n = float(len(vals))
    return {items[k][0]: (ranks[k] - 0.5) / n for k in range(len(items))}


def pct_high(store, ids, getter):
    raw = {}
    for i in ids:
        v = getter(i)
        if v is not None:
            raw[i] = v
    return midrank_pct(raw)


def load_esm(order):
    by = {i: {} for i in order}
    clean = {i: {"cys": [], "gly": [], "epi": []} for i in order}
    found = []
    for s in range(5):
        path = PORT / f"p1_esm_s{s}" / "esmfold2_summary.csv"
        if not path.is_file():
            continue
        found.append(s)
        df = read_table(path)
        seen = set()
        for rec in df.to_dict("records"):
            did = str(rec.get("design_id", "")).strip()
            if did not in by or did in seen:
                continue
            seen.add(did)
            ip = fnum(rec.get("esmfold2_ipsae_max"))
            if ip is None:
                ip = fnum(rec.get("esmfold2_ipsae"))
            if ip is not None:
                by[did][s] = ip
            for src, dst in (
                ("n_cys", "cys"),
                ("esmfold2_n_glycan_clashes_8A", "gly"),
                ("esmfold2_n_il7_epitope_contacts", "epi"),
            ):
                v = fnum(rec.get(src))
                if v is not None:
                    clean[did][dst].append(v)
    return by, clean, found


def load_orth_chai(order, manifest_rows):
    ptx = {i: {} for i in order}
    btz = {i: {} for i in order}
    chai = {i: {} for i in order}
    for did, rec in manifest_rows.items():
        if did not in ptx:
            continue
        pv, bv, cv = fnum(rec.get("v4_ptx_min")), fnum(rec.get("v4_btz_min")), fnum(rec.get("v4_chai1_iptm_final"))
        if pv is not None:
            ptx[did][0] = pv
        if bv is not None:
            btz[did][0] = bv
        if cv is not None:
            chai[did][0] = cv
    c036_orth = PORT / "p1_c036_s0" / "orthogonal_summary.csv"
    c036_chai = PORT / "p1_c036_s0" / "chai1_summary.csv"
    if c036_orth.is_file():
        for rec in read_table(c036_orth).to_dict("records"):
            did = str(rec.get("design_id", "")).strip()
            if did not in ptx:
                continue
            pv, bv = dir_min(rec, "protenix"), dir_min(rec, "boltz2")
            if pv is not None:
                ptx[did][0] = pv
            if bv is not None:
                btz[did][0] = bv
    if c036_chai.is_file():
        for rec in read_table(c036_chai).to_dict("records"):
            did = str(rec.get("design_id", "")).strip()
            if did not in chai:
                continue
            if "status" in rec and str(rec.get("status", "")).strip().lower() not in {"", "ok", "nan"}:
                continue
            cv = fnum(rec.get("chai1_iptm"))
            if cv is not None:
                chai[did][0] = cv
    if OUTSIDER_TRIAGE.is_file():
        for rec in read_table(OUTSIDER_TRIAGE).to_dict("records"):
            did = str(rec.get("design_id", "")).strip()
            if did not in ptx:
                continue
            if 0 not in ptx[did]:
                pv = fnum(rec.get("ptx_min"))
                if pv is not None:
                    ptx[did][0] = pv
            if 0 not in btz[did]:
                bv = fnum(rec.get("btz_min"))
                if bv is not None:
                    btz[did][0] = bv
            if 0 not in chai[did]:
                cv = fnum(rec.get("chai1_iptm"))
                if cv is not None:
                    chai[did][0] = cv
    present_orth, present_chai = [], []
    for s, folder in ((1, "p1_orth_s1"), (2, "p1_orth_s2")):
        path = PORT / folder / "orthogonal_summary.csv"
        if not path.is_file():
            continue
        present_orth.append(s)
        seen = set()
        for rec in read_table(path).to_dict("records"):
            did = str(rec.get("design_id", "")).strip()
            if did not in ptx or did in seen:
                continue
            seen.add(did)
            pv, bv = dir_min(rec, "protenix"), dir_min(rec, "boltz2")
            if pv is not None:
                ptx[did][s] = pv
            if bv is not None:
                btz[did][s] = bv
    for s, folder in ((1, "p1_chai_s1"), (2, "p1_chai_s2")):
        path = PORT / folder / "chai1_summary.csv"
        if not path.is_file():
            continue
        present_chai.append(s)
        seen = set()
        for rec in read_table(path).to_dict("records"):
            did = str(rec.get("design_id", "")).strip()
            if did not in chai or did in seen:
                continue
            if "status" in rec and str(rec.get("status", "")).strip().lower() not in {"", "ok", "nan"}:
                continue
            seen.add(did)
            cv = fnum(rec.get("chai1_iptm"))
            if cv is not None:
                chai[did][s] = cv
    return ptx, btz, chai, present_orth, present_chai


def model_stats(seed_map, thr):
    xs = [seed_map[s] for s in sorted(seed_map)]
    pc = sum(1 for v in xs if v + 1e-12 >= thr)
    return {
        "n": len(xs),
        "med": median(xs),
        "worst": min(xs) if xs else None,
        "mean": float(np.mean(xs)) if xs else None,
        "min": min(xs) if xs else None,
        "pass_cnt": pc,
    }


def majority(pass_cnt: int, n_obs: int, allow_single: bool) -> bool:
    if n_obs <= 0 or pass_cnt <= 0:
        return False
    if n_obs == 1:
        return bool(allow_single and pass_cnt >= 1)
    return (pass_cnt / n_obs) + 1e-12 >= (2.0 / 3.0) and pass_cnt >= min(2, n_obs)


def jeffreys(h: int, n_trials_plus: int) -> float:
    return (h + 0.5) / float(n_trials_plus)


def assemble():
    order, seqs = read_fasta(FASTA)
    if len(order) != len(set(order)):
        raise SystemExit("duplicate fasta ids")
    man = read_table(MANIFEST)
    man_rows = {str(r["design_id"]).strip(): r for r in man.to_dict("records")}
    v4 = read_table(V4)
    v4_keep = [c for c in (
        "design_id", "route", "cluster_id", "length", "cys_count", "chem_hotspot_count",
        "n_glycan_clashes_8A", "n_il7_epitope_contacts", "valid_aa", "physics_score",
        "chai1_iptm",
    ) if c in v4.columns]
    v4 = v4[v4_keep].drop_duplicates("design_id", keep="first")
    v4_rows = {str(r["design_id"]).strip(): r for r in v4.to_dict("records")}
    audit = read_table(AUDIT)
    audit_rows = {str(r["design_id"]).strip(): r for r in audit.to_dict("records")}
    mp = read_table(MULTIPDB)
    mp_rows = {}
    if mp is not None:
        mp_rows = {str(r["design_id"]).strip(): r for r in mp.to_dict("records")}
    af2 = read_table(AF2)
    af2_rows = {}
    if af2 is not None:
        for r in af2.to_dict("records"):
            did = str(r.get("design_id", "")).strip()
            if not did or did in af2_rows:
                continue
            if "status" in r and str(r.get("status", "")).strip().lower() not in {"", "ok", "nan"}:
                continue
            af2_rows[did] = r
    true_ig = read_table(TRUE_AF2IG)
    true_ig_rows = {}
    if true_ig is not None:
        for r in true_ig.to_dict("records"):
            did = str(r.get("design_id", "")).strip()
            if not did or did in true_ig_rows:
                continue
            if "status" in r and str(r.get("status", "")).strip().lower() not in {"", "ok", "nan"}:
                continue
            true_ig_rows[did] = r
    md = read_table(MD)
    md_rows = {}
    if md is not None and "design_id" in md.columns:
        md_rows = {str(r["design_id"]).strip(): r for r in md.to_dict("records")}
    esm, clean, esm_seeds = load_esm(order)
    ptx, btz, chai, orth_seeds, chai_seeds = load_orth_chai(order, man_rows)
    rows = []
    for did in order:
        seq = seqs[did]
        m = man_rows.get(did, {})
        g = v4_rows.get(did, {})
        route = str(m.get("route") or g.get("route") or (mp_rows.get(did, {}) or {}).get("route") or "")
        cl = cluster_key(m.get("cluster_id") if m else g.get("cluster_id"))
        if cl == "" and did in mp_rows:
            cl = cluster_key(mp_rows[did].get("cluster_id"))
        if did in OUTSIDER_META:
            om_cl, om_rt, _om_fam = OUTSIDER_META[did]
            if not cl:
                cl = om_cl
            if not route:
                route = om_rt
        length = len(seq)
        esm_vals = [esm[did][s] for s in sorted(esm[did])]
        st = sample_std(esm_vals)
        mean = float(np.mean(esm_vals)) if esm_vals else None
        hits, hits14 = {}, {}
        for tau in TAUS:
            hits[tau] = sum(1 for v in esm_vals if v + 1e-12 >= tau)
            hits14[tau] = sum(1 for s, v in esm[did].items() if s != 0 and v + 1e-12 >= tau)
        n14 = sum(1 for s in esm[did] if s != 0)
        ps = model_stats(ptx[did], PTX_THR)
        bs = model_stats(btz[did], BTZ_THR)
        cs = model_stats(chai[did], CHAI_THR)
        cys_v4 = fnum(g.get("cys_count"))
        chem = fnum(g.get("chem_hotspot_count"))
        gly_v4 = fnum(g.get("n_glycan_clashes_8A"))
        epi_v4 = fnum(g.get("n_il7_epitope_contacts"))
        cys_esm = max(clean[did]["cys"]) if clean[did]["cys"] else None
        gly_esm = max(clean[did]["gly"]) if clean[did]["gly"] else None
        epi_esm = median(clean[did]["epi"])
        reasons = []
        pass_len = 40 <= length <= 100
        pass_aa = length > 0 and set(seq) <= AA20 and "C" not in seq
        if not pass_len:
            reasons.append("length")
        if not pass_aa:
            reasons.append("aa")
        pass_cys = True
        if cys_v4 is None and cys_esm is None:
            pass_cys = False
            reasons.append("cys_missing")
        elif (cys_v4 or 0) > 0 or (cys_esm or 0) > 0:
            pass_cys = False
            reasons.append("cys")
        if chem is None:
            chem = float(
                len(re.findall(r"N[GS]", seq))
                + len(re.findall(r"D[GS]", seq))
                + len(re.findall(r"N[^P][ST]", seq))
            )
        pass_chem = chem == 0
        if not pass_chem:
            reasons.append("chem_hotspot")
        pass_gly = True
        if gly_v4 is None and gly_esm is None:
            pass_gly = False
            reasons.append("glycan_missing")
        elif (gly_v4 or 0) > 0 or (gly_esm or 0) > 0:
            pass_gly = False
            reasons.append("glycan")
        epi_obs = [v for v in (epi_v4, epi_esm) if v is not None]
        pass_epi = bool(epi_obs) and min(epi_obs) + 1e-12 >= 8
        if not pass_epi:
            reasons.append("epitope" if epi_obs else "epitope_missing")
        au = audit_rows.get(did)
        if au is None:
            pass_nov, pass_x = False, False
            reasons.append("novelty_pending")
            nov_id, nov_cov = None, None
        else:
            pass_nov = as_bool(au.get("pass_official_70"))
            pass_x = as_bool(au.get("pass_cross_team_100"))
            nov_id = fnum(au.get("expanded_max_ident_cov80"))
            nov_cov = fnum(au.get("expanded_matched_cov"))
            if not pass_nov:
                reasons.append("novelty_70")
            if not pass_x:
                reasons.append("cross_team")
            if nov_id is not None and nov_id > 0.70 + 1e-12:
                pass_nov = False
                if "novelty_70" not in reasons:
                    reasons.append("novelty_70")
        hard = pass_len and pass_aa and pass_cys and pass_chem and pass_gly and pass_epi and pass_nov and pass_x
        fam = OUTSIDER_META[did][2] if did in OUTSIDER_META else origin_family(did, route)
        mp_r = mp_rows.get(did, {})
        md_r = md_rows.get(did, {})
        tig_r = true_ig_rows.get(did, {})
        flags = []
        if len(esm[did]) < 5:
            flags.append("esm")
        if len(ptx[did]) < 3 or len(btz[did]) < 3:
            flags.append("orth")
        if len(chai[did]) < 3:
            flags.append("chai")
        if did not in af2_rows:
            flags.append("af2")
        if did not in md_rows:
            flags.append("md")
        row = {
            "design_id": did,
            "cluster_id": cl if cl else f"solo:{did}",
            "cluster_raw": cl,
            "route": route,
            "origin_family": fam,
            "backbone_id": backbone_of(did),
            "length": length,
            "esm_n_seeds": len(esm[did]),
            "esm_min": min(esm_vals) if esm_vals else None,
            "esm_mean": mean,
            "esm_std": st,
            "esm_mean_minus_sd": None if mean is None or st is None else mean - st,
            "v4_esm_ipsae": fnum(m.get("esmfold2_ipsae")),
            "v4_esm_min": fnum(m.get("v4_esm_min")),
            "physics_score": fnum(m.get("physics_score")) if m else fnum(g.get("physics_score")),
            "ptx_n": ps["n"],
            "ptx_min_med": ps["med"],
            "ptx_min_worst": ps["worst"],
            "ptx_pass_cnt": ps["pass_cnt"],
            "btz_n": bs["n"],
            "btz_min_med": bs["med"],
            "btz_min_worst": bs["worst"],
            "btz_pass_cnt": bs["pass_cnt"],
            "chai_n": cs["n"],
            "chai_med": cs["med"],
            "chai_mean": cs["mean"],
            "chai_min": cs["min"],
            "chai_pass_cnt": cs["pass_cnt"],
            "expanded_max_ident_cov80": nov_id if au else fnum(m.get("expanded_max_ident_cov80")),
            "expanded_matched_cov": nov_cov,
            "pass_official_70": int(pass_nov),
            "pass_cross_team_100": int(pass_x),
            "pass_len": int(pass_len),
            "pass_aa": int(pass_aa),
            "pass_cys": int(pass_cys),
            "pass_chem": int(pass_chem),
            "pass_gly": int(pass_gly),
            "pass_epi": int(pass_epi),
            "hard_pass": int(hard),
            "hard_fail_reason": ";".join(reasons),
            "multipdb_compat_score": fnum(mp_r.get("multipdb_compat_score")),
            "n_conformers_clash_free": fnum(mp_r.get("n_conformers_clash_free")),
            "flag_3DI3": mp_r.get("3DI3_overfit_risk_flag", ""),
            "min_nag_heavy_A": fnum(mp_r.get("min_nag_heavy_A")),
            "md_binder_rmsd_last2ns_A": fnum(md_r.get("md_binder_rmsd_last2ns_A")),
            "md_epi16_contact_persistence": fnum(md_r.get("md_epi16_contact_persistence")),
            "md_complex_stable_flag": md_r.get("md_complex_stable_flag", ""),
            "true_ig_iptm_mean": fnum(tig_r.get("true_ig_iptm_mean")),
            "true_ig_ipae_A_mean": fnum(tig_r.get("true_ig_ipae_A_mean")),
            "true_ig_binder_plddt_mean": fnum(tig_r.get("true_ig_binder_plddt_mean")),
            "true_ig_binder_rmsd_A": fnum(tig_r.get("true_ig_binder_rmsd_A")),
            "true_ig_complex_rmsd_A": fnum(tig_r.get("true_ig_complex_rmsd_A")),
            "pass_pxd_af2ig_5gates": tig_r.get("pass_pxd_af2ig_5gates", ""),
            "af2": af2_rows.get(did),
            "row_gap": ",".join(flags),
            "seq": seq,
        }
        for tau in TAUS:
            tag = TAU_TAG[tau]
            row[f"h_{tag}"] = hits[tau]
            row[f"p_{tag}"] = jeffreys(hits[tau], 6)
            row[f"h14_{tag}"] = hits14[tau]
            row[f"p_s14_{tag}"] = jeffreys(hits14[tau], n14 + 1) if n14 else None
        rows.append(row)
    meta = {
        "esm_seed_files": esm_seeds,
        "orth_seed_files": orth_seeds,
        "chai_seed_files": chai_seeds,
        "n_af2": len(af2_rows),
        "n_md": len(md_rows),
        "md_file": MD.is_file(),
        "af2_file": AF2.is_file(),
    }
    return rows, meta


def add_weights(rows):
    ids = [r["design_id"] for r in rows]
    r_ptx = pct_high({r["design_id"]: r["ptx_min_med"] for r in rows}, ids, lambda i: None)
    # pct_high above was mis-called; compute directly
    r_ptx = midrank_pct({r["design_id"]: r["ptx_min_med"] for r in rows if r["ptx_min_med"] is not None})
    r_btz = midrank_pct({r["design_id"]: r["btz_min_med"] for r in rows if r["btz_min_med"] is not None})
    r_chai = midrank_pct({r["design_id"]: r["chai_med"] for r in rows if r["chai_med"] is not None})

    def af2_get(r, key):
        a = r["af2"]
        if not a:
            return None
        return fnum(a.get(key))

    cplx_metrics = {
        "iptm": midrank_pct({r["design_id"]: af2_get(r, "af2_cplx_iptm_mean") for r in rows if af2_get(r, "af2_cplx_iptm_mean") is not None}),
        "plddt": midrank_pct({r["design_id"]: af2_get(r, "af2_binder_plddt_mean") for r in rows if af2_get(r, "af2_binder_plddt_mean") is not None}),
        "ipae": midrank_pct({r["design_id"]: -af2_get(r, "af2_cplx_ipae_A_mean") for r in rows if af2_get(r, "af2_cplx_ipae_A_mean") is not None}),
    }
    mono_metrics = {
        "ptm": midrank_pct({r["design_id"]: af2_get(r, "af2_mono_ptm_mean") for r in rows if af2_get(r, "af2_mono_ptm_mean") is not None}),
        "plddt": midrank_pct({r["design_id"]: af2_get(r, "af2_mono_plddt_mean") for r in rows if af2_get(r, "af2_mono_plddt_mean") is not None}),
        "m2c": midrank_pct({r["design_id"]: -af2_get(r, "af2_mono_vs_cplx_rmsd") for r in rows if af2_get(r, "af2_mono_vs_cplx_rmsd") is not None}),
    }
    pose = midrank_pct({
        r["design_id"]: -af2_get(r, "af2_vs_esm_target_aligned_rmsd")
        for r in rows if af2_get(r, "af2_vs_esm_target_aligned_rmsd") is not None
    })

    def class_mean(parts, did):
        vals = [p[did] for p in parts.values() if did in p]
        if len(vals) != len(parts) or not vals:
            return None
        return float(np.mean(vals))

    af2_ready = 0
    for r in rows:
        did = r["design_id"]
        rp, rb, rc = r_ptx.get(did), r_btz.get(did), r_chai.get(did)
        r["r_ptx"], r["r_btz"], r["r_chai"] = rp, rb, rc
        if None in (rp, rb, rc):
            r["C_i"] = None
        else:
            r["C_i"] = min(rp, rb, rc)
        cplx = class_mean(cplx_metrics, did)
        mono = class_mean(mono_metrics, did)
        pose_i = pose.get(did)
        if None in (cplx, mono, pose_i):
            r["A_i"] = None
        else:
            r["A_i"] = (cplx + mono + pose_i) / 3.0
            af2_ready += 1
        r["W_c"] = r["C_i"]
        if r["C_i"] is None or r["A_i"] is None:
            r["W_combo"] = None
        else:
            r["W_combo"] = (3.0 * r["C_i"] + r["A_i"]) / 4.0
    # Full-pool combo only when every candidate that has C also has A.
    have_c = [r for r in rows if r["C_i"] is not None]
    combo_ok = bool(have_c) and all(r["A_i"] is not None for r in have_c)
    for r in rows:
        r["W_used"] = r["W_combo"] if combo_ok and r["W_combo"] is not None else r["W_c"]
        r["w_mode"] = "combo" if combo_ok else "C_because_af2_partial"
    return combo_ok


def length_bins(rows):
    lens = np.array([r["length"] for r in rows], dtype=float)
    q1, q2 = [float(x) for x in np.quantile(lens, [1.0 / 3.0, 2.0 / 3.0])]
    for r in rows:
        L = r["length"]
        r["length_bin"] = "short" if L <= q1 else ("mid" if L <= q2 else "long")
    return q1, q2


def eligibility(rows):
    strict = []
    for r in rows:
        r["a_eligible"] = int(r["h_08434"] >= 3 and r["hard_pass"] == 1)
        r["b_strict"] = int(
            r["hard_pass"] == 1
            and majority(r["ptx_pass_cnt"], r["ptx_n"], False)
            and majority(r["btz_pass_cnt"], r["btz_n"], False)
            and majority(r["chai_pass_cnt"], r["chai_n"], False)
        )
        strict.append(r["b_strict"])
    allow_single = sum(strict) < 8
    for r in rows:
        if allow_single:
            ok = (
                r["hard_pass"] == 1
                and majority(r["ptx_pass_cnt"], r["ptx_n"], True)
                and majority(r["btz_pass_cnt"], r["btz_n"], True)
                and majority(r["chai_pass_cnt"], r["chai_n"], True)
            )
            r["b_eligible"] = int(ok)
        else:
            r["b_eligible"] = r["b_strict"]
        r["b_mode"] = "provisional_single_seed" if allow_single else "strict_2of3"
    return allow_single


def pair_table(rows):
    al = make_aligner()
    ident = {}
    blocks = []
    ids = [r["design_id"] for r in rows]
    seqs = {r["design_id"]: r["seq"] for r in rows}
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            g = global_identity(al, seqs[ids[i]], seqs[ids[j]])
            ident[(ids[i], ids[j])] = g
            if g >= 0.50 - 1e-15:
                blocks.append((ids[i], ids[j], g))
    return ident, blocks


def ident_of(ident, a, b) -> float:
    if a == b:
        return 1.0
    return ident[(a, b)] if (a, b) in ident else ident[(b, a)]


class Builder:
    def __init__(self):
        self.c, self.lo, self.hi, self.integ = [], [], [], []
        self.rows = []

    def var(self, cost, lo, hi, binary):
        self.c.append(float(cost))
        self.lo.append(float(lo))
        self.hi.append(float(hi))
        self.integ.append(1 if binary else 0)
        return len(self.c) - 1

    def add(self, terms, lb, ub):
        self.rows.append((terms, float(lb), float(ub)))

    def solve(self):
        n, m = len(self.c), len(self.rows)
        if m == 0:
            return None
        A = np.zeros((m, n), dtype=float)
        lb = np.empty(m, dtype=float)
        ub = np.empty(m, dtype=float)
        for r, (terms, l, u) in enumerate(self.rows):
            lb[r], ub[r] = l, u
            for i, v in terms.items():
                A[r, i] += v
        res = milp(
            c=np.asarray(self.c, dtype=float),
            integrality=np.asarray(self.integ, dtype=int),
            bounds=Bounds(np.asarray(self.lo), np.asarray(self.hi)),
            constraints=LinearConstraint(A, lb, ub),
            options={"time_limit": 40.0, "mip_rel_gap": 1e-8},
        )
        if getattr(res, "x", None) is None or int(getattr(res, "status", 1)) != 0:
            return None
        return np.asarray(res.x, dtype=float)


def family_cap(hard_rows, n_take):
    counts = Counter(r["origin_family"] for r in hard_rows)
    cap = FAMILY_CAP0
    if not counts:
        return cap, False
    while True:
        room = sum(min(cap, c) for c in counts.values())
        if room >= n_take or cap >= max(counts.values()):
            break
        cap += 1
    return cap, cap > FAMILY_CAP0


def score_set(chosen, rows_by_id, taus_m):
    """F_tau = mean of individual u and the three coverage maxima. Contact omitted."""
    out = {}
    for tau in TAUS:
        tag = TAU_TAG[tau]
        u = {}
        for did in chosen:
            r = rows_by_id[did]
            w = r["W_used"]
            u[did] = 0.0 if w is None else float(r[f"p_{tag}"]) * float(w)
        individual = sum(u.values())
        cov = []
        for key, skip_unknown in (("origin_family", True), ("backbone_id", False), ("length_bin", False)):
            best = {}
            for did in chosen:
                g = rows_by_id[did][key]
                if skip_unknown and g == "Unknown":
                    continue
                best[g] = max(best.get(g, 0.0), u[did])
            cov.append(sum(best.values()))
        out[tau] = (individual + sum(cov)) / 4.0
    rel, used = {}, []
    for tau, M in taus_m.items():
        if M is None or M <= 1e-12:
            continue
        rel[tau] = out[tau] / M
        used.append(rel[tau])
    worst = min(used) if used else 0.0
    mean = float(np.mean(used)) if used else 0.0
    lcb = 0.0
    for did in chosen:
        v = rows_by_id[did]["esm_mean_minus_sd"]
        if v is None:
            v = rows_by_id[did]["esm_mean"] or 0.0
        lcb += float(v)
    return out, rel, worst, mean, lcb


def solve_mode(hard, rows_by_id, blocks, cap, n_take, taus_m, mode, quotas):
    """mode: quota | roles | free. Returns chosen ids, role map, or None."""
    ids = [r["design_id"] for r in hard]
    index = {d: i for i, d in enumerate(ids)}
    n = len(ids)
    if n_take <= 0 or n < n_take:
        return None
    u = {}
    for tau in TAUS:
        tag = TAU_TAG[tau]
        u[tau] = []
        for did in ids:
            r = rows_by_id[did]
            w = r["W_used"]
            u[tau].append(0.0 if w is None else float(r[f"p_{tag}"]) * float(w))
    lcb = []
    for did in ids:
        r = rows_by_id[did]
        v = r["esm_mean_minus_sd"]
        if v is None:
            v = r["esm_mean"] or 0.0
        lcb.append(float(v))
    parts = []
    for key, skip_unknown in (("origin_family", True), ("backbone_id", False), ("length_bin", False)):
        buckets = defaultdict(list)
        for i, did in enumerate(ids):
            g = rows_by_id[did][key]
            if skip_unknown and g == "Unknown":
                continue
            buckets[g].append(i)
        parts.append(list(buckets.values()))
    fam_buckets = defaultdict(list)
    for i, did in enumerate(ids):
        fam_buckets[rows_by_id[did]["origin_family"]].append(i)
    cl_buckets = defaultdict(list)
    for i, did in enumerate(ids):
        cl_buckets[rows_by_id[did]["cluster_id"]].append(i)
    rank = {did: k for k, did in enumerate(sorted(ids))}

    def run(obj, locks):
        b = Builder()
        x = [b.var(0.0, 0.0, 1.0, True) for _ in range(n)]
        a = b_var = d = None
        if mode in {"quota", "roles"}:
            a, b_var, d = [], [], []
            for i, did in enumerate(ids):
                r = rows_by_id[did]
                a.append(b.var(0.0, 0.0, 1.0 if r["a_eligible"] else 0.0, True))
                b_var.append(b.var(0.0, 0.0, 1.0 if r["b_eligible"] else 0.0, True))
                d_hi = 0.0 if r["origin_family"] == "Unknown" else 1.0
                d.append(b.var(0.0, 0.0, d_hi, True))
                b.add({a[i]: 1.0, b_var[i]: 1.0, d[i]: 1.0, x[i]: -1.0}, 0.0, 0.0)
            for members in fam_buckets.values():
                if rows_by_id[ids[members[0]]]["origin_family"] == "Unknown":
                    continue
                for i in members:
                    for j in members:
                        if i == j:
                            continue
                        b.add({d[i]: 1.0, x[j]: 1.0}, -np.inf, 1.0)
            if mode == "quota":
                b.add({a[i]: 1.0 for i in range(n)}, quotas[0], quotas[0])
                b.add({b_var[i]: 1.0 for i in range(n)}, quotas[1], quotas[1])
                b.add({d[i]: 1.0 for i in range(n)}, quotas[2], quotas[2])
        y = {tau: [] for tau in TAUS}  # list of (local_i, yvar) per group per part
        for tau in TAUS:
            for groups in parts:
                for members in groups:
                    yvars = []
                    for local_i in members:
                        yv = b.var(0.0, 0.0, 1.0, True)
                        yvars.append((local_i, yv))
                        b.add({yv: 1.0, x[local_i]: -1.0}, -np.inf, 0.0)
                    b.add({yv: 1.0 for _, yv in yvars}, -np.inf, 1.0)
                    y[tau].append(yvars)

        def f_terms(tau):
            n_terms = 4.0
            terms = {x[i]: u[tau][i] / n_terms for i in range(n)}
            for yvars in y[tau]:
                for local_i, yv in yvars:
                    terms[yv] = terms.get(yv, 0.0) + u[tau][local_i] / n_terms
            return terms

        b.add({x[i]: 1.0 for i in range(n)}, n_take, n_take)
        for members in fam_buckets.values():
            b.add({x[i]: 1.0 for i in members}, -np.inf, float(cap))
        for members in cl_buckets.values():
            if len(members) > 1:
                b.add({x[i]: 1.0 for i in members}, -np.inf, 1.0)
        for a_id, b_id, _g in blocks:
            if a_id in index and b_id in index:
                b.add({x[index[a_id]]: 1.0, x[index[b_id]]: 1.0}, -np.inf, 1.0)
        # explicit 6/178 even if the identity recomputation ever drifts
        c6 = [i for i, did in enumerate(ids) if rows_by_id[did]["cluster_raw"] == "6"]
        c178 = [i for i, did in enumerate(ids) if rows_by_id[did]["cluster_raw"] == "178"]
        for i in c6:
            for j in c178:
                b.add({x[i]: 1.0, x[j]: 1.0}, -np.inf, 1.0)
        active = [tau for tau, M in taus_m.items() if M is not None and M > 1e-12]
        z = None
        if obj == "worst":
            z = b.var(0.0, 0.0, 1.5, False)
            for tau in active:
                terms = f_terms(tau)
                terms[z] = -taus_m[tau]
                b.add(terms, 0.0, np.inf)  # F - M z >= 0
            # objective min -z ; tiny avg so the face is stable
            b.c[z] = -1000.0
            for tau in active:
                for var, coef in f_terms(tau).items():
                    b.c[var] += -coef / (len(active) * max(taus_m[tau], 1e-12))
        elif obj == "avg":
            for tau in active:
                terms = dict(f_terms(tau))
                b.add(terms, locks["worst"] * taus_m[tau] - 1e-8, np.inf)
                for var, coef in terms.items():
                    b.c[var] += -coef / (len(active) * taus_m[tau])
        elif obj == "lcb":
            for tau in active:
                b.add(f_terms(tau), locks["worst"] * taus_m[tau] - 1e-8, np.inf)
            acc = defaultdict(float)
            for tau in active:
                for var, coef in f_terms(tau).items():
                    acc[var] += coef / (len(active) * taus_m[tau])
            b.add(dict(acc), locks["avg"] - 1e-7, np.inf)
            for i in range(n):
                b.c[x[i]] = -lcb[i]
        else:  # lex smaller design_id
            for tau in active:
                b.add(f_terms(tau), locks["worst"] * taus_m[tau] - 1e-8, np.inf)
            acc = defaultdict(float)
            for tau in active:
                for var, coef in f_terms(tau).items():
                    acc[var] += coef / (len(active) * taus_m[tau])
            b.add(dict(acc), locks["avg"] - 1e-7, np.inf)
            b.add({x[i]: lcb[i] for i in range(n)}, locks["lcb"] - 1e-6, np.inf)
            for i, did in enumerate(ids):
                b.c[x[i]] = float(rank[did])  # minimize lexicographic rank sum
        sol = b.solve()
        if sol is None:
            return None
        chosen = [ids[i] for i in range(n) if sol[x[i]] > 0.5]
        if len(chosen) != n_take:
            return None
        roles = {}
        if a is not None:
            for i, did in enumerate(ids):
                if sol[x[i]] <= 0.5:
                    continue
                if sol[a[i]] > 0.5:
                    roles[did] = "A"
                elif sol[b_var[i]] > 0.5:
                    roles[did] = "B"
                elif sol[d[i]] > 0.5:
                    roles[did] = "D"
                else:
                    roles[did] = "F"
        return chosen, roles

    locks = {"worst": -1e9, "avg": -1e9, "lcb": -1e9}
    first = run("worst", locks)
    if first is None:
        return None
    chosen, roles = first
    _F, _rel, worst, mean, lcb_sum = score_set(chosen, rows_by_id, taus_m)
    locks = {"worst": worst, "avg": mean, "lcb": lcb_sum}
    second = run("avg", locks)
    if second is not None:
        chosen, roles = second
        _F, _rel, worst, mean, lcb_sum = score_set(chosen, rows_by_id, taus_m)
        locks = {"worst": worst, "avg": mean, "lcb": lcb_sum}
    third = run("lcb", locks)
    if third is not None:
        chosen, roles = third
        _F, _rel, worst, mean, lcb_sum = score_set(chosen, rows_by_id, taus_m)
        locks = {"worst": worst, "avg": mean, "lcb": lcb_sum}
    fourth = run("lex", locks)
    if fourth is not None:
        chosen, roles = fourth
    if not roles:
        roles = label_roles(chosen, rows_by_id)
    return {"ids": chosen, "roles": roles, "mode": mode}


def label_roles(chosen, rows_by_id):
    fam_count = Counter(rows_by_id[d]["origin_family"] for d in chosen)
    roles = {}
    for did in chosen:
        r = rows_by_id[did]
        if r["a_eligible"]:
            roles[did] = "A"
        elif r["b_eligible"]:
            roles[did] = "B"
        elif r["origin_family"] != "Unknown" and fam_count[r["origin_family"]] == 1:
            roles[did] = "D"
        else:
            roles[did] = "F"
    return roles


def valid_set(chosen, rows_by_id, ident, cap):
    if len(chosen) != len(set(chosen)):
        return False
    clusters = [rows_by_id[d]["cluster_id"] for d in chosen]
    if len(clusters) != len(set(clusters)):
        return False
    raw = {rows_by_id[d]["cluster_raw"] for d in chosen}
    if "6" in raw and "178" in raw:
        return False
    fam = Counter(rows_by_id[d]["origin_family"] for d in chosen)
    if any(v > cap for v in fam.values()):
        return False
    for i in range(len(chosen)):
        for j in range(i + 1, len(chosen)):
            if ident_of(ident, chosen[i], chosen[j]) >= 0.50 - 1e-15:
                return False
    return True


def maximize_M(hard, rows_by_id, blocks, cap, n_take):
    """Unconstrained-role single-tau optima under the same hard rules."""
    # Reuse free mode by temporarily swapping W-objective via a dedicated pass.
    Ms = {}
    ids = [r["design_id"] for r in hard]
    if len(ids) < n_take:
        return {tau: None for tau in TAUS}
    for tau in TAUS:
        # Build a one-tau milp by zeroing other u through a local rows copy of W*p.
        saved = {}
        tag = TAU_TAG[tau]
        for r in hard:
            saved[r["design_id"]] = {}
            for t2 in TAUS:
                saved[r["design_id"]][t2] = r[f"p_{TAU_TAG[t2]}"]
                if t2 != tau:
                    r[f"p_{TAU_TAG[t2]}"] = 0.0
        fake_m = {t: (1.0 if t == tau else None) for t in TAUS}
        # worst objective with only this tau active equals maximizing F_tau
        ans = solve_mode(hard, rows_by_id, blocks, cap, n_take, fake_m, "free", None)
        for r in hard:
            for t2 in TAUS:
                r[f"p_{TAU_TAG[t2]}"] = saved[r["design_id"]][t2]
        if ans is None:
            Ms[tau] = None
            continue
        F, _rel, _w, _m, _l = score_set(ans["ids"], rows_by_id, {tau: 1.0})
        Ms[tau] = F[tau]
    return Ms


def greedy_fill(hard, rows_by_id, ident, cap, n_take):
    def key(r):
        w = r["W_used"] or 0.0
        p = (r["p_08299"] + r["p_08434"] + r["p_08884"]) / 3.0
        lcb = r["esm_mean_minus_sd"]
        if lcb is None:
            lcb = r["esm_mean"] or 0.0
        return (-(p * w), -lcb, r["design_id"])
    ranked = sorted(hard, key=key)
    chosen = []
    for r in ranked:
        if len(chosen) >= n_take:
            break
        trial = chosen + [r["design_id"]]
        if valid_set(trial, rows_by_id, ident, cap):
            chosen.append(r["design_id"])
    return chosen


def pick_alternates(rows, chosen, ident, cap):
    chosen_set = set(chosen)
    rows_by_id = {r["design_id"]: r for r in rows}
    pool = [r for r in rows if r["hard_pass"] == 1 and r["design_id"] not in chosen_set]
    def key(r):
        lcb = r["esm_mean_minus_sd"]
        if lcb is None:
            lcb = r["esm_mean"] or 0.0
        return (-lcb, -(r["W_used"] or 0.0), r["design_id"])
    pool.sort(key=key)
    alts = []
    for r in pool:
        if len(alts) >= N_ALT:
            break
        trial = list(chosen) + alts + [r["design_id"]]
        # alternates are not under the family cap of the slate; they only need
        # pairwise identity, cluster uniqueness, and the 6/178 lock against
        # the slate and each other so any one of them can replace a seat.
        ok = True
        raws = {rows_by_id[d]["cluster_raw"] for d in chosen}
        raws.update(rows_by_id[d]["cluster_raw"] for d in alts)
        if r["cluster_raw"] and r["cluster_raw"] in {rows_by_id[d]["cluster_raw"] for d in chosen + alts}:
            ok = False
        if r["cluster_id"] in {rows_by_id[d]["cluster_id"] for d in chosen + alts}:
            ok = False
        if r["cluster_raw"] == "6" and "178" in raws:
            ok = False
        if r["cluster_raw"] == "178" and "6" in raws:
            ok = False
        for other in chosen + alts:
            if ident_of(ident, r["design_id"], other) >= 0.50 - 1e-15:
                ok = False
                break
        if ok:
            alts.append(r["design_id"])
    return alts


def role_counts(roles):
    c = Counter(roles.values())
    return c.get("A", 0), c.get("B", 0), c.get("D", 0), c.get("F", 0)


def write_tsv(path: Path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        fh.write("\t".join(columns) + "\n")
        for r in rows:
            cells = []
            for c in columns:
                v = r.get(c, "")
                if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                    cells.append("")
                elif isinstance(v, float):
                    cells.append(f"{v:.6f}")
                else:
                    cells.append(str(v).replace("\t", " ").replace("\n", " "))
            fh.write("\t".join(cells) + "\n")


def fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def main():
    nice10()
    if any(a == "--dry_run_mode" for a in sys.argv[1:]):
        pass  # same outputs; the flag only documents a drill invocation
    rows, meta = assemble()
    combo_ok = add_weights(rows)
    q1, q2 = length_bins(rows)
    provisional = eligibility(rows)
    ident, blocks = pair_table(rows)
    rows_by_id = {r["design_id"]: r for r in rows}
    hard = [r for r in rows if r["hard_pass"] == 1]
    n_take = min(N_SLATE, len(hard))
    cap, overflow = family_cap(hard, n_take)
    hard_blocks = [
        (a, b, g) for a, b, g in blocks
        if rows_by_id[a]["hard_pass"] and rows_by_id[b]["hard_pass"]
    ]
    Ms = maximize_M(hard, rows_by_id, hard_blocks, cap, n_take) if n_take else {t: None for t in TAUS}
    scenarios = []
    plans = [
        ("6/8/6", "quota", (6, 8, 6)),
        ("8/8/4", "quota", (8, 8, 4)),
        ("free", "roles", None),
    ]
    for name, mode0, quotas in plans:
        note = []
        ans = None
        mode_used = mode0
        if n_take < N_SLATE:
            note.append(f"hard_pass={len(hard)}<20")
        if mode0 == "quota" and n_take == N_SLATE:
            ans = solve_mode(hard, rows_by_id, hard_blocks, cap, n_take, Ms, "quota", quotas)
            if ans is None:
                note.append("quota_infeasible_release_cardinality")
        if ans is None and n_take:
            ans = solve_mode(hard, rows_by_id, hard_blocks, cap, n_take, Ms, "roles", None)
            mode_used = "roles"
        if ans is None and n_take:
            ans = solve_mode(hard, rows_by_id, hard_blocks, cap, n_take, Ms, "free", None)
            mode_used = "free"
            note.append("roles_released")
        if ans is None and n_take:
            chosen = greedy_fill(hard, rows_by_id, ident, cap, n_take)
            ans = {"ids": chosen, "roles": label_roles(chosen, rows_by_id), "mode": "greedy"}
            mode_used = "greedy"
            note.append("greedy_fallback")
        if ans is None:
            ans = {"ids": [], "roles": {}, "mode": "empty"}
            mode_used = "empty"
        if ans["ids"] and not valid_set(ans["ids"], rows_by_id, ident, cap):
            chosen = greedy_fill(hard, rows_by_id, ident, cap, n_take)
            ans = {"ids": chosen, "roles": label_roles(chosen, rows_by_id), "mode": "greedy_repair"}
            mode_used = "greedy_repair"
            note.append("repaired_infeasible_milp_set")
        F, rel, worst, mean, lcb_sum = score_set(ans["ids"], rows_by_id, Ms)
        nA, nB, nD, nF = role_counts(ans["roles"])
        quota_met = False
        if name == "6/8/6":
            quota_met = (nA, nB, nD) == (6, 8, 6) and mode_used == "quota"
        elif name == "8/8/4":
            quota_met = (nA, nB, nD) == (8, 8, 4) and mode_used == "quota"
        else:
            quota_met = mode_used in {"roles", "free", "quota"} and nF == 0 and len(ans["ids"]) == n_take
        dist = abs(nA - 8) + abs(nB - 8) + abs(nD - 4)
        scenarios.append({
            "name": name, "ids": list(ans["ids"]), "roles": dict(ans["roles"]),
            "mode": mode_used, "quota_met": quota_met, "note": ";".join(note),
            "F": F, "rel": rel, "worst": worst, "mean": mean, "lcb": lcb_sum,
            "nA": nA, "nB": nB, "nD": nD, "nF": nF, "dist": dist,
        })
    quota_hit = [s for s in scenarios if s["quota_met"] and s["ids"]]
    pool = quota_hit or [s for s in scenarios if s["ids"]]
    pool = sorted(pool, key=lambda s: (
        -s["worst"], -s["mean"], s["dist"], -s["lcb"], tuple(sorted(
            (did, s["roles"].get(did, "F")) for did in s["ids"]
        )),
    ))
    chosen_sc = pool[0] if pool else scenarios[-1]
    # reference for swaps is 8/8/4 when it returned a slate, else the chosen set
    ref = next(s for s in scenarios if s["name"] == "8/8/4")
    ref_ids = set(ref["ids"]) if ref["ids"] else set(chosen_sc["ids"])
    ratio_rows = []
    m_note = "M[" + ",".join(f"{TAU_TAG[t]}={fmt(Ms[t])}" for t in TAUS) + "]"
    m_note += f";family_cap={cap};cap_overflow={int(overflow)};w_mode={'combo' if combo_ok else 'C'};b_mode={'provisional' if provisional else 'strict'}"
    m_note += f";length_q={q1:.2f}/{q2:.2f};epitope_groups=unavailable"
    for s in scenarios:
        sin = sorted(set(s["ids"]) - ref_ids)
        sout = sorted(ref_ids - set(s["ids"]))
        rec = {
            "scenario": s["name"],
            "solve_mode": s["mode"],
            "quota_met": int(s["quota_met"]),
            "n_selected": len(s["ids"]),
            "n_A": s["nA"], "n_B": s["nB"], "n_D": s["nD"], "n_filler": s["nF"],
            "dist_to_884": s["dist"],
            "worst_rel": s["worst"], "mean_rel": s["mean"], "lcb_sum": s["lcb"],
            "notes": ";".join(x for x in (s["note"], m_note) if x),
            "swap_in_vs_884": ",".join(sin),
            "swap_out_vs_884": ",".join(sout),
            "ids": ",".join(f"{did}:{s['roles'].get(did, 'F')}" for did in sorted(s["ids"], key=lambda d: (s["roles"].get(d, "F"), d))),
        }
        for tau in TAUS:
            tag = TAU_TAG[tau]
            rec[f"F_{tag}"] = s["F"].get(tau)
            rec[f"rel_{tag}"] = s["rel"].get(tau)
        ratio_rows.append(rec)
    chosen_ids = chosen_sc["ids"]
    roles = chosen_sc["roles"]
    role_order = {"A": 0, "B": 1, "D": 2, "F": 3}
    slate_ids = sorted(chosen_ids, key=lambda d: (role_order.get(roles.get(d, "F"), 9), d))
    alts = pick_alternates(rows, slate_ids, ident, cap)
    for r in rows:
        did = r["design_id"]
        if did in roles:
            r["decision"] = f"selected:{chosen_sc['name']}:{roles[did]}"
            r["selected_role"] = roles[did]
        elif did in alts:
            r["decision"] = "alternate"
            r["selected_role"] = ""
        elif r["hard_pass"] != 1:
            r["decision"] = "ineligible:" + (r["hard_fail_reason"] or "gate")
            r["selected_role"] = ""
        else:
            r["decision"] = "eligible_not_selected"
            r["selected_role"] = ""
        partners = [b if a == did else a for a, b, _g in blocks if did in (a, b)]
        r["identity_ge_050_partners"] = ",".join(sorted(partners))
    global_complete = (
        set(meta["esm_seed_files"]) == {0, 1, 2, 3, 4}
        and set(meta["orth_seed_files"]) >= {1, 2}
        and set(meta["chai_seed_files"]) >= {1, 2}
        and all(r["ptx_n"] >= 3 and r["btz_n"] >= 3 and r["chai_n"] >= 3 and r["esm_n_seeds"] >= 5 for r in rows)
        and all(r["af2"] is not None for r in rows)
    )
    status = "complete" if global_complete else "partial"
    funnel_cols = [
        "design_id", "cluster_raw", "route", "origin_family", "backbone_id", "length", "length_bin",
        "esm_n_seeds", "esm_min", "esm_mean", "esm_std", "esm_mean_minus_sd", "v4_esm_ipsae", "v4_esm_min",
        "h_08299", "h_08434", "h_08884", "p_08299", "p_08434", "p_08884",
        "h14_08299", "h14_08434", "h14_08884", "p_s14_08299", "p_s14_08434", "p_s14_08884",
        "ptx_n", "ptx_min_med", "ptx_min_worst", "ptx_pass_cnt",
        "btz_n", "btz_min_med", "btz_min_worst", "btz_pass_cnt",
        "chai_n", "chai_med", "chai_mean", "chai_min", "chai_pass_cnt",
        "r_ptx", "r_btz", "r_chai", "C_i", "A_i", "W_combo", "W_c", "W_used", "w_mode",
        "multipdb_compat_score", "n_conformers_clash_free", "flag_3DI3", "min_nag_heavy_A",
        "true_ig_iptm_mean", "true_ig_ipae_A_mean", "true_ig_binder_plddt_mean", "true_ig_binder_rmsd_A", "true_ig_complex_rmsd_A", "pass_pxd_af2ig_5gates",
        "md_binder_rmsd_last2ns_A", "md_epi16_contact_persistence", "md_complex_stable_flag",
        "pass_len", "pass_aa", "pass_cys", "pass_chem", "pass_gly", "pass_epi",
        "pass_official_70", "pass_cross_team_100", "expanded_max_ident_cov80", "expanded_matched_cov",
        "a_eligible", "b_eligible", "b_mode", "hard_pass", "hard_fail_reason",
        "identity_ge_050_partners", "selected_role", "decision", "row_gap", "physics_score",
    ]
    funnel = []
    for r in rows:
        funnel.append({
            **{k: r.get(k) for k in funnel_cols},
            "cluster_raw": r["cluster_raw"],
            "flag_3DI3": r["flag_3DI3"] if r["flag_3DI3"] is not None else "",
            "md_complex_stable_flag": r["md_complex_stable_flag"] if r["md_complex_stable_flag"] is not None else "",
        })
    write_tsv(PORT / "funnel_report.tsv", funnel, funnel_cols)
    ratio_cols = [
        "scenario", "solve_mode", "quota_met", "n_selected", "n_A", "n_B", "n_D", "n_filler",
        "dist_to_884", "worst_rel", "mean_rel", "lcb_sum",
        "F_08299", "F_08434", "F_08884", "rel_08299", "rel_08434", "rel_08884",
        "swap_in_vs_884", "swap_out_vs_884", "ids", "notes",
    ]
    write_tsv(PORT / "ratio_comparison.tsv", ratio_rows, ratio_cols)
    slate_cols = [
        "slate_rank", "design_id", "selected_role", "cluster_raw", "origin_family", "backbone_id",
        "route", "length", "length_bin", "esm_mean_minus_sd", "esm_min", "esm_mean",
        "p_08299", "p_08434", "p_08884", "W_used", "W_c", "C_i", "A_i",
        "ptx_min_med", "ptx_pass_cnt", "btz_min_med", "btz_pass_cnt", "chai_med", "chai_pass_cnt",
        "scenario", "solve_mode",
    ]
    slate_rows = []
    for k, did in enumerate(slate_ids, start=1):
        r = rows_by_id[did]
        slate_rows.append({
            "slate_rank": k, "design_id": did, "selected_role": roles.get(did, "F"),
            "cluster_raw": r["cluster_raw"], "origin_family": r["origin_family"],
            "backbone_id": r["backbone_id"], "route": r["route"], "length": r["length"],
            "length_bin": r["length_bin"], "esm_mean_minus_sd": r["esm_mean_minus_sd"],
            "esm_min": r["esm_min"], "esm_mean": r["esm_mean"],
            "p_08299": r["p_08299"], "p_08434": r["p_08434"], "p_08884": r["p_08884"],
            "W_used": r["W_used"], "W_c": r["W_c"], "C_i": r["C_i"], "A_i": r["A_i"],
            "ptx_min_med": r["ptx_min_med"], "ptx_pass_cnt": r["ptx_pass_cnt"],
            "btz_min_med": r["btz_min_med"], "btz_pass_cnt": r["btz_pass_cnt"],
            "chai_med": r["chai_med"], "chai_pass_cnt": r["chai_pass_cnt"],
            "scenario": chosen_sc["name"], "solve_mode": chosen_sc["mode"],
        })
    write_tsv(PORT / "slate_proposal_20.tsv", slate_rows, slate_cols)
    alt_rows = []
    for k, did in enumerate(alts, start=1):
        r = rows_by_id[did]
        alt_rows.append({
            "alt_rank": k, "design_id": did, "cluster_raw": r["cluster_raw"],
            "origin_family": r["origin_family"], "length": r["length"], "length_bin": r["length_bin"],
            "esm_mean_minus_sd": r["esm_mean_minus_sd"], "W_used": r["W_used"],
            "p_08434": r["p_08434"], "hard_pass": r["hard_pass"],
        })
    write_tsv(PORT / "alternates_8.tsv", alt_rows, [
        "alt_rank", "design_id", "cluster_raw", "origin_family", "length", "length_bin",
        "esm_mean_minus_sd", "W_used", "p_08434", "hard_pass",
    ])
    PACK.mkdir(parents=True, exist_ok=True)
    fasta_path = PACK / "candidates_20_drill.fasta"
    with fasta_path.open("w", encoding="utf-8") as fh:
        for did in slate_ids:
            fh.write(f">{did}\n")
            seq = rows_by_id[did]["seq"]
            for i in range(0, len(seq), 80):
                fh.write(seq[i:i + 80] + "\n")
    # compliance: 190 pairs, no sequences in the markdown
    pair_lines = []
    n_fail_pairs = 0
    max_id = 0.0
    for i in range(len(slate_ids)):
        for j in range(i + 1, len(slate_ids)):
            g = ident_of(ident, slate_ids[i], slate_ids[j])
            ok = g < 0.50
            if not ok:
                n_fail_pairs += 1
            max_id = max(max_id, g)
            pair_lines.append((slate_ids[i], slate_ids[j], g, ok))
    clusters = [rows_by_id[d]["cluster_raw"] for d in slate_ids]
    fam_c = Counter(rows_by_id[d]["origin_family"] for d in slate_ids)
    bin_c = Counter(rows_by_id[d]["length_bin"] for d in slate_ids)
    now = datetime.now(CST).strftime("%Y-%m-%d %H:%M:%S %z")
    mutex_ids = [r["design_id"] for r in rows if r["cluster_raw"] in MUTEX_CLUSTERS]
    mutex_txt = "na"
    if sum(1 for r in rows if r["cluster_raw"] == "6") and sum(1 for r in rows if r["cluster_raw"] == "178"):
        a = next(r["design_id"] for r in rows if r["cluster_raw"] == "6")
        b = next(r["design_id"] for r in rows if r["cluster_raw"] == "178")
        mutex_txt = f"{ident_of(ident, a, b):.4f}"
    both_mutex = ("6" in clusters) and ("178" in clusters)
    header_ok = True
    # re-read fasta headers only
    got = []
    for line in fasta_path.read_text().splitlines():
        if line.startswith(">"):
            got.append(line[1:].strip())
    header_ok = got == slate_ids
    n_pairs = len(pair_lines)
    structural_ok = (
        n_fail_pairs == 0
        and not both_mutex
        and len(slate_ids) == len(set(slate_ids))
        and len([c for c in clusters if c]) == len(set(c for c in clusters if c))
        and header_ok
        and all(rows_by_id[d]["hard_pass"] == 1 for d in slate_ids)
        and all(rows_by_id[d]["pass_cys"] == 1 for d in slate_ids)
    )
    md = []
    md.append("# P2 合规演练（不进入 submission/）")
    md.append("")
    md.append(f"- 生成时间：{now}")
    md.append(f"- portfolio_status：`{status}`（缺文件保持 partial，齐套后同一命令重跑）")
    md.append(f"- 池：{len(rows)}；硬门通过：{len(hard)}；采用场景：`{chosen_sc['name']}` / mode=`{chosen_sc['mode']}`；名单 {len(slate_ids)}；备选 {len(alts)}")
    md.append(f"- 权重：`{'W=(3C+A)/4' if combo_ok else 'W=C（AF2-IG 未覆盖全池，组合权重只写入 W_combo 列）'}`")
    md.append(f"- B 席资格：`{'provisional_single_seed（Chai/正交 seed 未齐，不能当终审）' if provisional else 'strict ≥2/3 seeds'}`")
    md.append(f"- 长度档分界（≤较短侧）：q1={q1:.2f} aa，q2={q2:.2f} aa。接触残基集未提供，F 的接触组项不计分，D 的独有性只看已知生成家族。")
    md.append(f"- 生成家族上限：{cap}" + ("（已从 10 放宽，quota_overflow）" if overflow else "（名义 10）"))
    md.append(f"- 单情景上界 M：{', '.join(f'{t}:{fmt(Ms[t])}' for t in TAUS)}")
    md.append(f"- 最差相对得分 {fmt(chosen_sc['worst'])}，均值 {fmt(chosen_sc['mean'])}，mean−sd 合计 {fmt(chosen_sc['lcb'])}")
    md.append(f"- 角色计数 A/B/D/F = {chosen_sc['nA']}/{chosen_sc['nB']}/{chosen_sc['nD']}/{chosen_sc['nF']}")
    md.append(f"- 簇 6 与簇 178 全局一致性 {mutex_txt}；同选：{'是' if both_mutex else '否'}")
    md.append(f"- 输入：ESM seeds {meta['esm_seed_files']}；orth extra {meta['orth_seed_files']}；chai extra {meta['chai_seed_files']}；AF2 行 {meta['n_af2']}；MD 文件 {'有' if meta['md_file'] else '无'}")
    md.append(f"- 结构校验：{'PASS' if structural_ok else 'FAIL'}。本报告不是终审，partial 名单不能提交。")
    md.append("")
    md.append("## 硬门与均衡")
    md.append("")
    md.append(f"- 家族占用：{', '.join(f'{k}={v}' for k, v in sorted(fam_c.items()))}")
    md.append(f"- 长度档：{', '.join(f'{k}={v}' for k, v in sorted(bin_c.items()))}")
    md.append(f"- 簇号重复：{'无' if len([c for c in clusters if c]) == len(set(c for c in clusters if c)) else '有'}")
    md.append("- 洁净门（40–100、20 标准氨基酸、0 Cys、0 化学热点、0 糖基冲突、表位接触≥8）与扩展库 15,243（cov≥80% 时 id≤0.70、跨队 100% 零碰撞）已在入选前过滤。缺审计行记 novelty_pending，不进硬通过池。")
    md.append("- 官方硬门不把 AF2 ipAE 当淘汰线。AF2 只进入软证据 A_i。")
    md.append("")
    md.append(f"## 两两全局一致性（{n_pairs} 对，未舍入比较，阈值严格 < 0.50）")
    md.append("")
    md.append(f"- 最大一致性 {max_id:.4f}；不低于 0.50 的对数 {n_fail_pairs}")
    md.append(f"- FASTA 头与名单一致：{'是' if header_ok else '否'}（`pack_drill/candidates_20_drill.fasta`）")
    md.append("")
    md.append("| # | id_i | id_j | identity | pass |")
    md.append("|---|---|---|---:|:---:|")
    for k, (a, b, g, ok) in enumerate(pair_lines, start=1):
        md.append(f"| {k} | {a} | {b} | {g:.4f} | {'Y' if ok else 'N'} |")
    md.append("")
    md.append("序列只写在演练 FASTA，不写入本报告、TSV 或标准输出。未创建或修改 `submission/`。")
    md.append("")
    (PACK / "COMPLIANCE_DRILL_zh.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    # stdout: metrics only
    print(f"portfolio_status={status}")
    print(f"n_pool={len(rows)} n_hard_pass={len(hard)} n_identity_ge_050={len(blocks)}")
    print(f"mutex_6_178_identity={mutex_txt}")
    print(f"af2_rows={meta['n_af2']} md_file={int(meta['md_file'])} w_mode={'combo' if combo_ok else 'C'} b_mode={'provisional' if provisional else 'strict'}")
    print(f"family_cap={cap} n_take={n_take} chosen={chosen_sc['name']} mode={chosen_sc['mode']} n_slate={len(slate_ids)} n_alt={len(alts)} n_pairs={n_pairs}")
    print(f"worst_rel={chosen_sc['worst']:.4f} mean_rel={chosen_sc['mean']:.4f} structural={'PASS' if structural_ok else 'FAIL'}")
    for s in scenarios:
        print(f"scenario={s['name']} mode={s['mode']} quota_met={int(s['quota_met'])} worst={s['worst']:.4f} mean={s['mean']:.4f} ABD={s['nA']}/{s['nB']}/{s['nD']} filler={s['nF']}")
    if not structural_ok:
        print("STRUCTURAL_CHECK_FAILED")
        return 1
    if n_pairs not in (0, 190) and len(slate_ids) == 20:
        print("PAIR_COUNT_UNEXPECTED")
        return 1
    print("EXEC4B_P2_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
