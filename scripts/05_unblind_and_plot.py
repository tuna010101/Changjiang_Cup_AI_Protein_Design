#!/usr/bin/env python3
"""Unblind the 42 IL-7Rα Adaptyv retest designs and draw a publication figure.

The blind scorer must not read ground truth. This script is the first place
scores are joined to measured labels. It never imports a GPU library.

Outputs (under --out_dir):
  blind_42_summary.json
  blind_42_summary.md
  blind_42_ranks.csv
  blind_42_unblinding.png
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from itertools import combinations
from pathlib import Path

# Hide accelerators before any scientific import. This script is CPU-only.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TOP_K_DEFAULT = 20

LABEL_COLUMNS = {
    "design_id",
    "length",
    "sequence",
    "orig_binder",
    "adaptyv_binder",
    "adaptyv_kd_str",
    "adaptyv_kd_nm",
    "adaptyv_kd_nM",
    "adaptyv_loading",
    "adaptyv_kon",
    "adaptyv_koff",
}

PREFERRED_RANK_COLS = [
    "esmfold2_ipsae_max",
    "esmfold2_ipsae_b2t",
    "esmfold2_iptm",
    "esmfold2_pae_inter",
    "protenix_ipsae_max",
    "protenix_iptm",
    "boltz2_ipsae_max",
    "boltz2_iptm",
    "rmsd_esm_ptx",
    "rmsd_esm_btz",
    "min_glycan_ca_dist",
    "n_il7_epitope_contacts",
    "composite_score",
]

PRETTY_LINES = {
    "esmfold2_ipsae_max": "ESMFold2\nipSAE",
    "esmfold2_ipsae_b2t": "ESMFold2\nipSAE b→t",
    "esmfold2_iptm": "ESMFold2\nipTM",
    "esmfold2_pae_inter": "ESMFold2\nPAE",
    "protenix_ipsae_max": "Protenix\nipSAE",
    "protenix_iptm": "Protenix\nipTM",
    "boltz2_ipsae_max": "Boltz-2\nipSAE",
    "boltz2_iptm": "Boltz-2\nipTM",
    "rmsd_esm_ptx": "RMSD\nESM–Protenix",
    "rmsd_esm_btz": "RMSD\nESM–Boltz-2",
    "min_glycan_ca_dist": "Glycan\nCα distance",
    "n_il7_epitope_contacts": "Epitope\ncontacts",
    "composite_score": "Composite\nscore",
    "consensus_score": "Consensus",
    "mean_ipsae_all": "Mean\nipSAE",
    "min_ipsae_all": "Min\nipSAE",
    "mean_iptm_all": "Mean\nipTM",
    "pyr_neg_dG": "Rosetta\n−ΔG",
    "pyr_sc_value": "Rosetta\nSC",
    "consensus_plus_pyr": "Consensus\n+ Rosetta",
}

# Lower score is a better rank when the column name carries one of these tokens.
# "ipsae" does not contain the token "pae" (the letters are not consecutive).
_LOWER_TOKEN = re.compile(
    r"(?:^|_)(pae|rmsd|dist|distance|clash|violation|error|sasa)(?:_|$)",
    re.IGNORECASE,
)

# Okabe–Ito / NPG-like palette. Strong and weak stay separable for deuteranopia.
COL_STRONG = "#D55E00"
COL_WEAK = "#E69F00"
COL_NONE = "#8C8C8C"
COL_NAVY = "#3C5488"
COL_TEAL = "#00A087"
COL_INK = "#1A1A1A"
COL_MUTED = "#5C5C5C"
COL_HAIR = "#D0D0D0"
BAR_COLORS = {
    "retest_positive": COL_NAVY,
    "strong": "#E64B35",
    "orig_confirmed": COL_TEAL,
}
BAR_LABELS = {
    "retest_positive": "Strong or weak",
    "strong": "Strong",
    "orig_confirmed": "Original + retest",
}

STRONG_CMAP = LinearSegmentedColormap.from_list(
    "il7_kd", ["#F6C6B8", "#E64B35", "#7A1F1F"]
)


def pretty_lines(col: str) -> str:
    if col in PRETTY_LINES:
        return PRETTY_LINES[col]
    words = col.replace("_", " ").split()
    if len(words) <= 1 or sum(len(w) for w in words) <= 16:
        return " ".join(words)
    best_at = 1
    best_gap = abs(len(" ".join(words[:1])) - len(" ".join(words[1:])))
    for i in range(1, len(words)):
        gap = abs(len(" ".join(words[:i])) - len(" ".join(words[i:])))
        if gap < best_gap:
            best_gap = gap
            best_at = i
    return " ".join(words[:best_at]) + "\n" + " ".join(words[best_at:])


def pretty_flat(col: str) -> str:
    return pretty_lines(col).replace("\n", " ")


def short_id(design_id: str) -> str:
    tail = str(design_id).rsplit("_", 1)[-1]
    return tail if tail else str(design_id)


def fmt_kd(value) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "NA"
    value = float(value)
    if value >= 1000:
        return f"{value:.0f}"
    if abs(value - round(value)) < 1e-6:
        return f"{value:.0f}"
    return f"{value:.1f}"


def fmt_float(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "NA"
    return f"{float(value):.{digits}f}"


def fmt_p(value) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "NA"
    value = float(value)
    if value < 1e-3:
        return f"{value:.1e}"
    return f"{value:.3f}"


def split_col_args(values) -> list[str]:
    if not values:
        return []
    out = []
    for raw in values:
        out.extend([part.strip() for part in str(raw).split(",") if part.strip()])
    return out


def to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        value = float(obj)
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None or isinstance(obj, (str, int)):
        return obj
    return str(obj)


def parse_bool_series(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.fillna(False)
    text = series.astype(str).str.strip().str.lower()
    return text.isin({"true", "1", "yes", "y", "t"})


def read_table(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(f"File not found: {path}")
    frame = pd.read_csv(path)
    if "design_id" not in frame.columns:
        frame = pd.read_csv(path, sep="\t")
    if "design_id" not in frame.columns:
        raise SystemExit(f"{path} has no design_id column. Columns: {list(frame.columns)}")
    frame = frame.copy()
    frame["design_id"] = frame["design_id"].astype(str).str.strip()
    if frame["design_id"].duplicated().any():
        dup = frame.loc[frame["design_id"].duplicated(), "design_id"].iloc[0]
        raise SystemExit(f"Duplicate design_id in {path}: {dup}")
    return frame


def load_ground_truth(path: Path) -> pd.DataFrame:
    frame = read_table(path)
    required = {"design_id", "orig_binder", "adaptyv_binder", "adaptyv_kd_nM"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise SystemExit(f"Ground truth missing columns: {missing}")
    out = pd.DataFrame({"design_id": frame["design_id"]})
    out["orig_binder"] = parse_bool_series(frame["orig_binder"])
    binder = frame["adaptyv_binder"].fillna("").astype(str).str.strip().str.lower()
    binder = binder.replace({"": "none", "nan": "none"})
    unknown = sorted(set(binder.unique()) - {"strong", "weak", "none"})
    if unknown:
        print(
            f"Warning: unexpected adaptyv_binder values treated as non-calls: {unknown}",
            file=sys.stderr,
        )
    out["binder"] = binder
    out["kd_str"] = frame["adaptyv_kd_str"].astype(str).where(frame["adaptyv_kd_str"].notna(), "")
    out.loc[out["kd_str"].str.lower().isin(["nan", "none"]), "kd_str"] = ""
    out["kd_nM"] = pd.to_numeric(frame["adaptyv_kd_nM"], errors="coerce")
    out.loc[~np.isfinite(out["kd_nM"]) | (out["kd_nM"] <= 0), "kd_nM"] = np.nan
    out["kd_M"] = out["kd_nM"] * 1e-9
    out["neg_log10_kd_M"] = -np.log10(out["kd_M"])
    out["is_pos"] = out["binder"].isin(["strong", "weak"])
    out["is_strong"] = out["binder"].eq("strong")
    out["is_orig_confirmed"] = out["orig_binder"] & out["binder"].ne("none")
    return out


def load_scores(path: Path, gt_ids: set[str]) -> pd.DataFrame:
    frame = read_table(path)
    leaked = [c for c in frame.columns if c != "design_id" and c.lower() in {x.lower() for x in LABEL_COLUMNS}]
    if leaked:
        print(
            f"Warning: ignoring label-like columns present in the score file: {leaked}",
            file=sys.stderr,
        )
        frame = frame.drop(columns=leaked)
    extra = sorted(set(frame["design_id"]) - gt_ids)
    if extra:
        print(f"Warning: ignoring {len(extra)} score rows that are not in the ground truth.", file=sys.stderr)
        frame = frame.loc[frame["design_id"].isin(gt_ids)].copy()
    missing = sorted(gt_ids - set(frame["design_id"]))
    if missing:
        preview = ", ".join(missing[:5])
        raise SystemExit(
            f"Scores are missing {len(missing)} ground-truth designs (e.g. {preview}). "
            "Refusing to rank an incomplete blind set."
        )
    return frame.reset_index(drop=True)


def numeric_score_columns(scores: pd.DataFrame) -> list[str]:
    cols = []
    for col in scores.columns:
        if col == "design_id":
            continue
        if col.lower() in {c.lower() for c in LABEL_COLUMNS}:
            continue
        numeric = pd.to_numeric(scores[col], errors="coerce")
        if numeric.notna().any():
            cols.append(col)
    preferred = [c for c in PREFERRED_RANK_COLS if c in cols]
    rest = sorted(c for c in cols if c not in preferred)
    return preferred + rest


def higher_is_better(col: str, force_high: set[str], force_low: set[str]) -> tuple[bool, str]:
    if col in force_high and col in force_low:
        raise SystemExit(f"{col} is listed as both higher-is-better and lower-is-better.")
    if col in force_high:
        return True, "cli"
    if col in force_low:
        return False, "cli"
    name = col.lower().replace("ipsae", "").replace("iptm", "")
    if _LOWER_TOKEN.search(col) or re.search(r"pae|rmsd|clash", name, flags=re.IGNORECASE):
        return False, "heuristic"
    return True, "heuristic"


def rank_column(design_ids: pd.Series, values: pd.Series, higher: bool) -> pd.DataFrame:
    table = pd.DataFrame({"design_id": design_ids.to_numpy(), "score": pd.to_numeric(values, errors="coerce")})
    if higher:
        table["_key"] = table["score"].fillna(-np.inf)
        ascending = False
    else:
        table["_key"] = table["score"].fillna(np.inf)
        ascending = True
    table = table.sort_values(["_key", "design_id"], ascending=[ascending, True], kind="mergesort")
    table["rank"] = np.arange(1, len(table) + 1)
    return table.reset_index(drop=True)


def _finite(value):
    if value is None:
        return False
    try:
        return bool(np.isfinite(value))
    except TypeError:
        return False


def safe_auc(y_true: np.ndarray, y_score: np.ndarray):
    mask = np.isfinite(y_score) & np.isfinite(y_true)
    y = y_true[mask].astype(int)
    s = y_score[mask].astype(float)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0 or len(y) < 2 or np.unique(s).size < 2:
        return None, n_pos, n_neg
    try:
        auc = float(roc_auc_score(y, s))
    except ValueError:
        return None, n_pos, n_neg
    if not math.isfinite(auc):
        return None, n_pos, n_neg
    return auc, n_pos, n_neg


def safe_spearman(score: np.ndarray, target: np.ndarray):
    mask = np.isfinite(score) & np.isfinite(target)
    n = int(mask.sum())
    if n < 3 or np.unique(score[mask]).size < 2 or np.unique(target[mask]).size < 2:
        return None, None, n
    rho, pvalue = spearmanr(score[mask], target[mask])
    rho = float(rho)
    pvalue = float(pvalue)
    if not math.isfinite(rho):
        return None, None, n
    if not math.isfinite(pvalue):
        pvalue = None
    return rho, pvalue, n


def evaluate_rule(merged: pd.DataFrame, col: str, higher: bool, source: str, top_k: int) -> dict:
    ranked = rank_column(merged["design_id"], merged[col], higher)
    by_id = merged.set_index("design_id", drop=False)
    ranked = ranked.merge(
        by_id[
            [
                "binder",
                "kd_nM",
                "kd_str",
                "neg_log10_kd_M",
                "is_pos",
                "is_strong",
                "is_orig_confirmed",
            ]
        ],
        left_on="design_id",
        right_index=True,
        how="left",
    )
    n = len(ranked)
    k = min(top_k, n)
    top = ranked.loc[ranked["rank"] <= k]
    outside = ranked.loc[ranked["rank"] > k]

    def hit_ids(mask_col: str) -> list[str]:
        return top.loc[top[mask_col].astype(bool), "design_id"].tolist()

    hits = {
        "retest_positive": hit_ids("is_pos"),
        "strong": hit_ids("is_strong"),
        "orig_confirmed": hit_ids("is_orig_confirmed"),
    }

    top_fitted = top.loc[np.isfinite(top["kd_nM"])].sort_values(
        ["kd_nM", "rank", "design_id"], ascending=[True, True, True], kind="mergesort"
    )
    if top_fitted.empty:
        best = None
    else:
        row = top_fitted.iloc[0]
        best = {
            "design_id": row["design_id"],
            "rank": int(row["rank"]),
            "kd_nM": float(row["kd_nM"]),
            "binder": row["binder"],
            "kd_str": row["kd_str"] or None,
        }

    missed_pool = outside.loc[outside["is_pos"].astype(bool) & np.isfinite(outside["kd_nM"])]
    missed_pool = missed_pool.sort_values(
        ["kd_nM", "rank", "design_id"], ascending=[True, True, True], kind="mergesort"
    )
    if missed_pool.empty:
        missed = None
    else:
        row = missed_pool.iloc[0]
        missed = {
            "design_id": row["design_id"],
            "rank": int(row["rank"]),
            "kd_nM": float(row["kd_nM"]),
            "binder": row["binder"],
            "kd_str": row["kd_str"] or None,
        }

    oriented = ranked["score"].to_numpy(dtype=float)
    if not higher:
        oriented = -oriented
    auc, n_pos_auc, n_neg_auc = safe_auc(ranked["is_pos"].to_numpy(dtype=float), oriented)
    rho, pvalue, n_spear = safe_spearman(
        ranked["score"].to_numpy(dtype=float),
        ranked["neg_log10_kd_M"].to_numpy(dtype=float),
    )
    rho_oriented = None if rho is None else (rho if higher else -rho)

    cutoff_row = ranked.loc[ranked["rank"] == k]
    cutoff = None
    if not cutoff_row.empty and _finite(cutoff_row.iloc[0]["score"]):
        cutoff = float(cutoff_row.iloc[0]["score"])

    global_fitted = ranked.loc[np.isfinite(ranked["kd_nM"])].sort_values(
        ["kd_nM", "rank"], ascending=[True, True], kind="mergesort"
    )
    if global_fitted.empty:
        global_best = None
    else:
        row = global_fitted.iloc[0]
        global_best = {
            "design_id": row["design_id"],
            "rank": int(row["rank"]),
            "kd_nM": float(row["kd_nM"]),
            "binder": row["binder"],
            "inside_top_k": bool(int(row["rank"]) <= k),
        }

    n_tied = 0
    if cutoff is not None:
        n_tied = int(ranked["score"].eq(cutoff).sum())

    return {
        "rank_col": col,
        "higher_is_better": higher,
        "direction_source": source,
        "direction_label": "高分优先" if higher else "低分优先",
        "top_k_requested": top_k,
        "top_k_effective": k,
        "n_designs": n,
        "n_nonfinite_scores": int((~np.isfinite(ranked["score"])).sum()),
        "n_tied_at_cutoff": n_tied,
        "cutoff_score": cutoff,
        "top20_hits_retest_positive": len(hits["retest_positive"]),
        "top20_hits_strong": len(hits["strong"]),
        "top20_hits_orig_confirmed": len(hits["orig_confirmed"]),
        "top20_hit_ids": hits,
        "n_retest_positive_outside_top_k": int(outside["is_pos"].sum()),
        "n_strong_outside_top_k": int(outside["is_strong"].sum()),
        "best_kd_in_top_k": best,
        "missed_strongest_positive": missed,
        "global_best_fitted_kd": global_best,
        "roc_auc": auc,
        "roc_auc_n_pos": n_pos_auc,
        "roc_auc_n_neg": n_neg_auc,
        "roc_auc_note": "Score is oriented so that larger values favour a retest positive.",
        "spearman_rho": rho,
        "spearman_pvalue": pvalue,
        "spearman_n": n_spear,
        "spearman_rho_oriented": rho_oriented,
        "spearman_target": "-log10(KD_M)",
        "_order": ranked["design_id"].tolist(),
        "_scores": [
            None if not _finite(v) else float(v) for v in ranked["score"].tolist()
        ],
    }


def cohort_block(merged: pd.DataFrame) -> dict:
    return {
        "n_designs": int(len(merged)),
        "n_retest_positive": int(merged["is_pos"].sum()),
        "n_strong": int(merged["is_strong"].sum()),
        "n_weak": int(merged["binder"].eq("weak").sum()),
        "n_none": int(merged["binder"].eq("none").sum()),
        "n_orig_confirmed": int(merged["is_orig_confirmed"].sum()),
        "n_fitted_kd": int(np.isfinite(merged["kd_nM"]).sum()),
    }


def build_summary(merged: pd.DataFrame, rules: list[dict], scores_path: Path, gt_path: Path, top_k: int) -> dict:
    public_rules = []
    for rule in rules:
        public = {k: v for k, v in rule.items() if not k.startswith("_")}
        public_rules.append(public)
    return {
        "task": "IL-7Ra 42-design Adaptyv retest unblinding",
        "scores": str(scores_path),
        "ground_truth": str(gt_path),
        "top_k": top_k,
        "tie_break": "design_id ascending",
        "rank_definition": (
            "Unique ranks 1..N. Non-finite scores are placed after every finite score. "
            "Ties are broken by design_id ascending."
        ),
        "definitions": {
            "retest_positive": "adaptyv_binder in {strong, weak}",
            "strong": "adaptyv_binder == strong",
            "orig_confirmed": "orig_binder is true AND adaptyv_binder != none",
            "best_kd_in_top_k": "Minimum fitted KD (nM) among designs ranked 1..top_k",
            "missed_strongest_positive": (
                "Among retest positives ranked worse than top_k that have a fitted KD, "
                "the minimum KD. Rank, design_id and KD are reported for that design."
            ),
            "roc_auc": "Retest positive vs not, using the rank-oriented score.",
            "spearman": "Spearman correlation of the raw score with -log10(KD in M), fitted KD only.",
        },
        "cohort": cohort_block(merged),
        "rules": public_rules,
    }


def write_markdown(summary: dict, path: Path) -> None:
    cohort = summary["cohort"]
    k = summary["top_k"]
    lines = [
        "# IL-7Rα 42 条独立复测盲选揭盲汇总",
        "",
        f"- 设计数：{cohort['n_designs']}",
        f"- 选择预算：Top {k}",
        f"- 复测阳性（strong 或 weak）：{cohort['n_retest_positive']} "
        f"（strong {cohort['n_strong']}，weak {cohort['n_weak']}，none {cohort['n_none']}）",
        f"- 原始筛选为阳性且复测不是 none：{cohort['n_orig_confirmed']}",
        f"- 有拟合 \\(K_D\\) 的设计：{cohort['n_fitted_kd']}",
        "- 名次：有限分数在前，非有限分数垫后；并列按 `design_id` 升序打破，名次为 1..N 且互不重复。",
        "- 三项命中口径互相重叠，不是互斥分类。",
        "- ROC-AUC 已按排序方向定向（分数越大越倾向复测阳性）。Spearman ρ 是原始分数与 "
        "−log10(KD/M) 的相关；ρ定向在「低分优先」的指标上取相反数，使正值表示与更紧结合一致。",
        "",
        "## Top "
        + str(k)
        + " 预算",
        "",
        "| 排序规则 | 方向 | 复测阳性 | Strong | 原始且复测阳性 | 最佳 KD (nM) | 最佳 KD 设计 | 漏选最强阳性 | 漏选名次 | 漏选 KD (nM) |",
        "|---|---|---:|---:|---:|---:|---|---|---:|---:|",
    ]
    n_pos = cohort["n_retest_positive"]
    n_strong = cohort["n_strong"]
    n_orig = cohort["n_orig_confirmed"]
    for rule in summary["rules"]:
        best = rule["best_kd_in_top_k"]
        missed = rule["missed_strongest_positive"]
        lines.append(
            "| {name} | {direction} | {h1}/{n1} | {h2}/{n2} | {h3}/{n3} | {kd} | {kid} | {mid} | {mrank} | {mkd} |".format(
                name=pretty_flat(rule["rank_col"]),
                direction=rule["direction_label"],
                h1=rule["top20_hits_retest_positive"],
                n1=n_pos,
                h2=rule["top20_hits_strong"],
                n2=n_strong,
                h3=rule["top20_hits_orig_confirmed"],
                n3=n_orig,
                kd=fmt_kd(None if best is None else best["kd_nM"]),
                kid="—" if best is None else short_id(best["design_id"]),
                mid="—" if missed is None else short_id(missed["design_id"]),
                mrank="—" if missed is None else missed["rank"],
                mkd=fmt_kd(None if missed is None else missed["kd_nM"]),
            )
        )
    lines.extend(
        [
            "",
            "## 区分度",
            "",
            "| 排序规则 | ROC-AUC | 阳性/阴性 | Spearman ρ | p | n | ρ定向 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for rule in summary["rules"]:
        lines.append(
            "| {name} | {auc} | {np_}/{nn} | {rho} | {p} | {n} | {oro} |".format(
                name=pretty_flat(rule["rank_col"]),
                auc=fmt_float(rule["roc_auc"]),
                np_=rule["roc_auc_n_pos"],
                nn=rule["roc_auc_n_neg"],
                rho=fmt_float(rule["spearman_rho"]),
                p=fmt_p(rule["spearman_pvalue"]),
                n=rule["spearman_n"],
                oro=fmt_float(rule["spearman_rho_oriented"]),
            )
        )
    lines.extend(["", "## 各规则 Top 名单", ""])
    for rule in summary["rules"]:
        lines.append(f"### {pretty_flat(rule['rank_col'])}")
        lines.append("")
        ids = rule["top20_hit_ids"]
        lines.append(
            "- 复测阳性："
            + (", ".join(short_id(i) for i in ids["retest_positive"]) or "无")
        )
        lines.append("- Strong：" + (", ".join(short_id(i) for i in ids["strong"]) or "无"))
        lines.append(
            "- 原始且复测阳性："
            + (", ".join(short_id(i) for i in ids["orig_confirmed"]) or "无")
        )
        best = rule["best_kd_in_top_k"]
        if best is None:
            lines.append("- Top 内没有拟合出的 KD。")
        else:
            lines.append(
                f"- Top 内最佳 KD：{short_id(best['design_id'])}，"
                f"{fmt_kd(best['kd_nM'])} nM（{best['binder']}，名次 {best['rank']}）。"
            )
        missed = rule["missed_strongest_positive"]
        if missed is None:
            lines.append("- 预算之外没有带拟合 KD 的复测阳性。")
        else:
            lines.append(
                f"- 漏选的最强复测阳性：{short_id(missed['design_id'])}，"
                f"名次 {missed['rank']}，{fmt_kd(missed['kd_nM'])} nM（{missed['binder']}）。"
            )
        if rule["n_tied_at_cutoff"] > 1:
            lines.append(
                f"- 截断分数上有 {rule['n_tied_at_cutoff']} 条并列，名次由 design_id 升序决定。"
            )
        lines.append("")
    lines.append(
        "Spearman 只使用拟合出正的 KD 的设计。KD 以摩尔为单位取 −log10，与以 nM 取 −log10 只差一个常数，秩相关相同。"
    )
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_rank_table(merged: pd.DataFrame, rules: list[dict], path: Path) -> None:
    table = merged[
        ["design_id", "orig_binder", "binder", "kd_nM", "kd_str", "neg_log10_kd_M"]
    ].rename(columns={"binder": "adaptyv_binder", "kd_nM": "adaptyv_kd_nM", "kd_str": "adaptyv_kd_str"})
    table = table.copy()
    for rule in rules:
        col = rule["rank_col"]
        score_map = dict(zip(rule["_order"], rule["_scores"]))
        rank_map = {design_id: rank for rank, design_id in enumerate(rule["_order"], start=1)}
        table[col] = table["design_id"].map(score_map)
        table[f"{col}_rank"] = table["design_id"].map(rank_map)
    table.sort_values("design_id", key=lambda s: s.map(_design_sort_key)).to_csv(path, index=False)


def _design_sort_key(design_id: str):
    tail = str(design_id).rsplit("_", 1)[-1]
    if tail.isdigit():
        return (0, int(tail), str(design_id))
    return (1, 0, str(design_id))


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def _style():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Liberation Sans", "Nimbus Sans", "DejaVu Sans"],
            "font.size": 7,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "axes.linewidth": 0.6,
            "axes.edgecolor": COL_INK,
            "axes.labelcolor": COL_INK,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.color": COL_INK,
            "ytick.color": COL_INK,
            "legend.fontsize": 6.2,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _despine(ax, keep_left=True, keep_bottom=True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(keep_left)
    ax.spines["bottom"].set_visible(keep_bottom)
    ax.tick_params(direction="out", pad=2)


def _panel_letter(ax, letter: str):
    ax.text(
        -0.02,
        1.07,
        letter,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        ha="right",
        va="bottom",
        color="black",
        clip_on=False,
    )


def _boxes(fig, artists):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    return [artist.get_window_extent(renderer).expanded(1.03, 1.12) for artist in artists]


def _overlaps(boxes) -> bool:
    for i, j in combinations(range(len(boxes)), 2):
        if boxes[i].overlaps(boxes[j]):
            return True
    return False


def _hide_overlapping_texts(fig, texts) -> int:
    """Hide later texts until no pairwise overlap remains. Returns how many were hidden."""
    visible = [t for t in texts if t.get_visible()]
    hidden = 0
    # A handful of labels; quadratic passes are cheap and stable.
    for _ in range(len(visible)):
        boxes = _boxes(fig, visible)
        pair = None
        for i, j in combinations(range(len(visible)), 2):
            if boxes[i].overlaps(boxes[j]):
                pair = (i, j)
                break
        if pair is None:
            break
        drop = max(pair)
        visible[drop].set_visible(False)
        hidden += 1
        visible.pop(drop)
    return hidden


def _binder_color(binder: str) -> str:
    if binder == "strong":
        return COL_STRONG
    if binder == "weak":
        return COL_WEAK
    return COL_NONE


def _strong_norm(merged: pd.DataFrame):
    values = merged.loc[merged["is_strong"] & np.isfinite(merged["neg_log10_kd_M"]), "neg_log10_kd_M"]
    if values.empty:
        return None
    lo = float(values.min())
    hi = float(values.max())
    if abs(hi - lo) < 1e-6:
        lo -= 0.25
        hi += 0.25
    pad = 0.08 * (hi - lo)
    return Normalize(vmin=lo - pad, vmax=hi + pad)


def plot_figure(merged: pd.DataFrame, rules: list[dict], scatter_cols: list[str], top_k: int, png_path: Path, dpi: int):
    _style()
    by_col = {rule["rank_col"]: rule for rule in rules}
    n_rules = len(rules)
    n_sc = max(1, len(scatter_cols))
    if n_rules <= 4:
        width, width_ratios = 7.55, [1.08, 1.20]
        height = 8.05
        height_ratios = [1.28, 1.02]
        margins = dict(left=0.072, right=0.905, bottom=0.108, top=0.875, hspace=0.52, wspace=0.32)
    elif n_rules == 5:
        width, width_ratios = 8.35, [1.20, 1.10]
        height = 8.05
        height_ratios = [1.28, 1.02]
        margins = dict(left=0.072, right=0.905, bottom=0.108, top=0.875, hspace=0.52, wspace=0.32)
    elif n_rules <= 8:
        width, width_ratios = min(9.6, 6.7 + 0.45 * n_rules), [1.32, 1.02]
        height = min(9.8, 7.2 + 0.2 * n_rules)
        height_ratios = [1.28, 1.02]
        margins = dict(left=0.072, right=0.905, bottom=0.108, top=0.875, hspace=0.52, wspace=0.32)
    else:
        # Keep category names horizontal when many rankers share one figure.
        width = 6.85 + 0.48 * n_rules
        width_ratios = [1.58, 1.16]
        height = 7.85 + 0.14 * n_rules
        height_ratios = [1.18, 1.12]
        margins = dict(left=0.102, right=0.918, bottom=0.122, top=0.908, hspace=0.44, wspace=0.26)
    # Layout math uses a modest dpi; the file is written at the requested dpi.
    fig = plt.figure(figsize=(width, height), dpi=min(dpi, 160))
    outer = fig.add_gridspec(
        2,
        2,
        height_ratios=height_ratios,
        width_ratios=width_ratios,
        **margins,
    )
    gs_a = outer[0, 0].subgridspec(2, 1, height_ratios=[1.38, 1.0], hspace=0.12)
    gs_b = outer[0, 1].subgridspec(2, n_sc, height_ratios=[0.16, 1.0], hspace=0.12, wspace=0.20)
    ax_hits = fig.add_subplot(gs_a[0])
    ax_kd = fig.add_subplot(gs_a[1], sharex=ax_hits)
    ax_c = fig.add_subplot(outer[1, :])

    _draw_panel_a(ax_hits, ax_kd, rules, fig)
    scatter_axes = _draw_panel_b(fig, gs_b, merged, by_col, scatter_cols)
    _draw_panel_c(fig, ax_c, merged, rules, top_k)

    _panel_letter(ax_hits, "A")
    _panel_letter(scatter_axes[0][0], "B")
    _panel_letter(ax_c, "C")

    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _draw_panel_a(ax_hits, ax_kd, rules, fig):
    keys = ["retest_positive", "strong", "orig_confirmed"]
    n = len(rules)
    x = np.arange(n)
    width = 0.24
    offsets = np.linspace(-(len(keys) - 1) / 2, (len(keys) - 1) / 2, len(keys)) * width
    count_map = {
        "retest_positive": "top20_hits_retest_positive",
        "strong": "top20_hits_strong",
        "orig_confirmed": "top20_hits_orig_confirmed",
    }
    bar_texts = []
    max_count = 0
    for key, offset in zip(keys, offsets):
        heights = [rule[count_map[key]] for rule in rules]
        max_count = max(max_count, max(heights) if heights else 0)
        bars = ax_hits.bar(
            x + offset,
            heights,
            width=width * 0.92,
            color=BAR_COLORS[key],
            label=BAR_LABELS[key],
            zorder=2,
            linewidth=0,
        )
        for rect, height in zip(bars, heights):
            if height <= 0:
                continue
            bar_texts.append(
                ax_hits.text(
                    rect.get_x() + rect.get_width() / 2,
                    height + 0.25,
                    str(int(height)),
                    ha="center",
                    va="bottom",
                    fontsize=5.6,
                    color=COL_INK,
                    clip_on=False,
                    zorder=3,
                )
            )
    ax_hits.set_ylabel("Hits in top 20")
    ax_hits.set_ylim(0, max(5.0, max_count + 2.4))
    ax_hits.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    ax_hits.yaxis.grid(True, linestyle=":", linewidth=0.4, color="#E2E2E2", zorder=0)
    ax_hits.set_axisbelow(True)
    _despine(ax_hits)
    ax_hits.tick_params(axis="x", labelbottom=False, length=0)
    ax_hits.set_xlim(-0.55, n - 0.45)
    legend = ax_hits.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=3,
        borderaxespad=0.0,
        handlelength=1.15,
        columnspacing=0.85,
        handletextpad=0.4,
    )
    for text in legend.get_texts():
        text.set_color(COL_INK)

    kd_vals = []
    for rule in rules:
        best = rule["best_kd_in_top_k"]
        kd_vals.append(np.nan if best is None else best["kd_nM"])
    finite = [v for v in kd_vals if np.isfinite(v)]
    if finite:
        ymin = min(finite) / 2.6
        ymax = max(finite) * 3.2
        if ymin <= 0:
            ymin = min(finite) * 0.4
        ax_kd.set_ylim(ymin, ymax)
    else:
        ax_kd.set_ylim(1, 1e4)
    ax_kd.set_yscale("log")
    kd_texts = []
    for i, value in enumerate(kd_vals):
        if not np.isfinite(value):
            kd_texts.append(
                ax_kd.text(
                    i,
                    ax_kd.get_ylim()[0] * 1.35,
                    "n.d.",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    color=COL_MUTED,
                )
            )
            continue
        ax_kd.scatter(
            [i],
            [value],
            s=28,
            color=COL_NAVY,
            zorder=3,
            linewidths=0,
        )
        kd_texts.append(
            ax_kd.text(
                i,
                value * 1.28,
                fmt_kd(value),
                ha="center",
                va="bottom",
                fontsize=6,
                color=COL_INK,
                clip_on=False,
            )
        )
    ax_kd.set_ylabel("Best KD in top 20 (nM)")
    _apply_kd_ticks(ax_kd)
    tick_labels = [pretty_lines(rule["rank_col"]) for rule in rules]
    ax_kd.set_xticks(x)
    ax_kd.set_xticklabels(tick_labels)
    label_size = 6.5 if n <= 4 else 6.2 if n <= 5 else (6.0 if n <= 8 else 6.4)
    for label in ax_kd.get_xticklabels():
        label.set_fontsize(label_size)
        label.set_linespacing(0.92)
    _despine(ax_kd)
    # Shrink horizontal labels if neighbouring names collide. Do not rotate them:
    # rotation made the category names cross each other.
    fig.canvas.draw()
    labels = list(ax_kd.get_xticklabels())
    for _ in range(6):
        if not labels or not _overlaps(_boxes(fig, labels)):
            break
        label_size = max(4.8, label_size - 0.35)
        for label in labels:
            label.set_fontsize(label_size)
        fig.canvas.draw()
    _hide_overlapping_texts(fig, bar_texts)
    _hide_overlapping_texts(fig, kd_texts)


def _limit_scatter_yticks(ax, y_min: float, y_max: float):
    """Keep integer ticks inside the data range so the label rail stays unnumbered."""
    lo = math.floor(y_min)
    hi = math.ceil(y_max)
    ticks = [tick for tick in range(lo, hi + 1) if y_min - 0.2 <= tick <= y_max + 0.25]
    if not ticks:
        ticks = [round((y_min + y_max) / 2)]
    ax.set_yticks(ticks)


def _format_kd_tick(value, _pos) -> str:
    if value is None or not np.isfinite(value) or value <= 0:
        return ""
    if value >= 10:
        return f"{value:.0f}"
    return f"{value:g}"


def _apply_kd_ticks(ax):
    ymin, ymax = ax.get_ylim()
    candidates = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
    inside = [c for c in candidates if ymin * 1.05 < c < ymax / 1.05]
    if len(inside) > 4:
        pick = np.linspace(0, len(inside) - 1, 4)
        inside = [inside[int(round(i))] for i in pick]
        inside = list(dict.fromkeys(inside))
    if inside:
        ax.set_yticks(inside)
        ax.set_yticklabels([_format_kd_tick(v, None) for v in inside])
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="y", which="minor", length=1.6, width=0.4)


def _data_to_axes(ax, x, y):
    px, py = ax.transData.transform((x, y))
    return ax.transAxes.inverted().transform((px, py))


def _pack_label_x(raw_x, halves, gap=0.03):
    """Place labels left-to-right inside the axes, preserving point order.

    Separation wins over hugging the point. A shared rail then drops leaders
    that cannot cross. The extra gap covers the collision check's box padding.
    """
    n = len(raw_x)
    sep = [(halves[i] + halves[i + 1]) * 1.08 + gap for i in range(n - 1)]
    lo = [h + 0.016 for h in halves]
    hi = [1.0 - h - 0.016 for h in halves]
    xs = [float(min(max(raw_x[i], lo[i]), hi[i])) for i in range(n)]
    for i in range(1, n):
        xs[i] = max(xs[i], xs[i - 1] + sep[i - 1])
    overflow = xs[-1] - hi[-1]
    if overflow > 0:
        xs = [x - overflow for x in xs]
    underflow = lo[0] - xs[0]
    if underflow > 0:
        xs = [x + underflow for x in xs]
        overflow = xs[-1] - hi[-1]
        if overflow > 0:
            # Not enough room for the full gap: slide back and keep a smaller gap.
            xs = [x - overflow for x in xs]
            room = hi[-1] - lo[0]
            need = sum(sep)
            if need > 0 and room < need + 1e-6:
                scale = max(0.35, room / need)
                cursor = lo[0]
                xs = [cursor]
                for i in range(n - 1):
                    cursor += sep[i] * scale
                    xs.append(cursor)
    return [float(x) for x in xs]


def _place_binder_labels(fig, ax, items, vline, other_xy):
    """Park the tightest binders on one rail above the points.

    Two-line labels are narrow enough to sit near their own points. They keep
    point order, so the leaders do not cross, and the boxes stay inside the axes.
    """
    del vline, other_xy
    if not items:
        return []
    ordered = sorted(items, key=lambda item: (item["x"], -item["y"], item["text"]))
    chosen = None
    for fontsize in (5.6, 5.3, 5.0):
        probe = []
        for item in ordered:
            probe.append(
                ax.text(
                    0.5,
                    0.5,
                    item["text"],
                    transform=ax.transAxes,
                    fontsize=fontsize,
                    ha="center",
                    va="center",
                    alpha=0,
                    linespacing=0.9,
                    bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none"},
                    zorder=0,
                )
            )
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        ax_bb = ax.get_window_extent(renderer)
        halves = []
        for text in probe:
            halves.append(0.5 * text.get_window_extent(renderer).width / max(ax_bb.width, 1))
            text.remove()
        needed = sum(2 * h for h in halves) + 0.012 * max(0, len(ordered) - 1)
        chosen = (fontsize, halves)
        if needed <= 0.96:
            break
    fontsize, halves = chosen
    raw_x = [float(_data_to_axes(ax, item["x"], item["y"])[0]) for item in ordered]
    xs = _pack_label_x(raw_x, halves)
    annotations = []
    for item, x in zip(ordered, xs):
        annotations.append(
            ax.annotate(
                item["text"],
                xy=(item["x"], item["y"]),
                xytext=(float(x), 0.845),
                textcoords="axes fraction",
                fontsize=fontsize,
                ha="center",
                va="center",
                linespacing=0.9,
                color=COL_INK,
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#6B6B6B",
                    "lw": 0.4,
                    "shrinkA": 1.0,
                    "shrinkB": 3.2,
                },
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.97},
                zorder=6,
                annotation_clip=False,
            )
        )
    _warn_if_labels_collide(fig, ax, annotations, ordered)
    return annotations


def _label_box(ann, renderer):
    """Text box only. Annotation.get_window_extent also covers the leader line."""
    patch = ann.get_bbox_patch()
    if patch is not None:
        return patch.get_window_extent(renderer).expanded(1.03, 1.08)
    return ann.get_window_extent(renderer).expanded(1.03, 1.08)


def _warn_if_labels_collide(fig, ax, annotations, items):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [_label_box(ann, renderer) for ann in annotations]
    ax_bb = ax.get_window_extent(renderer)
    problems = []
    for i, box in enumerate(boxes):
        if (
            box.x0 < ax_bb.x0 - 1
            or box.x1 > ax_bb.x1 + 1
            or box.y0 < ax_bb.y0 - 1
            or box.y1 > ax_bb.y1 + 1
        ):
            problems.append(f"{items[i]['text']} extends outside the axes")
        for j in range(i + 1, len(boxes)):
            if box.overlaps(boxes[j]):
                problems.append(f"{items[i]['text']} overlaps {items[j]['text']}")
        for item in items:
            px, py = ax.transData.transform((item["x"], item["y"]))
            if box.x0 <= px <= box.x1 and box.y0 <= py <= box.y1:
                problems.append(f"{items[i]['text']} covers a binder point")
                break
    for label in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        if not label.get_visible() or not label.get_text():
            continue
        tick_box = label.get_window_extent(renderer)
        for i, box in enumerate(boxes):
            if box.overlaps(tick_box):
                problems.append(f"{items[i]['text']} overlaps a tick label")
    if problems:
        print("Warning: panel B labels still collide:\n  " + "\n  ".join(problems), file=sys.stderr)


def _draw_panel_b(fig, gs_b, merged, by_col, scatter_cols):
    axes = []
    y_all = merged.loc[np.isfinite(merged["neg_log10_kd_M"]), "neg_log10_kd_M"]
    if y_all.empty:
        y_lo, y_hi = 4.0, 8.0
    else:
        y_min = float(y_all.min())
        y_max = float(y_all.max())
        span = max(y_max - y_min, 0.6)
        # Data occupies axes-fraction ~0.10–0.66. Labels sit in the open band above it.
        y_lo = y_min - (0.10 / 0.56) * span
        y_hi = y_max + (0.34 / 0.56) * span
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_STRONG, markeredgecolor="white",
               markeredgewidth=0.4, markersize=5.5, label="Strong"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_WEAK, markeredgecolor="white",
               markeredgewidth=0.4, markersize=5.5, label="Weak"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COL_NONE, markeredgecolor="white",
               markeredgewidth=0.4, markersize=5.5, label="Non-binder"),
        Line2D([0], [0], color=COL_INK, linestyle=(0, (3, 1.8)), linewidth=0.8, label="Top 20 cutoff"),
    ]
    first_rug = None
    for i, col in enumerate(scatter_cols):
        ax_rug = fig.add_subplot(gs_b[0, i])
        ax = fig.add_subplot(gs_b[1, i])
        axes.append((ax_rug, ax))
        if first_rug is None:
            first_rug = ax_rug
        rule = by_col[col]
        order = rule["_order"]
        score_of = dict(zip(order, rule["_scores"]))
        rows = []
        for design_id, rec in merged.set_index("design_id").iterrows():
            value = score_of.get(design_id)
            if value is None or not np.isfinite(value):
                continue
            rows.append(
                {
                    "design_id": design_id,
                    "score": float(value),
                    "binder": rec["binder"],
                    "y": rec["neg_log10_kd_M"],
                    "kd_nM": rec["kd_nM"],
                }
            )
        plot_df = pd.DataFrame(rows)
        cutoff = rule["cutoff_score"]
        finite_x = plot_df["score"].to_numpy() if not plot_df.empty else np.array([0.0, 1.0])
        xmin, xmax = float(np.min(finite_x)), float(np.max(finite_x))
        pad = 0.08 * (xmax - xmin) if xmax > xmin else 0.5
        # Extra lateral room so end-point labels stay inside the axes.
        ax.set_xlim(xmin - pad * 1.35, xmax + pad * 1.85)
        ax.set_ylim(y_lo, y_hi)
        if cutoff is not None and np.isfinite(cutoff):
            left, right = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            # Keep the cutoff out of the label rail so callouts sit on white space.
            y_stop = y0 + 0.72 * (y1 - y0)
            span = (cutoff, right) if rule["higher_is_better"] else (left, cutoff)
            ax.fill_between(
                [span[0], span[1]],
                [y0, y0],
                [y_stop, y_stop],
                color="#3C5488",
                alpha=0.07,
                lw=0,
                zorder=0,
            )
            ax.plot(
                [cutoff, cutoff],
                [y0, y_stop],
                color=COL_INK,
                lw=0.7,
                linestyle=(0, (3, 1.8)),
                solid_capstyle="butt",
                zorder=1,
                clip_on=False,
            )
            ax.set_xlim(left, right)
            ax.set_ylim(y0, y1)
            ax_rug.axvline(cutoff, color=COL_INK, lw=0.7, linestyle=(0, (3, 1.8)), zorder=1)

        # Rug: every scored design, jittered so tied scores stay visible.
        if not plot_df.empty:
            jitter = []
            for design_id in plot_df["design_id"]:
                digest = 0
                for ch in str(design_id):
                    digest = (digest * 33 + ord(ch)) % 997
                jitter.append((digest / 996) * 0.62 + 0.19)
            colors = [_binder_color(b) for b in plot_df["binder"]]
            ax_rug.scatter(
                plot_df["score"],
                jitter,
                s=11,
                c=colors,
                linewidths=0,
                zorder=2,
                clip_on=True,
            )
        ax_rug.set_ylim(0, 1)
        ax_rug.set_yticks([])
        ax_rug.tick_params(axis="x", labelbottom=False, length=0)
        _despine(ax_rug, keep_left=False, keep_bottom=False)
        ax_rug.set_xlim(ax.get_xlim())

        fitted = plot_df.loc[np.isfinite(plot_df["y"])] if not plot_df.empty else plot_df
        if not fitted.empty:
            for binder, marker_color in (("none", COL_NONE), ("weak", COL_WEAK), ("strong", COL_STRONG)):
                part = fitted.loc[fitted["binder"] == binder]
                if part.empty:
                    continue
                ax.scatter(
                    part["score"],
                    part["y"],
                    s=26,
                    c=marker_color,
                    linewidths=0.35,
                    edgecolors="white",
                    zorder=3,
                )
        ax.set_xlabel(pretty_flat(col))
        if i == 0:
            ax.set_ylabel(r"$-\log_{10}\ K_{\mathrm{D}}$ (M)")
        else:
            ax.tick_params(axis="y", labelleft=False)
        _limit_scatter_yticks(ax, y_min if not y_all.empty else y_lo, y_max if not y_all.empty else y_hi)
        _despine(ax)

        # Labels for the three tightest fitted binders that have a score on this axis.
        label_source = merged.loc[np.isfinite(merged["kd_nM"])].nsmallest(3, "kd_nM")
        items = []
        for _, rec in label_source.iterrows():
            value = score_of.get(rec["design_id"])
            if value is None or not np.isfinite(value):
                continue
            items.append(
                {
                    "x": float(value),
                    "y": float(rec["neg_log10_kd_M"]),
                    "text": f"{short_id(rec['design_id'])}\n{fmt_kd(rec['kd_nM'])} nM",
                }
            )
        other_xy = []
        if not fitted.empty:
            other_xy = [(float(r.score), float(r.y)) for r in fitted.itertuples()]
        vline = cutoff if cutoff is not None and np.isfinite(cutoff) else None
        _place_binder_labels(fig, ax, items, vline, other_xy)
        if i == 0:
            ax_rug.set_ylabel("All", fontsize=6, color=COL_MUTED, labelpad=2)

    if first_rug is not None:
        first_rug.legend(
            handles=legend_handles,
            loc="lower left",
            bbox_to_anchor=(0.0, 1.28),
            ncol=4,
            borderaxespad=0.0,
            handlelength=1.35,
            columnspacing=0.8,
            handletextpad=0.35,
        )
    return axes


def _draw_panel_c(fig, ax, merged, rules, top_k):
    n = len(merged)
    n_rules = len(rules)
    norm = _strong_norm(merged)
    by_id = merged.set_index("design_id")
    for yi, rule in enumerate(rules):
        for rank, design_id in enumerate(rule["_order"], start=1):
            rec = by_id.loc[design_id]
            binder = rec["binder"]
            if binder == "strong" and norm is not None and np.isfinite(rec["neg_log10_kd_M"]):
                color = STRONG_CMAP(norm(float(rec["neg_log10_kd_M"])))
            elif binder == "strong":
                color = COL_STRONG
            elif binder == "weak":
                color = "#F4C36A" if not np.isfinite(rec["kd_nM"]) else "#E6A23C"
            else:
                color = "#E6E6E6"
            ax.add_patch(
                Rectangle(
                    (rank - 0.5, yi - 0.5),
                    1,
                    1,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.35,
                    zorder=2,
                )
            )
        missed = rule["missed_strongest_positive"]
        if missed is not None:
            ax.add_patch(
                Rectangle(
                    (missed["rank"] - 0.5, yi - 0.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="black",
                    linewidth=1.05,
                    zorder=4,
                )
            )
    k_edge = min(top_k, n) + 0.5
    ax.plot([k_edge, k_edge], [-0.5, n_rules - 0.5], color=COL_INK, lw=0.75, linestyle=(0, (3, 1.6)), zorder=5)
    ax.set_xlim(0.5, n + 0.5)
    ax.set_ylim(n_rules - 0.5, -1.15)
    ax.set_yticks(range(n_rules))
    ax.set_yticklabels([pretty_flat(rule["rank_col"]) for rule in rules])
    xticks = [1]
    for tick in (10, 20, 30, 40):
        if 1 < tick < n:
            xticks.append(tick)
    if top_k not in xticks and 1 < top_k < n:
        xticks.append(top_k)
    if n not in xticks:
        xticks.append(n)
    ax.set_xticks(sorted(set(xticks)))
    ax.set_xlabel("Rank (1 = selected first)")
    ax.tick_params(axis="y", length=0)
    _despine(ax, keep_left=False, keep_bottom=True)
    ax.add_patch(
        Rectangle(
            (0.5, -0.5),
            n,
            n_rules,
            fill=False,
            edgecolor="#BDBDBD",
            linewidth=0.5,
            zorder=6,
        )
    )
    mid_top = (1 + min(top_k, n)) / 2
    mid_rest = (min(top_k, n) + 1 + n) / 2
    ax.text(mid_top, -0.82, f"Top {min(top_k, n)}", ha="center", va="center", fontsize=6.4, color=COL_INK)
    if n > top_k:
        ax.text(mid_rest, -0.82, "Outside budget", ha="center", va="center", fontsize=6.4, color=COL_MUTED)

    if norm is not None:
        mappable = plt.cm.ScalarMappable(norm=norm, cmap=STRONG_CMAP)
        mappable.set_array([])
        cbar = fig.colorbar(mappable, ax=ax, fraction=0.03, pad=0.012)
        cbar.set_label(r"Strong binder, $-\log_{10}\ K_{\mathrm{D}}$ (M)", fontsize=6.4)
        cbar.ax.tick_params(labelsize=6, length=2, width=0.4, pad=1)
        cbar.outline.set_linewidth(0.4)
        cbar.outline.set_edgecolor("#888888")

    handles = [
        Patch(facecolor="#E6E6E6", edgecolor="#BDBDBD", linewidth=0.4, label="Non-binder"),
        Patch(facecolor="#F4C36A", edgecolor="white", linewidth=0.4, label="Weak, KD not fit"),
        Patch(facecolor="#E6A23C", edgecolor="white", linewidth=0.4, label="Weak, fitted KD"),
        Patch(facecolor="#E64B35", edgecolor="white", linewidth=0.4, label="Strong"),
        Patch(facecolor="white", edgecolor="black", linewidth=1.0, label="Strongest miss"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
        ncol=5,
        borderaxespad=0.0,
        handlelength=1.1,
        columnspacing=0.9,
        handletextpad=0.4,
    )


def choose_scatter_cols(rank_cols: list[str], explicit: list[str] | None) -> list[str]:
    if explicit:
        missing = [c for c in explicit if c not in rank_cols]
        if missing:
            raise SystemExit(
                "--scatter_cols must be a subset of the evaluated rank columns. "
                f"Missing from --rank_cols: {missing}"
            )
        if len(explicit) > 2:
            print("Warning: panel B shows the first two --scatter_cols.", file=sys.stderr)
        return explicit[:2]
    preferred = [c for c in ("esmfold2_ipsae_max", "composite_score") if c in rank_cols]
    if len(preferred) == 2:
        return preferred
    if len(preferred) == 1:
        other = next((c for c in rank_cols if c not in preferred), None)
        return preferred if other is None else [preferred[0], other]
    return rank_cols[:2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unblind IL-7Rα 42-design scores against the Adaptyv retest and plot recovery.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--scores", required=True, help="Blind score CSV. Must contain design_id and numeric score columns.")
    parser.add_argument("--gt", required=True, help="Ground-truth CSV (blind_42_ground_truth.csv).")
    parser.add_argument("--out_dir", required=True, help="Directory for JSON, Markdown, rank table and the figure.")
    parser.add_argument(
        "--rank_cols",
        nargs="+",
        default=None,
        help="Score columns to rank by, compared side by side. Default: every numeric score column.",
    )
    parser.add_argument(
        "--scatter_cols",
        nargs="+",
        default=None,
        help="One or two rank columns for panel B. Default: esmfold2_ipsae_max and composite_score when both are ranked.",
    )
    parser.add_argument("--top_k", type=int, default=TOP_K_DEFAULT, help="Selection budget.")
    parser.add_argument(
        "--higher_is_better",
        nargs="*",
        default=None,
        help="Columns forced to rank high-to-low. Comma-separated or space-separated.",
    )
    parser.add_argument(
        "--lower_is_better",
        nargs="*",
        default=None,
        help="Columns forced to rank low-to-high (PAE, RMSD, distance).",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Figure resolution.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.top_k < 1:
        raise SystemExit("--top_k must be >= 1")
    if args.dpi < 72:
        raise SystemExit("--dpi must be >= 72")

    scores_path = Path(args.scores)
    gt_path = Path(args.gt)
    out_dir = Path(args.out_dir)
    gt = load_ground_truth(gt_path)
    scores = load_scores(scores_path, set(gt["design_id"]))
    available = numeric_score_columns(scores)
    rank_cols = split_col_args(args.rank_cols) if args.rank_cols else available
    if not rank_cols:
        raise SystemExit(f"No numeric score columns found in {scores_path}.")
    missing = [c for c in rank_cols if c not in scores.columns]
    if missing:
        raise SystemExit(
            f"Rank columns not in the score file: {missing}. Numeric columns: {available}"
        )
    non_numeric = []
    for col in rank_cols:
        if not pd.to_numeric(scores[col], errors="coerce").notna().any():
            non_numeric.append(col)
    if non_numeric:
        raise SystemExit(f"Rank columns have no numeric values: {non_numeric}")

    force_high = set(split_col_args(args.higher_is_better))
    force_low = set(split_col_args(args.lower_is_better))
    unknown_force = (force_high | force_low) - set(rank_cols)
    if unknown_force:
        print(
            f"Warning: direction overrides not among --rank_cols are ignored: {sorted(unknown_force)}",
            file=sys.stderr,
        )

    merged = gt.merge(scores[["design_id", *rank_cols]], on="design_id", how="left", validate="one_to_one")
    rules = []
    for col in rank_cols:
        higher, source = higher_is_better(col, force_high, force_low)
        rules.append(evaluate_rule(merged, col, higher, source, args.top_k))

    scatter_cols = choose_scatter_cols(rank_cols, split_col_args(args.scatter_cols) if args.scatter_cols else None)
    summary = build_summary(merged, rules, scores_path, gt_path, args.top_k)

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "blind_42_summary.json"
    md_path = out_dir / "blind_42_summary.md"
    csv_path = out_dir / "blind_42_ranks.csv"
    png_path = out_dir / "blind_42_unblinding.png"
    json_path.write_text(json.dumps(to_builtin(summary), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_markdown(summary, md_path)
    write_rank_table(merged, rules, csv_path)
    plot_figure(merged, rules, scatter_cols, args.top_k, png_path, args.dpi)

    print(f"Designs: {summary['cohort']['n_designs']}  top_k: {args.top_k}")
    for rule in summary["rules"]:
        best = rule["best_kd_in_top_k"]
        missed = rule["missed_strongest_positive"]
        best_txt = "NA" if best is None else f"{fmt_kd(best['kd_nM'])} nM ({short_id(best['design_id'])})"
        miss_txt = "NA" if missed is None else (
            f"rank {missed['rank']} {short_id(missed['design_id'])} {fmt_kd(missed['kd_nM'])} nM"
        )
        print(
            f"  {rule['rank_col']}: hits {rule['top20_hits_retest_positive']}/"
            f"{rule['top20_hits_strong']}/{rule['top20_hits_orig_confirmed']}  "
            f"best KD {best_txt}  missed {miss_txt}  "
            f"AUC {fmt_float(rule['roc_auc'])}  ρ {fmt_float(rule['spearman_rho'])}"
        )
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
