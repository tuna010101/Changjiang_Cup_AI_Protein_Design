#!/usr/bin/env python3
"""Empirical map of the IL-7Rα consensus cohort on the screening coordinate.

Panel A uses one table for the cloud and the threshold:
  X = mean10, the mean of the ten direction-minimum ipSAE scores
  Y = min10, the lowest of those same ten scores
  The vertical line is the midpoint between rank 15 and rank 16 of mean10,
  which is exactly the boundary of the lowest quintile (0/15 binders).

The 51-design portfolio has no ten-model panel, so it is not drawn on this
axis. A Nadaraya-Watson smooth of the consensus label is shown only where
several nearby designs support it.
"""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import f4p_style
from f4p_style import F4P
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image
from scipy.ndimage import binary_opening, label as cc_label
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[3]
CLAUDE_CSV = ROOT / "data/experimental/claude_il7ra/il7ra_90.csv"
SUMMARY_CSV = (
    ROOT / "data/experimental/claude_il7ra/full_release/data/tables/design_summary.csv"
)
MANIFEST = ROOT / "runs/portfolio_nov30/manifest_51.tsv"
FUNNEL_TSV = ROOT / "runs/portfolio_nov30/funnel_report.tsv"
PROJ_TSV = ROOT / "runs/portfolio_nov30/peak_valley_v2/our51_peak_valley_projection.tsv"
METRICS_JSON = ROOT / "runs/portfolio_nov30/peak_valley_v2/peak_valley_v2_metrics.json"
V2_ASSETS = ROOT / "runs/portfolio_nov30/pymol_renders/v2_assets"
THUMBS_DIR = ROOT / "runs/portfolio_nov30/pymol_renders/thumbs"
OUT_PNG = ROOT / "docs/figures/main_fig3_peak_valley_map.png"
OUT_PDF = ROOT / "docs/figures/main_fig3_peak_valley_map.pdf"

IPSAE10 = [
    "ipsae_min_ef2fast",
    "ipsae_min_ef2full",
    "ipsae_min_ptxv2",
    "ipsae_min_odde",
    "ipsae_min_afm3",
    "ipsae_min_boltz2",
    "ipsae_min_chai1",
    "ipsae_min_of3",
    "ipsae_min_rf3",
    "ipsae_min_af3of3",
]
TRI = ["ipsae_min_ef2full", "ipsae_min_ptxv2", "ipsae_min_boltz2"]
CONTOUR_LEVELS = (0.30, 0.45, 0.60, 0.75)
SUPPORT_NEIGHBORS = 5
CJK = re.compile(r"[\u3400-\u9fff]")
AA_RUN = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{20,}")
FORBIDDEN = (
    "5090",
    "venusg",
    "netsolp",
    "matwings",
    "asterfire",
    "grok",
    "astra",
    "codex",
    "cursor",
    "subagent",
    "gpu",
)


def roc_auc(y, s) -> float:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks_sorted = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks_sorted[i : j + 1] = 0.5 * ((i + 1) + (j + 1))
        i = j + 1
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = ranks_sorted
    sum_pos = float(ranks[y == 1].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def n_at(n: int, frac: float) -> int:
    return int(max(1, min(n - 1, np.floor(n * frac + 0.5))))


def drop20(y, s, id_codes) -> dict:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    id_codes = np.asarray(id_codes)
    n = len(y)
    n_pos = int(y.sum())
    n_neg = n - n_pos
    order_asc = np.lexsort((id_codes, s))
    m = n_at(n, 0.20)
    sel = order_asc[:m]
    tp_lost = int(np.sum(y[sel] == 1))
    fp_cleared = int(np.sum(y[sel] == 0))
    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "m": m,
        "tp_lost": tp_lost,
        "fp_cleared": fp_cleared,
        "tp_retained_frac": (1.0 - tp_lost / n_pos) if n_pos else float("nan"),
        "fp_cleared_frac": (fp_cleared / n_neg) if n_neg else float("nan"),
        "order_asc": order_asc,
        "auc": roc_auc(y, s),
    }


def quintile_table(y, s, id_codes) -> list[dict]:
    info = drop20(y, s, id_codes)
    n = info["n"]
    order = info["order_asc"]
    ranks = np.empty(n, dtype=int)
    ranks[order] = np.arange(n)
    bins = np.minimum((ranks * 5) // n, 4)
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    rows = []
    names = ["Q1", "Q2", "Q3", "Q4", "Q5"]
    for b, name in enumerate(names):
        mask = bins == b
        hits = int(y[mask].sum())
        nb = int(mask.sum())
        rows.append(
            {
                "bin": b,
                "label": name,
                "n": nb,
                "hits": hits,
                "rate": hits / nb if nb else float("nan"),
                "s_lo": float(s[mask].min()) if nb else float("nan"),
                "s_hi": float(s[mask].max()) if nb else float("nan"),
            }
        )
    q1 = rows[0]
    if q1["n"] != info["m"] or q1["hits"] != info["tp_lost"]:
        raise SystemExit("Q1 does not match the locked bottom-20% drop set")
    return rows


def load_metrics() -> dict:
    payload = json.loads(METRICS_JSON.read_text())
    by = {}
    for row in payload["rows"]:
        key = (row["test"], row["dataset"], row["stratum"], row["method"])
        by[key] = row
    return by


def fnum(row, key) -> float:
    value = row[key]
    if value == "NA" or value is None:
        return float("nan")
    return float(value)


def assert_close(got, expected, label: str) -> None:
    if not np.isfinite(got) or abs(got - expected) > 1e-9:
        raise SystemExit(f"{label} mismatch: computed {got} vs locked {expected}")


def load_frames(metrics: dict):
    base = pd.read_csv(CLAUDE_CSV)
    summary = pd.read_csv(SUMMARY_CSV)
    summary = summary.loc[summary["target"].astype(str).eq("IL-7Ra")].copy()
    if len(base) != 90 or len(summary) != 90:
        raise SystemExit(f"expected 90 IL-7Ra rows, got {len(base)} and {len(summary)}")
    keep = ["full_name", *IPSAE10]
    base_clean = base.drop(columns=[c for c in IPSAE10 if c in base.columns])
    merged = base_clean.merge(summary[keep], on="full_name", how="inner", validate="one_to_one")
    if len(merged) != 90 or merged[IPSAE10].isna().any().any():
        raise SystemExit("Claude ipSAE merge is incomplete")
    merged = merged.sort_values("full_name").reset_index(drop=True)
    tri = merged[TRI].to_numpy(dtype=float)
    merged["mean3"] = tri.mean(axis=1)
    merged["min3"] = tri.min(axis=1)
    merged["mean10"] = merged[IPSAE10].mean(axis=1)
    merged["min10"] = merged[IPSAE10].min(axis=1)
    if np.any(merged["min3"] > merged["mean3"] + 1e-12):
        raise SystemExit("worst-model ipSAE exceeds the three-model mean")
    if np.any(merged["min10"] > merged["mean10"] + 1e-12):
        raise SystemExit("min10 exceeds mean10")

    vendor = merged["vendor_agreement"].astype(str)
    adaptyv = merged["adaptyv_binding"].astype(str)
    merged["consensus_pos"] = vendor.eq("both_bind")
    merged["consensus_neg"] = vendor.eq("neither_bind") & adaptyv.ne("not_expressed")
    merged["consensus"] = merged["consensus_pos"] | merged["consensus_neg"]
    merged["y_cons"] = merged["consensus_pos"].astype(int)
    if int(merged["consensus_pos"].sum()) != 35 or int(merged["consensus_neg"].sum()) != 39:
        raise SystemExit("consensus counts are not 35 binders and 39 non-binders")

    y_full = merged["binder_final"].astype(bool).astype(int).to_numpy()
    id_full = np.arange(len(merged))
    full = drop20(y_full, merged["mean10"].to_numpy(dtype=float), id_full)
    locked_full = metrics[("A", "claude90", "all", "mean10")]
    assert_close(full["auc"], fnum(locked_full, "roc_auc"), "full mean10 AUROC")
    assert_close(full["tp_retained_frac"], fnum(locked_full, "drop20_tp_retained_frac"), "full TP retained")
    assert_close(full["fp_cleared_frac"], fnum(locked_full, "drop20_fp_cleared_frac"), "full FP cleared")

    cons = merged.loc[merged["consensus"]].reset_index(drop=True)
    y_cons = cons["y_cons"].to_numpy(dtype=int)
    id_cons = np.arange(len(cons))
    cons_drop = drop20(y_cons, cons["mean10"].to_numpy(dtype=float), id_cons)
    locked_cons = metrics[("A", "claude90_vendor_consensus", "all", "mean10")]
    assert_close(cons_drop["auc"], fnum(locked_cons, "roc_auc"), "consensus mean10 AUROC")
    assert_close(
        cons_drop["tp_retained_frac"],
        fnum(locked_cons, "drop20_tp_retained_frac"),
        "consensus TP retained",
    )
    assert_close(
        cons_drop["fp_cleared_frac"],
        fnum(locked_cons, "drop20_fp_cleared_frac"),
        "consensus FP cleared",
    )

    for stratum, key in (("PXDesign", "px"), ("BoltzGen", "bz")):
        sub = merged.loc[merged["generator"].astype(str).eq(stratum)]
        y = sub["binder_final"].astype(bool).astype(int).to_numpy()
        got = roc_auc(y, sub["mean10"].to_numpy(dtype=float))
        locked = metrics[("B", "claude90", stratum, "mean10")]
        assert_close(got, fnum(locked, "roc_auc"), f"{stratum} mean10 AUROC")

    manifest = pd.read_csv(MANIFEST, sep="\t")
    proj = pd.read_csv(PROJ_TSV, sep="\t")
    if len(manifest) != 51 or len(proj) != 51:
        raise SystemExit("portfolio tables are not 51 rows")
    ours = proj.merge(
        manifest[
            [
                "design_id",
                "cluster_id",
                "v4_esm_min",
                "v4_ptx_min",
                "v4_btz_min",
                "v4_min3_ipsae",
            ]
        ],
        on=["design_id", "cluster_id"],
        how="inner",
        validate="one_to_one",
    )
    if len(ours) != 51:
        raise SystemExit("portfolio projection did not match the manifest")
    tri_o = ours[["v4_esm_min", "v4_ptx_min", "v4_btz_min"]].to_numpy(dtype=float)
    ours["mean3"] = tri_o.mean(axis=1)
    ours["min3"] = tri_o.min(axis=1)
    if not np.allclose(ours["min3"], ours["v4_min3_ipsae"].to_numpy(dtype=float)):
        raise SystemExit("portfolio min3 does not equal v4_min3_ipsae")
    return merged, ours, full, cons_drop


def silverman_h(n: int) -> float:
    # Isotropic rule on already-standardized coordinates. d = 2.
    return float((4.0 / (2.0 + 2.0)) ** (1.0 / 6.0) * n ** (-1.0 / 6.0))


def nw_predict(train_xy, train_y, query_xy, h: float) -> np.ndarray:
    d2 = ((query_xy[:, None, :] - train_xy[None, :, :]) ** 2).sum(axis=2)
    w = np.exp(-0.5 * d2 / (h * h))
    sw = w.sum(axis=1)
    pred = np.full(len(query_xy), np.nan)
    ok = sw > 1e-8
    pred[ok] = (w[ok] * train_y[None, :]).sum(axis=1) / sw[ok]
    return pred


def loo_mse(xy, y, h: float) -> float:
    d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d2, np.inf)
    w = np.exp(-0.5 * d2 / (h * h))
    sw = w.sum(axis=1)
    pred = (w * y[None, :]).sum(axis=1) / sw
    return float(np.mean((pred - y) ** 2))


def choose_bandwidth(xy_std, y) -> tuple[float, list[tuple[float, float, float]]]:
    """Leave-one-out MSE on the Silverman scale. Ties break toward Silverman (x1)."""
    h0 = silverman_h(len(y))
    grid = (0.55, 0.70, 0.85, 1.00, 1.20, 1.45, 1.75, 2.10)
    rows = []
    for mult in grid:
        h = h0 * mult
        mse = loo_mse(xy_std, y, h)
        pred = nw_predict(xy_std, y, xy_std, h)
        span = float(np.nanpercentile(pred, 95) - np.nanpercentile(pred, 5))
        rows.append((mult, mse, span))
    chosen = min(rows, key=lambda r: (round(r[1], 4), abs(r[0] - 1.0)))
    return h0 * chosen[0], rows


def mean10_threshold(scores, id_codes) -> dict:
    """Vertical cut used by the lowest-20% screen. Same order as drop20."""
    info = drop20(np.zeros(len(scores), dtype=int), np.asarray(scores, dtype=float), id_codes)
    order = info["order_asc"]
    m = int(info["m"])
    s = np.asarray(scores, dtype=float)
    lo = float(s[order[m - 1]])
    hi = float(s[order[m]])
    if not hi > lo:
        raise SystemExit("mean10 has no gap at the lowest-20% boundary")
    return {
        "cliff": 0.5 * (lo + hi),
        "dropped_max": lo,
        "retained_min": hi,
        "order": order,
        "m": m,
    }


def wilson_ci(hits: int, n: int) -> tuple[float, float]:
    ci = binomtest(int(hits), int(n)).proportion_ci(confidence_level=0.95, method="wilson")
    return float(ci.low), float(ci.high)


def build_surface(cons: pd.DataFrame) -> dict:
    xy = cons[["mean10", "min10"]].to_numpy(dtype=float)
    y = cons["y_cons"].to_numpy(dtype=float)
    mu = xy.mean(axis=0)
    sig = xy.std(axis=0, ddof=1)
    std = (xy - mu) / sig
    h, loo_rows = choose_bandwidth(std, y)

    pad = 0.035
    xmin, ymin = xy.min(axis=0) - pad
    xmax = float(xy[:, 0].max() + pad)
    ymax = float(max(xy[:, 1].max() + pad, xmax - 0.015))
    xs = np.linspace(xmin, xmax, 240)
    ys = np.linspace(ymin, ymax, 240)
    gx, gy = np.meshgrid(xs, ys)
    query = np.column_stack([gx.ravel(), gy.ravel()])
    query_std = (query - mu) / sig
    z = nw_predict(std, y, query_std, h).reshape(gx.shape)
    d2 = ((query_std[:, None, :] - std[None, :, :]) ** 2).sum(axis=2)
    d2_train = ((std[:, None, :] - std[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d2_train, np.inf)
    # Shade only the locally dense core. The regression bandwidth is wider
    # than this support radius, so sparse arms stay white.
    # Sixth-nearest neighbor, then keep only the largest connected patch
    # so stray islands in the sparse arm stay white.
    support_cut = 0.40
    kth_grid = np.sort(np.sqrt(d2), axis=1)[:, 5].reshape(gx.shape)
    infeasible = gy > gx + 1e-9
    support = (kth_grid <= support_cut) & ~infeasible & np.isfinite(z)
    support = binary_opening(support, iterations=1)
    labeled, ncomp = cc_label(support)
    if ncomp:
        counts = np.bincount(labeled.ravel())
        counts[0] = 0
        support = labeled == int(np.argmax(counts))
    return {
        "xs": xs,
        "ys": ys,
        "gx": gx,
        "gy": gy,
        "z": np.where(support, z, np.nan),
        "support": support,
        "h": h,
        "support_cut": support_cut,
        "h0": silverman_h(len(y)),
        "loo": loo_rows,
        "xmin": float(xmin),
        "xmax": xmax,
        "ymin": float(ymin),
        "ymax": ymax,
    }


def single_hue():
    return LinearSegmentedColormap.from_list(
        "binder_probability",
        ["#F4F9FD", "#CCE3F6", "#7BB6DD", "#2B73B4", "#0E4680"],
        N=256,
    )


def _load_crop_rgb(path: Path, pad: int = 6) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)
    if "thumbs" in str(path) and arr.shape[0] > 32 and arr.shape[1] > 32:
        arr = arr[14:-14, 14:-14]
    mask = np.any(arr < 248, axis=2)
    if not mask.any():
        return arr
    ys, xs = np.where(mask)
    y0, y1 = max(0, int(ys.min()) - pad), min(arr.shape[0], int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(arr.shape[1], int(xs.max()) + pad + 1)
    return arr[y0:y1, x0:x1]


def _embed_3d_card(
    ax,
    img_path: Path,
    box_ax: tuple[float, float, float, float],
    label: str,
    edge_col: str,
    txt_col: str,
    target_data: tuple[float, float] | None = None,
    rad: float = 0.14,
) -> None:
    """Unframed Nature-style 3D protein vignette directly on pure white background."""
    if not img_path.exists():
        return
    x0, y0, w, h = box_ax
    ins = ax.inset_axes([x0, y0 + 0.065, w, h - 0.065], zorder=9)
    ins.patch.set_alpha(0.0)
    ins.imshow(_load_crop_rgb(img_path, pad=4), interpolation="lanczos")
    ins.axis("off")
    lbl_art = ax.text(
        x0 + 0.5 * w, y0 + 0.008, label,
        transform=ax.transAxes, fontsize=8.3, fontweight="bold",
        color=txt_col, ha="center", va="bottom", zorder=10, clip_on=False,
    )
    lbl_art.set_path_effects([pe.withStroke(linewidth=2.8, foreground="white")])
    if target_data is not None:
        inv = ax.transData.inverted()
        cx_ax = x0 + 0.5 * w
        cy_ax = y0 + 0.52 * h
        tx_ax, ty_ax = ax.transAxes.inverted().transform(ax.transData.transform(target_data))
        dx_a, dy_a = tx_ax - cx_ax, ty_ax - cy_ax
        if abs(dx_a) > abs(dy_a):
            sx_ax = (x0 + w + 0.004) if dx_a > 0 else (x0 - 0.004)
            sy_ax = cy_ax
        else:
            sx_ax = cx_ax
            sy_ax = (y0 + h + 0.004) if dy_a > 0 else (y0 - 0.004)
        start_d = inv.transform(ax.transAxes.transform((sx_ax, sy_ax)))
        arr = FancyArrowPatch(
            (float(start_d[0]), float(start_d[1])),
            target_data,
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=0.26,head_width=0.15",
            mutation_scale=9.0,
            linewidth=1.10,
            color=edge_col,
            alpha=0.88,
            shrinkA=1.0,
            shrinkB=4.5,
            zorder=7,
        )
        ax.add_patch(arr)


def style_axes(ax, grid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(F4P["ink"])
    ax.spines["bottom"].set_color(F4P["ink"])
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)
    ax.tick_params(length=3.6, width=1.05, pad=2.8, colors=F4P["ink"], labelsize=9.6)
    if grid:
        ax.grid(True, color="#E2E8F0", alpha=0.60, linewidth=0.65, zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def _panel_hdr(ax, letter: str, title: str, x_let: float = -0.135, x_tit: float = 0.0, y: float = 1.055) -> None:
    ax.text(
        x_let, y, letter,
        transform=ax.transAxes, fontsize=16.5, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False, zorder=11,
    )
    ax.text(
        x_tit, y, title,
        transform=ax.transAxes, fontsize=12.4, fontweight="bold",
        color=F4P["ink"], ha="left", va="baseline", clip_on=False, zorder=11,
    )


def cohort_rows(metrics: dict) -> list[dict]:
    spec = [
        ("All tested", "ensemble ipSAE", ("A", "claude90", "all", "mean10")),
        ("Concordant", "ensemble ipSAE", ("A", "claude90_vendor_consensus", "all", "mean10")),
        ("PXDesign", "ensemble ipSAE", ("B", "claude90", "PXDesign", "mean10")),
        ("BoltzGen", "ensemble ipSAE", ("B", "claude90", "BoltzGen", "mean10")),
        ("Holdout set", "4-model floor", ("A", "blind42_strong_vs_none", "all", "min4")),
    ]
    rows = []
    for name, definition, key in spec:
        locked = metrics[key]
        auc = fnum(locked, "roc_auc")
        lo = fnum(locked, "auc_ci95_lo")
        hi = fnum(locked, "auc_ci95_hi")
        n = int(fnum(locked, "n"))
        if not (lo <= auc <= hi):
            raise SystemExit(f"AUROC interval does not contain the estimate for {name}")
        rows.append(
            {
                "name": name,
                "definition": definition,
                "n": n,
                "auc": auc,
                "lo": lo,
                "hi": hi,
                "key": key,
            }
        )
    return rows


def draw(
    cons: pd.DataFrame,
    merged: pd.DataFrame,
    ours: pd.DataFrame,
    selected_ids: set[str],
    metrics: dict,
    surface: dict,
    threshold: dict,
):
    f4p_style.apply_f4p_style("compact")
    y = cons["y_cons"].to_numpy(dtype=int)
    mean10 = cons["mean10"].to_numpy(dtype=float)
    cliff = float(threshold["cliff"])
    if np.any((y == 1) & (mean10 <= cliff)):
        raise SystemExit("a consensus binder is on the dropped side of the mean10 line")
    left = np.flatnonzero(mean10 < cliff)
    if not np.array_equal(np.sort(left), np.sort(threshold["order"][: threshold["m"]])):
        raise SystemExit("the vertical line does not match the lowest quintile")
    if int(y[left].sum()) != 0:
        raise SystemExit("lowest 20% is not 0 binders")

    qrows = quintile_table(y, mean10, np.arange(len(cons)))
    counts = [f"{row['hits']}/{row['n']}" for row in qrows]
    if counts != ["0/15", "8/15", "8/15", "9/15", "10/14"]:
        raise SystemExit(f"quintile counts changed: {counts}")
    for row in qrows:
        lo, hi = wilson_ci(row["hits"], row["n"])
        row["wilson_lo"] = lo
        row["wilson_hi"] = hi
    if qrows[0]["wilson_lo"] != 0.0 or qrows[0]["wilson_hi"] < 0.15:
        raise SystemExit("Q1 Wilson interval does not show an upper whisker")

    z = surface["z"]
    finite = z[np.isfinite(z)]
    if finite.size < 20:
        raise SystemExit("probability surface has too little supported area")
    vmin = float(max(0.0, np.nanpercentile(finite, 5) - 0.04))
    vmax = float(min(1.0, np.nanpercentile(finite, 98) + 0.04))
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = single_hue()

    fig = plt.figure(figsize=(16.5, 9.8), facecolor="white")
    grid = fig.add_gridspec(
        2, 3,
        width_ratios=[1.06, 0.96, 1.08],
        height_ratios=[1.04, 1.00],
        left=0.052,
        right=0.980,
        top=0.916,
        bottom=0.070,
        wspace=0.34,
        hspace=0.35,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[0, 2])
    ax_lit = fig.add_subplot(grid[1, 0])
    gs_e = grid[1, 1].subgridspec(1, 2, width_ratios=[1.0, 0.045], wspace=0.06)
    ax_af2 = fig.add_subplot(gs_e[0, 0])
    cax_af2 = fig.add_subplot(gs_e[0, 1])
    ax_d = fig.add_subplot(grid[1, 2])

    # ------------------------------------------------------------------
    # Panel A: Empirical 10-predictor consensus surface + 3D poses
    # ------------------------------------------------------------------
    ax_a.axvspan(surface["xmin"], cliff, color="#FFF1F2", alpha=0.52, zorder=0)
    present = [level for level in CONTOUR_LEVELS if finite.min() < level < finite.max()]
    ax_a.contourf(
        surface["gx"], surface["gy"], z,
        levels=np.linspace(vmin, vmax, 13),
        cmap=cmap, norm=norm, alpha=0.94, zorder=1, antialiased=True,
    )
    if present:
        ax_a.contour(
            surface["gx"], surface["gy"], z,
            levels=present, colors="#5B84A8", linewidths=0.65, zorder=2,
        )

    diag_hi = min(surface["xmax"], surface["ymax"])
    diag_lo = max(surface["xmin"], surface["ymin"])
    ax_a.plot([diag_lo, diag_hi], [diag_lo, diag_hi], color="#94A3B8", lw=1.0, ls=(0, (2.6, 1.8)), zorder=2)
    ax_a.text(0.555, 0.515, "min = mean", color="#475569", fontsize=8.8, fontweight="bold", ha="left", va="top", zorder=3)
    ax_a.axvline(cliff, color="#BE123C", lw=1.25, ls=(0, (3.2, 1.8)), zorder=3)
    q1_lbl = ax_a.text(
        cliff - 0.010, surface["ymin"] + 0.022,
        "Q1 valley (0/15)",
        color="#9F1239", fontsize=9.2, fontweight="bold", ha="right", va="bottom", zorder=6,
    )
    q1_lbl.set_path_effects([pe.withStroke(linewidth=2.8, foreground="white")])

    pos = cons.loc[cons["consensus_pos"]]
    neg = cons.loc[cons["consensus_neg"]]
    ax_a.scatter(
        neg["mean10"], neg["min10"],
        marker="x", s=38, c="#334155", linewidths=1.30, zorder=5,
        label="Non-binder (n = 39)",
    )
    ax_a.scatter(
        pos["mean10"], pos["min10"],
        s=42, c="#059669", edgecolors="white", linewidths=0.75, zorder=6,
        label="Binder (n = 35)",
    )
    ax_a.scatter(
        pos["mean10"], pos["min10"],
        s=42, facecolors="none", edgecolors="#064E3B", linewidths=0.55, zorder=6,
    )

    ax_a.set_xlim(surface["xmin"], surface["xmax"])
    ax_a.set_ylim(surface["ymin"], surface["ymax"])
    ax_a.set_xlabel("10-predictor mean interface score (ipSAE)", fontsize=10.8)
    ax_a.set_ylabel("Worst-predictor score (min ipSAE)", fontsize=10.8)
    style_axes(ax_a, grid=False)
    _panel_hdr(ax_a, "A", "Consensus surface", x_let=-0.125, x_tit=0.0, y=1.060)

    ax_a.legend(
        loc="upper left",
        bbox_to_anchor=(0.015, 0.992),
        frameon=True,
        facecolor=(1.0, 1.0, 1.0, 0.90),
        edgecolor="#E2E8F0",
        borderpad=0.32,
        handlelength=1.1,
        labelspacing=0.25,
        fontsize=8.9,
    ).set_zorder(10)

    # Pick representative Q1 valley non-binder & Q5 peak binder for 3D callouts
    q1_sub = neg.loc[neg["mean10"] < cliff].sort_values("mean10")
    val_row = q1_sub.iloc[min(3, len(q1_sub) - 1)]
    pk_row = pos.sort_values("mean10", ascending=False).iloc[1]
    _embed_3d_card(
        ax_a, V2_ASSETS / "cpx_valley.png",
        (0.022, 0.435, 0.245, 0.345),
        "Valley pose (Q1)", "#E11D48", "#9F1239",
        target_data=(float(val_row["mean10"]), float(val_row["min10"])),
        rad=0.14,
    )
    _embed_3d_card(
        ax_a, V2_ASSETS / "cpx_peak.png",
        (0.295, 0.635, 0.245, 0.345),
        "Peak pose (Q5)", "#059669", "#065F46",
        target_data=(float(pk_row["mean10"]), float(pk_row["min10"])),
        rad=-0.16,
    )

    fig.canvas.draw()
    pos_a = ax_a.get_position()
    cax = fig.add_axes([pos_a.x0 + pos_a.width * 0.62, pos_a.y1 + 0.018, pos_a.width * 0.36, 0.014])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.outline.set_linewidth(0.75)
    cbar.outline.set_edgecolor("#64748B")
    cbar.ax.tick_params(labelsize=8.5, length=2.2, width=0.75, pad=1.8, colors=F4P["ink"])
    tick_candidates = [round(vmin, 2), round(0.5 * (vmin + vmax), 2), round(vmax, 2)]
    cbar.set_ticks(sorted(set(tick_candidates)))
    cax.text(-0.06, 0.5, "P(binder)", transform=cax.transAxes, fontsize=9.0, fontweight="bold", color=F4P["ink"], ha="right", va="center")
    cax.grid(False)

    # ------------------------------------------------------------------
    # Panel B: Experimental binding rate by ipSAE quintile
    # ------------------------------------------------------------------
    xq = np.arange(len(qrows), dtype=float)
    rates = np.array([row["rate"] for row in qrows], dtype=float)
    lo = np.array([row["wilson_lo"] for row in qrows], dtype=float)
    hi = np.array([row["wilson_hi"] for row in qrows], dtype=float)
    bar_cols = ["#FECDD3", "#BAE6FD", "#60A5FA", "#2563EB", "#0F4D92"]
    bar_edges = ["#E11D48", "#0284C7", "#1D4ED8", "#1E40AF", "#0B2545"]
    bar_heights = np.maximum(rates, 0.018)
    for i in range(len(qrows)):
        ax_b.bar(
            xq[i], bar_heights[i], width=0.52,
            color=bar_cols[i], edgecolor=bar_edges[i], linewidth=1.0, alpha=0.88, zorder=2,
        )
    ax_b.errorbar(
        xq, rates,
        yerr=np.vstack([rates - lo, hi - rates]),
        fmt="o", ms=6.8, color=F4P["ink"], ecolor=F4P["ink"],
        elinewidth=1.25, capsize=3.8, capthick=1.15, zorder=4,
    )
    base = 35.0 / 74.0
    ax_b.axhline(base, color="#64748B", lw=1.05, ls=(0, (3.2, 1.8)), zorder=3)
    for i, row in enumerate(qrows):
        ax_b.text(
            i, hi[i] + 0.036,
            f"{row['hits']}/{row['n']}",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold",
            color="#9F1239" if i == 0 else F4P["ink"], zorder=5,
        )
    base_label = ax_b.text(
        -0.50, base + 0.024, "Mean: 47%",
        ha="left", va="bottom", fontsize=8.8, fontweight="bold", color="#334155", zorder=6,
    )
    base_label.set_path_effects([pe.withStroke(linewidth=2.8, foreground="white")])

    # Miniature 3D scaffold highlight in open upper-left space above Q1
    _embed_3d_card(
        ax_b, THUMBS_DIR / "C42.png",
        (0.025, 0.56, 0.23, 0.39),
        "Q5 3-helix fold", "#0F4D92", "#0F4D92",
        target_data=None,
    )

    ax_b.set_xticks(xq)
    ax_b.set_xticklabels(["Q1\n(lowest)", "Q2", "Q3", "Q4", "Q5\n(highest)"])
    ax_b.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_b.set_xlim(-0.58, 4.62)
    ax_b.set_ylim(-0.04, 1.14)
    ax_b.set_xlabel("10-predictor ensemble ipSAE quintile", fontsize=10.8)
    ax_b.set_ylabel("Experimental binding rate", fontsize=10.8)
    style_axes(ax_b, grid=True)
    ax_b.xaxis.grid(False)
    _panel_hdr(ax_b, "B", "Binding rate across score quintiles", x_let=-0.135, x_tit=0.0, y=1.060)

    # ------------------------------------------------------------------
    # Panel C: Multi-cohort discrimination forest plot
    # ------------------------------------------------------------------
    rows = cohort_rows(metrics)
    ys = np.array([4.15, 3.15, 2.15, 1.15, -0.05])
    ax_c.axvline(0.50, color="#94A3B8", lw=1.05, ls=(0, (2.8, 1.8)), zorder=1)
    ax_c.axhline(0.55, color="#E2E8F0", lw=0.9, ls="-", zorder=1)

    for idx_r, (y_pos, row) in enumerate(zip(ys, rows)):
        is_ext = (idx_r == len(rows) - 1)
        pill_col = "#FEF3C7" if is_ext else "#DBEAFE"
        pt_col = "#D97706" if is_ext else "#0F4D92"
        ax_c.add_patch(
            Rectangle(
                (row["lo"], y_pos - 0.19),
                row["hi"] - row["lo"], 0.38,
                facecolor=pill_col, edgecolor="none", alpha=0.82, zorder=2,
            )
        )
        ax_c.errorbar(
            [row["auc"]], [y_pos],
            xerr=[[row["auc"] - row["lo"]], [row["hi"] - row["auc"]]],
            fmt="D" if is_ext else "o",
            ms=7.0, color=pt_col, ecolor=F4P["ink"],
            elinewidth=1.3, capsize=3.5, capthick=1.1, zorder=4,
        )
        ax_c.text(
            1.025, y_pos, f"{row['auc']:.2f}",
            ha="left", va="center", fontsize=9.4, fontweight="bold",
            color=pt_col, zorder=5, clip_on=False,
        )

    # Embed 3D benchmark binder icon in the empty upper-left-of-chance zone (0.20..0.44, rows 0..2)
    _embed_3d_card(
        ax_c, V2_ASSETS / "lit_alphaproteo.png",
        (0.022, 0.505, 0.215, 0.445),
        "Benchmark fold", "#64748B", "#475569",
        target_data=None,
    )

    ax_c.set_xlim(0.20, 1.11)
    ax_c.set_ylim(-0.68, 4.75)
    ax_c.set_xticks([0.25, 0.50, 0.75, 1.00])
    ax_c.set_yticks(ys)
    ax_c.set_yticklabels([f"{r['name']} (n = {r['n']})" for r in rows], fontsize=9.3, fontweight="bold")
    ax_c.set_xlabel("Area under ROC curve (AUROC)", fontsize=10.8)
    ax_c.text(1.025, 4.65, "AUROC", fontsize=8.8, fontweight="bold", color="#475569", ha="left", va="bottom")
    ax_c.text(0.50, 4.65, "Chance", fontsize=8.6, fontweight="bold", color="#64748B", ha="center", va="bottom")
    style_axes(ax_c, grid=True)
    ax_c.yaxis.grid(False)
    _panel_hdr(ax_c, "C", "Cohort discrimination (AUROC)", x_let=-0.34, x_tit=0.0, y=1.060)

    # ------------------------------------------------------------------
    # Panel D: Unified benchmark vs. 38 published experimental binders
    # ------------------------------------------------------------------
    lit_csv = ROOT / "runs/literature_ipsae_repro/esmfold2_summary.csv"
    lit_df = pd.read_csv(lit_csv, usecols=["design_id", "esmfold2_ipsae_max"])
    def _lit_src(did: str) -> str:
        if did.startswith("AlphaProteo"):
            return "AlphaProteo"
        if did.startswith("PXDesign"):
            return "PXDesign"
        if did.startswith("Cao2022"):
            return "Cao 2022"
        return "RFdiffusion"
    lit_df["src"] = lit_df["design_id"].astype(str).map(_lit_src)
    funnel_df = pd.read_csv(FUNNEL_TSV, sep="\t")
    funnel_sel = funnel_df.loc[funnel_df["decision"].astype(str).str.startswith("selected")]
    lit_order = ["AlphaProteo", "PXDesign", "Cao 2022", "RFdiffusion", "Selected 20"]
    lit_groups = {
        k: lit_df.loc[lit_df["src"] == k, "esmfold2_ipsae_max"].to_numpy(dtype=float)
        for k in lit_order[:-1]
    }
    lit_groups["Selected 20"] = funnel_sel["esm_mean"].to_numpy(dtype=float)

    style_axes(ax_lit, grid=True)
    ax_lit.xaxis.grid(False)
    pos_lit = np.arange(len(lit_order))
    ax_lit.axvspan(pos_lit[-1] - 0.44, pos_lit[-1] + 0.44, color="#EFF6FF", zorder=0)
    rng_l = np.random.default_rng(27)
    for idx_l, nm_l in enumerate(lit_order):
        vals_l = lit_groups[nm_l]
        is_sel = (nm_l == "Selected 20")
        v_col = "#3775BA" if is_sel else "#CBD5E1"
        e_col = "#0F4D92" if is_sel else "#64748B"
        if len(vals_l) >= 8:
            vp = ax_lit.violinplot([vals_l], positions=[idx_l], widths=0.64, showextrema=False, bw_method=0.35)
            for bpart in vp["bodies"]:
                bpart.set_facecolor(v_col)
                bpart.set_edgecolor(e_col)
                bpart.set_alpha(0.38 if is_sel else 0.45)
            ax_lit.boxplot(
                [vals_l], positions=[idx_l], widths=0.18, showfliers=False,
                medianprops={"color": "#0F4D92" if is_sel else F4P["ink"], "lw": 1.5},
                boxprops={"color": e_col, "lw": 1.0},
                whiskerprops={"color": e_col, "lw": 0.9},
                capprops={"color": e_col, "lw": 0.9},
                zorder=3,
            )
        else:
            med_l = float(np.median(vals_l))
            ax_lit.plot([idx_l - 0.18, idx_l + 0.18], [med_l, med_l], color=F4P["ink"], lw=1.6, zorder=4)
        jit_l = rng_l.uniform(-0.07, 0.07, size=len(vals_l)) if len(vals_l) > 1 else np.zeros(1)
        ax_lit.scatter(np.full(len(vals_l), idx_l) + jit_l, vals_l, s=28, c="#0F4D92" if is_sel else "#475569", edgecolors="white", linewidths=0.4, zorder=4)

    c1_esm_v = float(funnel_sel.loc[funnel_sel["cluster_raw"].astype(int).eq(1), "esm_mean"].iloc[0])
    ax_lit.scatter([pos_lit[-1]], [c1_esm_v], s=175, marker="*", facecolors="#0F4D92", edgecolors="#E69F00", linewidths=1.4, zorder=6)
    ax_lit.axhline(0.8884, color="#94A3B8", lw=0.85, ls=(0, (3.0, 1.6)), zorder=1)
    ax_lit.text(1.65, 0.892, "Published max 0.888", fontsize=8.0, fontweight="bold", color="#64748B", ha="center", va="bottom")

    _embed_3d_card(ax_lit, V2_ASSETS / "lit_alphaproteo.png", (0.01, 0.74, 0.19, 0.25), "AlphaProteo", "#475569", "#475569")
    _embed_3d_card(ax_lit, V2_ASSETS / "lit_cao2022.png",     (0.41, 0.74, 0.19, 0.25), "Cao 2022",    "#475569", "#475569")
    _embed_3d_card(ax_lit, V2_ASSETS / "lit_rfd.png",         (0.61, 0.74, 0.19, 0.25), "RFdiffusion", "#475569", "#475569")
    _embed_3d_card(ax_lit, THUMBS_DIR / "C1.png",             (0.80, 0.74, 0.19, 0.25), "Lead C1",     "#0F4D92", "#0F4D92")

    ax_lit.set_xticks(pos_lit)
    ax_lit.set_xticklabels(["Alpha-\nProteo", "PX-\nDesign", "Cao\n2022", "RF-\ndiffusion", "Selected\n20"], fontsize=8.5, fontweight="bold")
    ax_lit.get_xticklabels()[-1].set_color("#0F4D92")
    ax_lit.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax_lit.set_ylim(0.465, 1.12)
    ax_lit.set_xlim(-0.55, len(lit_order) - 0.42)
    ax_lit.set_ylabel("ESMFold2 interface score (ipSAE)", fontsize=10.6)
    _panel_hdr(ax_lit, "D", "Benchmark vs. published binders", x_let=-0.14, x_tit=0.0, y=1.060)

    # ------------------------------------------------------------------
    # Panel E: Target-templated AF2-initial-guess self-consistency (50/53)
    # ------------------------------------------------------------------
    af2_df = pd.read_csv(ROOT / "runs/portfolio_nov30/p1_af2ig_true_ig/af2ig_true_summary.csv")
    af2_df = af2_df.merge(funnel_df[["design_id", "cluster_raw"]], on="design_id", how="left")
    pass5 = af2_df["pass_pxd_af2ig_5gates"].astype(str).str.lower().isin(["true", "1"]).to_numpy()

    style_axes(ax_af2, grid=True)
    ax_af2.add_patch(Rectangle((4.40, 0.90), 2.60, 0.068, facecolor="#F0FDF4", edgecolor="none", zorder=0))
    ax_af2.axhline(0.90, color="#009E73", lw=1.05, ls=(0, (3.2, 1.6)), zorder=1)
    ax_af2.axvline(7.00, color="#009E73", lw=1.05, ls=(0, (3.2, 1.6)), zorder=1)

    cmap_af2 = LinearSegmentedColormap.from_list("af2_rmsd", ["#0F4D92", "#009E73", "#E69F00", "#B64342"])
    norm_af2 = Normalize(vmin=float(af2_df["true_ig_binder_rmsd_A"].min()), vmax=float(af2_df["true_ig_binder_rmsd_A"].max()))
    sc_af2 = ax_af2.scatter(
        af2_df.loc[pass5, "true_ig_ipae_A_mean"], af2_df.loc[pass5, "true_ig_binder_plddt_mean"],
        c=af2_df.loc[pass5, "true_ig_binder_rmsd_A"], cmap=cmap_af2, norm=norm_af2,
        s=44, edgecolors=F4P["ink"], linewidths=0.45, zorder=3, label="Pass 5 gates (50/53)",
    )
    ax_af2.scatter(
        af2_df.loc[~pass5, "true_ig_ipae_A_mean"], af2_df.loc[~pass5, "true_ig_binder_plddt_mean"],
        c=af2_df.loc[~pass5, "true_ig_binder_rmsd_A"], cmap=cmap_af2, norm=norm_af2,
        s=58, marker="X", edgecolors=F4P["ink"], linewidths=0.7, zorder=4, label="Fail gate (3/53)",
    )
    c1_af = af2_df.loc[af2_df["cluster_raw"].astype(int).eq(1)].iloc[0]
    ax_af2.scatter([float(c1_af["true_ig_ipae_A_mean"])], [float(c1_af["true_ig_binder_plddt_mean"])], s=190, marker="*", facecolors="#0F4D92", edgecolors="#E69F00", linewidths=1.5, zorder=6)
    ax_af2.annotate(
        "Lead C1 (4.84 Å)", xy=(float(c1_af["true_ig_ipae_A_mean"]), float(c1_af["true_ig_binder_plddt_mean"])),
        xytext=(8, 4), textcoords="offset points", fontsize=8.6, fontweight="bold", color="#0F4D92",
    )
    ax_af2.text(6.92, 0.957, "50 / 53 (94.3%) pass", fontsize=8.8, fontweight="bold", color="#065F46", ha="right", va="center")
    ax_af2.set_xlim(4.42, 7.25)
    ax_af2.set_ylim(0.860, 0.966)
    ax_af2.set_xlabel("Target-templated AF2 ipAE (Å)", fontsize=10.6)
    ax_af2.set_ylabel("Binder pLDDT", fontsize=10.6)
    ax_af2.legend(loc="lower left", frameon=False, fontsize=8.2, handletextpad=0.3)
    _panel_hdr(ax_af2, "E", "AF2-initial-guess self-consistency", x_let=-0.16, x_tit=0.0, y=1.060)

    cb_e = fig.colorbar(sc_af2, cax=cax_af2)
    cax_af2.grid(False)
    cb_e.outline.set_linewidth(0.75)
    cb_e.outline.set_edgecolor("#94A3B8")
    cb_e.ax.tick_params(labelsize=8.2, length=2.2, width=0.8)
    cb_e.set_label("Fold RMSD (Å)", fontsize=9.2)

    # ------------------------------------------------------------------
    # Panel F: De novo portfolio on 3-model consensus space + 4 3D complexes
    # ------------------------------------------------------------------
    ax_d.add_patch(Rectangle((0.75, 0.75), 0.19, 0.19, facecolor="#EFF6FF", edgecolor="none", zorder=0))
    ax_d.add_patch(Rectangle((0.80, 0.80), 0.14, 0.14, facecolor="#DBEAFE", edgecolor="none", zorder=0))
    ax_d.axvline(0.75, color="#64748B", lw=0.95, ls=(0, (3.0, 1.8)), zorder=1)
    ax_d.axhline(0.75, color="#64748B", lw=0.95, ls=(0, (3.0, 1.8)), zorder=1)
    ax_d.plot([0.30, 0.92], [0.30, 0.92], color="#CBD5E1", lw=0.95, ls=(0, (2.4, 1.8)), zorder=1)

    exp_pos = merged.loc[merged["binder_final"].astype(bool)]
    exp_neg = merged.loc[~merged["binder_final"].astype(bool)]
    ax_d.scatter(
        exp_neg["mean3"], exp_neg["min3"],
        marker="x", s=24, c="#94A3B8", alpha=0.55, linewidths=0.95, zorder=2,
        label="Tested non-binder",
    )
    ax_d.scatter(
        exp_pos["mean3"], exp_pos["min3"],
        s=24, c="#6EE7B7", edgecolors="#059669", alpha=0.55, linewidths=0.55, zorder=2,
        label="Tested binder",
    )

    ours_sel = ours["design_id"].isin(selected_ids)
    ax_d.scatter(
        ours.loc[~ours_sel, "mean3"], ours.loc[~ours_sel, "min3"],
        s=38, c="#60A5FA", edgecolors="white", linewidths=0.55, alpha=0.92, zorder=4,
        label="Clean clusters (51)",
    )
    ax_d.scatter(
        ours.loc[ours_sel, "mean3"], ours.loc[ours_sel, "min3"],
        s=52, c="#0F4D92", edgecolors="white", linewidths=0.75, zorder=5,
        label="Selected 20 panel",
    )
    c1_row = ours.loc[ours["cluster_id"].eq(1)].iloc[0]
    ax_d.scatter(
        [float(c1_row["mean3"])], [float(c1_row["min3"])],
        s=220, marker="*", facecolors="#0F4D92", edgecolors="#E69F00", linewidths=1.5, zorder=6,
    )

    ax_d.set_xlim(0.30, 0.925)
    ax_d.set_ylim(0.11, 0.925)
    ax_d.set_xlabel("3-predictor mean ipSAE (ESM / Protenix / Boltz-2)", fontsize=10.4)
    ax_d.set_ylabel("Worst-predictor score (min3 ipSAE)", fontsize=10.6)
    style_axes(ax_d, grid=False)
    _panel_hdr(ax_d, "F", "Portfolio peak & diverse 3D scaffolds", x_let=-0.145, x_tit=0.0, y=1.060)

    # 4 diverse 3D bound complexes placed in mathematically empty bays
    by_cid = {int(r["cluster_id"]): r for _, r in ours.iterrows()}
    card_specs = [
        (1,  "cpx_C1.png",  (0.020, 0.650, 0.225, 0.325), "Lead C1 (L96)", "#0F4D92", "#0F4D92", -0.14),
        (26, "cpx_C26.png", (0.265, 0.665, 0.225, 0.310), "C26 (L75)",     "#7E579A", "#6B21A8", -0.14),
        (42, "cpx_C42.png", (0.020, 0.295, 0.220, 0.320), "C42 (L92)",     "#009E73", "#065F46",  0.12),
        (2,  "cpx_C2.png",  (0.745, 0.035, 0.230, 0.320), "C2 (L80)",      "#D97706", "#92400E",  0.15),
    ]
    for cid, fname, box_ax, lbl, ecol, tcol, rad in card_specs:
        rw = by_cid[cid]
        _embed_3d_card(
            ax_d, V2_ASSETS / fname, box_ax, lbl, ecol, tcol,
            target_data=(float(rw["mean3"]), float(rw["min3"])),
            rad=rad,
        )

    ax_d.legend(
        loc="lower left",
        bbox_to_anchor=(0.255, 0.02),
        frameon=True,
        facecolor=(1.0, 1.0, 1.0, 0.90),
        edgecolor="#E2E8F0",
        borderpad=0.30,
        handlelength=1.0,
        labelspacing=0.22,
        fontsize=8.2,
    ).set_zorder(10)

    fig.canvas.draw()
    line_px = ax_a.transData.transform((cliff, float(pos["min10"].median())))[0]
    green_px = ax_a.transData.transform(np.column_stack([pos["mean10"], pos["min10"]]))[:, 0]
    gap_px = float(green_px.min() - line_px)
    if gap_px <= 2.0:
        raise SystemExit(f"a binder marker center is not clearly right of the threshold ({gap_px:.2f} px)")

    return fig, qrows, rows, gap_px, present, vmin, vmax

def _pdf_unescape(inner: bytes) -> bytes:
    out = bytearray()
    i = 0
    while i < len(inner):
        char = inner[i]
        if char == 0x5C and i + 1 < len(inner):
            nxt = inner[i + 1]
            mapping = {
                ord("n"): 10,
                ord("r"): 13,
                ord("t"): 9,
                ord("b"): 8,
                ord("f"): 12,
                ord("("): 40,
                ord(")"): 41,
                ord("\\"): 92,
            }
            if nxt in mapping:
                out.append(mapping[nxt])
                i += 2
                continue
            if 48 <= nxt <= 55:
                octal = bytearray()
                j = i + 1
                while j < len(inner) and j < i + 4 and 48 <= inner[j] <= 55:
                    octal.append(inner[j])
                    j += 1
                out.append(int(octal, 8) & 0xFF)
                i = j
                continue
            out.append(nxt)
            i += 2
            continue
        out.append(char)
        i += 1
    return bytes(out)


def _mostly_figure_text(text: str) -> bool:
    if not text.strip():
        return False
    good = 0
    for char in text:
        code = ord(char)
        if char in "\n\t\r" or 32 <= code < 127 or 0x3400 <= code <= 0x9FFF or char in "Å≤≥–—μ":
            good += 1
    return good / len(text) >= 0.9


def _decode_pdf_literal(inner: bytes) -> str | None:
    data = _pdf_unescape(inner)
    if not data:
        return None
    # Matplotlib embeds TrueType labels as UTF-16BE ASCII (NUL, char, ...).
    if len(data) % 2 == 0 and len(data) >= 2:
        even_zero = sum(1 for i in range(0, len(data), 2) if data[i] == 0)
        if even_zero / (len(data) // 2) > 0.6:
            try:
                text = data.decode("utf-16-be")
            except UnicodeDecodeError:
                text = ""
            if _mostly_figure_text(text):
                return text
    if b"\x00" not in data:
        text = data.decode("latin1")
        if _mostly_figure_text(text):
            return text
    return None


def _figure_copy(raw: bytes) -> str:
    blobs = [raw]
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        payload = match.group(1)
        try:
            blobs.append(zlib.decompress(payload))
        except zlib.error:
            blobs.append(payload)
    parts = []
    for blob in blobs:
        for match in re.finditer(rb"\((?:\\.|[^\\)])*\)", blob):
            text = _decode_pdf_literal(match.group()[1:-1])
            if text:
                parts.append(text)
    # Kerning splits a word across adjacent literals ("V" / "alley").
    return re.sub(r"(?<=\w)\n(?=\w)", "", "\n".join(parts))


def audit_outputs() -> None:
    text = _figure_copy(OUT_PDF.read_bytes())
    if CJK.search(text):
        raise SystemExit("PDF contains CJK characters")
    if AA_RUN.search(text):
        raise SystemExit("PDF contains a raw amino-acid run")
    low = text.lower()
    for token in FORBIDDEN:
        if token in low:
            raise SystemExit(f"PDF contains forbidden token: {token}")
    if "fig.text" in text:
        raise SystemExit("unexpected fig.text payload")



def main() -> None:
    metrics = load_metrics()
    merged, ours, _full_drop, _cons_drop = load_frames(metrics)
    funnel = pd.read_csv(FUNNEL_TSV, sep="\t")
    selected_ids = set(
        funnel.loc[funnel["decision"].astype(str).str.startswith("selected"), "design_id"].astype(str)
    )
    cons = merged.loc[merged["consensus"]].reset_index(drop=True)
    if int(cons["consensus_pos"].sum()) != 35 or int(cons["consensus_neg"].sum()) != 39:
        raise SystemExit("consensus cohort is not 35 binders and 39 non-binders")
    threshold = mean10_threshold(cons["mean10"].to_numpy(dtype=float), np.arange(len(cons)))
    surface = build_surface(cons)
    fig, qrows, rows, gap_px, present, vmin, vmax = draw(
        cons, merged, ours, selected_ids, metrics, surface, threshold
    )
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    audit_outputs()

    supported = surface["support"]
    z = surface["z"]
    print("AXIS  X=mean10  (mean of 10 direction-minimum ipSAE scores)")
    print("AXIS  Y=min10  (minimum of those same 10 scores)")
    print(f"CONSENSUS_N  {len(cons)}  binders 35  nonbinders 39")
    print(f"MEAN10  {cons['mean10'].min():.4f} {cons['mean10'].median():.4f} {cons['mean10'].max():.4f}")
    print(f"MIN10   {cons['min10'].min():.4f} {cons['min10'].median():.4f} {cons['min10'].max():.4f}")
    print(f"MIN10_LE_MEAN10  {bool(np.all(cons['min10'] <= cons['mean10'] + 1e-12))}")
    print(
        f"THRESHOLD  {threshold['cliff']:.6f}  "
        f"dropped_max {threshold['dropped_max']:.6f}  retained_min {threshold['retained_min']:.6f}"
    )
    binders = cons.loc[cons["consensus_pos"], "mean10"]
    print(f"GREEN_LEFT_OF_THRESHOLD  {int((binders <= threshold['cliff']).sum())}")
    print(f"GREEN_MIN_GAP  {float(binders.min() - threshold['cliff']):.6f}")
    print(f"GREEN_CENTER_GAP_PX  {gap_px:.2f}")
    print(f"Q1_IS_LEFT_OF_LINE  hits {qrows[0]['hits']}/{qrows[0]['n']}")
    print(
        f"SUPPORT_FRACTION  {float(supported.mean()):.3f}  "
        f"sixth-neighbor cut {surface['support_cut']:.3f}"
    )
    print(f"SILVERMAN_H0  {surface['h0']:.4f}  CHOSEN_H  {surface['h']:.4f}")
    print("LOO  mult  mse  span")
    for mult, mse, span in surface["loo"]:
        flag = " *" if abs(surface["h0"] * mult - surface["h"]) < 1e-9 else ""
        print(f"  {mult:.2f}  {mse:.4f}  {span:.3f}{flag}")
    vis = z[np.isfinite(z)]
    print(f"Z_SUPPORTED  min {np.nanmin(vis):.3f}  p50 {np.nanmedian(vis):.3f}  max {np.nanmax(vis):.3f}")
    print(f"COLOR_LIMITS  {vmin:.3f} {vmax:.3f}")
    print(f"CONTOURS  {present}")
    print("QUINTILES_MEAN10")
    for row in qrows:
        print(
            f"  {row['label']}  {row['hits']}/{row['n']}  rate {row['rate']:.4f}  "
            f"wilson {row['wilson_lo']:.4f}-{row['wilson_hi']:.4f}  "
            f"mean10 {row['s_lo']:.4f}-{row['s_hi']:.4f}"
        )
    print("AUROC")
    for row in rows:
        print(
            f"  {row['name']}  {row['definition']}  n={row['n']}  "
            f"auc {row['auc']:.6f}  ci {row['lo']:.6f}-{row['hi']:.6f}"
        )
    print("PORTFOLIO_NOT_ON_MAP  51 designs have no ten-model mean10")
    print(f"PNG  {OUT_PNG}  bytes {OUT_PNG.stat().st_size}")
    print(f"PDF  {OUT_PDF}  bytes {OUT_PDF.stat().st_size}")


if __name__ == "__main__":
    main()
