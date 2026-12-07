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
from scipy.ndimage import binary_opening, label as cc_label
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[3]
CLAUDE_CSV = ROOT / "data/experimental/claude_il7ra/il7ra_90.csv"
SUMMARY_CSV = (
    ROOT / "data/experimental/claude_il7ra/full_release/data/tables/design_summary.csv"
)
MANIFEST = ROOT / "runs/portfolio_nov30/manifest_51.tsv"
PROJ_TSV = ROOT / "runs/portfolio_nov30/peak_valley_v2/our51_peak_valley_projection.tsv"
METRICS_JSON = ROOT / "runs/portfolio_nov30/peak_valley_v2/peak_valley_v2_metrics.json"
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
        ["#F4F8FB", "#D5E4F0", "#A9C6DC", "#6E97B8"],
        N=256,
    )


def style_axes(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(F4P["ink"])
    ax.spines["bottom"].set_color(F4P["ink"])
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)
    ax.tick_params(length=3.5, width=1.05, pad=2.6, colors=F4P["ink"], labelsize=9.5)
    ax.grid(False)
    ax.set_axisbelow(True)


def cohort_rows(metrics: dict) -> list[dict]:
    spec = [
        ("All tested designs", "ensemble ipSAE", ("A", "claude90", "all", "mean10")),
        ("Replicate-concordant set", "ensemble ipSAE", ("A", "claude90_vendor_consensus", "all", "mean10")),
        ("PXDesign subset", "ensemble ipSAE", ("B", "claude90", "PXDesign", "mean10")),
        ("BoltzGen subset", "ensemble ipSAE", ("B", "claude90", "BoltzGen", "mean10")),
        ("External holdout set", "4-model floor", ("A", "blind42_strong_vs_none", "all", "min4")),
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


def draw(cons: pd.DataFrame, metrics: dict, surface: dict, threshold: dict):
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

    fig = plt.figure(figsize=(7.60, 6.80))
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=[1.13, 1.07],
        height_ratios=[1.26, 1.05],
        left=0.092,
        right=0.985,
        top=0.872,
        bottom=0.082,
        wspace=0.28,
        hspace=0.40,
    )
    ax_a = fig.add_subplot(grid[:, 0])
    right = grid[:, 1].subgridspec(2, 1, height_ratios=[1.20, 1.05], hspace=0.46)
    ax_b = fig.add_subplot(right[0, 0])
    bottom = right[1, 0].subgridspec(1, 2, width_ratios=[1.12, 1.08], wspace=0.04)
    ax_lab = fig.add_subplot(bottom[0, 0])
    ax_c = fig.add_subplot(bottom[0, 1], sharey=ax_lab)

    present = [level for level in CONTOUR_LEVELS if finite.min() < level < finite.max()]
    ax_a.contourf(
        surface["gx"],
        surface["gy"],
        z,
        levels=np.linspace(vmin, vmax, 9),
        cmap=cmap,
        norm=norm,
        alpha=0.92,
        zorder=0,
        antialiased=True,
    )
    if present:
        ax_a.contour(
            surface["gx"],
            surface["gy"],
            z,
            levels=present,
            colors="#8AA4BA",
            linewidths=0.55,
            zorder=1,
        )

    diag_hi = min(surface["xmax"], surface["ymax"])
    diag_lo = max(surface["xmin"], surface["ymin"])
    ax_a.plot([diag_lo, diag_hi], [diag_lo, diag_hi], color="#94A3B8", lw=0.95, zorder=2, solid_capstyle="butt")
    ax_a.text(
        0.435,
        0.360,
        "min = mean",
        color="#475569",
        fontsize=9.2,
        fontweight="bold",
        ha="left",
        va="bottom",
        zorder=3,
    )
    ax_a.axvline(cliff, color="#4D4D4D", lw=1.10, ls=(0, (3.0, 1.8)), zorder=3)
    q1_lbl = ax_a.text(
        cliff - 0.012,
        0.752,
        "Bottom quintile (Q1)",
        color="#334155",
        fontsize=9.2,
        fontweight="bold",
        ha="right",
        va="bottom",
        zorder=6,
    )
    q1_lbl.set_path_effects([pe.withStroke(linewidth=2.8, foreground="white")])

    pos = cons.loc[cons["consensus_pos"]]
    neg = cons.loc[cons["consensus_neg"]]
    ax_a.scatter(
        neg["mean10"],
        neg["min10"],
        marker="x",
        s=36,
        c=F4P["ink"],
        linewidths=1.25,
        zorder=5,
        label="Non-binder (n = 39)",
    )
    ax_a.scatter(
        pos["mean10"],
        pos["min10"],
        s=30,
        c=F4P["green_dark"],
        edgecolors=F4P["ink"],
        linewidths=0.55,
        zorder=6,
        label="Binder (n = 35)",
    )
    ax_a.set_xlim(surface["xmin"], surface["xmax"])
    ax_a.set_ylim(surface["ymin"], surface["ymax"])
    ax_a.set_xlabel("Ensemble mean interface score (ipSAE)", fontsize=10.8)
    ax_a.set_ylabel("Worst-case directional score (min ipSAE)", fontsize=10.8)
    style_axes(ax_a)
    f4p_style.add_panel_label(ax_a, "A", x=-0.175, y=1.095, fontsize=15.0)
    ax_a.legend(
        loc="upper left",
        bbox_to_anchor=(0.025, 0.985),
        frameon=False,
        borderaxespad=0.0,
        handlelength=1.15,
        labelspacing=0.30,
        fontsize=9.2,
    )
    pos_a = ax_a.get_position()
    cax = fig.add_axes([pos_a.x0 + 0.015, pos_a.y1 + 0.032, pos_a.width * 0.54, 0.017])
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cbar.outline.set_linewidth(0.75)
    cbar.outline.set_edgecolor(F4P["dark_gray"])
    cbar.ax.tick_params(labelsize=8.8, length=2.4, width=0.75, pad=2.0, colors=F4P["ink"])
    tick_candidates = [round(vmin, 2), round(0.5 * (vmin + vmax), 2), round(vmax, 2)]
    cbar.set_ticks(sorted(set(tick_candidates)))
    cax.set_title("P(binder)", fontsize=9.4, fontweight="bold", color=F4P["ink"], pad=3.5, loc="left")
    cax.grid(False)

    xq = np.arange(len(qrows), dtype=float)
    rates = np.array([row["rate"] for row in qrows], dtype=float)
    lo = np.array([row["wilson_lo"] for row in qrows], dtype=float)
    hi = np.array([row["wilson_hi"] for row in qrows], dtype=float)
    ax_b.errorbar(
        xq,
        rates,
        yerr=np.vstack([rates - lo, hi - rates]),
        fmt="o",
        ms=7.0,
        color=F4P["ink"],
        ecolor=F4P["ink"],
        elinewidth=1.2,
        capsize=3.6,
        capthick=1.1,
        zorder=4,
    )
    base = 35.0 / 74.0
    ax_b.axhline(base, color="#8A8A8A", lw=0.95, ls=(0, (3, 1.8)), zorder=1)
    for i, row in enumerate(qrows):
        ax_b.text(
            i,
            hi[i] + 0.04,
            f"{row['hits']}/{row['n']}",
            ha="center",
            va="bottom",
            fontsize=9.4,
            fontweight="bold",
            color=F4P["ink"],
            zorder=5,
        )
    base_label = ax_b.text(
        4.15,
        base + 0.026,
        "35/74 (0.47)",
        ha="left",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#334155",
        clip_on=False,
        zorder=6,
    )
    base_label.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])
    ax_b.set_xticks(xq)
    ax_b.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"])
    ax_b.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_b.set_xlim(-0.55, 5.95)
    ax_b.set_ylim(-0.06, 1.16)
    ax_b.set_xlabel("Ensemble ipSAE quintile", fontsize=10.8)
    ax_b.set_ylabel("Experimental binding rate", fontsize=10.8)
    ax_b.set_title("Binding rate by score quintile", loc="left", pad=8, color=F4P["ink"], fontsize=11.8, fontweight="bold")
    style_axes(ax_b)
    f4p_style.add_panel_label(ax_b, "B", x=-0.22, y=1.08, fontsize=15.0)

    rows = cohort_rows(metrics)
    # Four IL-7Rα rows, then a gap, then the separate Blind-42 test.
    ys = np.array([4.15, 3.15, 2.15, 1.15, -0.15])
    ax_c.errorbar(
        [row["auc"] for row in rows],
        ys,
        xerr=[
            [row["auc"] - row["lo"] for row in rows],
            [row["hi"] - row["auc"] for row in rows],
        ],
        fmt="o",
        ms=6.4,
        color=F4P["blue_dark"],
        ecolor=F4P["ink"],
        elinewidth=1.2,
        capsize=3.2,
        capthick=1.05,
        zorder=3,
    )
    ax_c.plot([0.5, 0.5], [-0.85, 4.54], color="#94A3B8", lw=0.95, ls=(0, (2.6, 1.8)), zorder=1)
    ax_c.set_xlim(0.22, 1.04)
    ax_c.set_ylim(-0.85, 4.94)
    ax_c.set_xticks([0.25, 0.50, 0.75, 1.00])
    ax_c.set_xlabel("AUROC", fontsize=10.8)
    style_axes(ax_c)
    ax_c.set_yticks([])
    ax_c.spines["left"].set_visible(False)
    chance = ax_c.text(0.5, 4.60, "0.5", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#475569", clip_on=False)
    chance.set_path_effects([pe.withStroke(linewidth=2.4, foreground="white")])
    for spine in ax_lab.spines.values():
        spine.set_visible(False)
    ax_lab.set_xticks([])
    ax_lab.set_yticks([])
    ax_lab.set_facecolor("none")
    ax_lab.tick_params(left=False, labelleft=False)
    for y_pos, row in zip(ys, rows):
        ax_lab.text(
            0.98,
            y_pos,
            f"{row['name']} (n = {row['n']})",
            ha="right",
            va="center",
            fontsize=9.0,
            color=F4P["ink"],
            transform=ax_lab.get_yaxis_transform(),
            clip_on=False,
        )
    f4p_style.add_panel_label(ax_lab, "C", x=-0.02, y=1.10, fontsize=15.0)
    ax_lab.text(
        0.0,
        1.02,
        "Cohort discrimination",
        transform=ax_lab.transAxes,
        ha="left",
        va="bottom",
        fontsize=11.8,
        fontweight="bold",
        color=F4P["ink"],
        clip_on=False,
    )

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
    cons = merged.loc[merged["consensus"]].reset_index(drop=True)
    if int(cons["consensus_pos"].sum()) != 35 or int(cons["consensus_neg"].sum()) != 39:
        raise SystemExit("consensus cohort is not 35 binders and 39 non-binders")
    threshold = mean10_threshold(cons["mean10"].to_numpy(dtype=float), np.arange(len(cons)))
    surface = build_surface(cons)
    fig, qrows, rows, gap_px, present, vmin, vmax = draw(cons, metrics, surface, threshold)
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
