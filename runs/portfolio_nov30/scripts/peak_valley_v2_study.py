#!/usr/bin/env python3
"""Peak-valley 2.0: leakage-free LOO / nested CV on real IL-7Ra wet-lab tables.

CPU only. Does not write amino-acid sequences, and does not modify the
leaderboard, scripts/16, scripts/19, or the frozen cluster-vs-blind figure.

Pre-registered operating rules (fixed before any cohort statistic is read
back for interpretation inside this process):

* Claude-90 endpoint is binder_final. Blind-42 primary endpoint is
  adaptyv strong vs none; weak is held out of the binary cohort.
* Consensus cohort: both_bind vs (Adaptyv non_binder AND Twist non_binder).
  Adaptyv not_expressed is excluded from that cohort.
* Scalar scores min4, mean10 and epitope size are label-free. Higher is the
  pre-registered peak direction. No sign is flipped from labels.
* min4 on Claude is min(ef2full, ptxv2, boltz2, chai1) ipSAE.
  mean10 is the mean of the ten ipSAE columns. Blind-42 has no ten-model
  panel; mean10 is left missing there. Blind min4 is
  min(ESMFold2 ipSAE, Protenix ipSAE, Boltz-2 ipSAE, Chai-1 ipTM).
* kNN peak score = mean endpoint of the k nearest training-fold neighbours.
* Locked k is 5 when n >= 25, otherwise 3.
* Nested k is chosen inside each outer training fold from
  {3, 5, 7} (n >= 25) or {3, 5} (n < 25), k <= n-2, maximising inner
  ROC-AUC and breaking ties toward the smaller k.
* Standardisation, PCA and the spectral manifold are fit on the training
  fold only. Neighbour labels never include the held-out point.
* Hard calls use a threshold chosen on the training fold only
  (balanced accuracy, ties broken by predicted-positive rate closest to
  the training prevalence, then by the larger threshold).
* Historical hard bar: top-25% peak purity and bottom-25% valley purity
  both >= 0.75.
* Projection of the 51 clusters uses locked k=5 against each wet-lab
  reference. Zone cut-points are the reference LOO score quartiles.
  A query is out of distribution in a space when its nearest-reference
  distance exceeds the 95th percentile of that reference's LOO nearest
  distances. Our designs do not move those cut-points.
* The joint structural manifold is a PCA (up to 5 components) concatenated
  with a 2-D spectral layout of a UMAP fuzzy kNN graph. Stochastic UMAP
  optimisation is not run: umap-learn is not installed, and a random
  embedding cannot be refit identically inside every nested fold.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from Bio.SeqUtils.ProtParam import ProteinAnalysis

ROOT = Path("/root/autodl-tmp/changjiang")
OUT_DIR = ROOT / "runs" / "portfolio_nov30" / "peak_valley_v2"
FIG_PNG = ROOT / "docs" / "figures" / "fig5_peak_valley_v2_wetlab.png"
FIG_PDF = ROOT / "docs" / "figures" / "fig5_peak_valley_v2_wetlab.pdf"
SUMMARY_PATH = OUT_DIR / "peak_valley_v2_summary.tsv"
PROJ_PATH = OUT_DIR / "our51_peak_valley_projection.tsv"
JSON_PATH = OUT_DIR / "peak_valley_v2_metrics.json"

AA = set("ACDEFGHIKLMNPQRSTVWY")
AA_RUN = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{20,}")
KD = {
    "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8,
    "G": -0.4, "H": -3.2, "I": 4.5, "K": -3.9, "L": 3.8,
    "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5, "R": -4.5,
    "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
}
IPSAE10 = [
    "ipsae_min_ef2fast", "ipsae_min_ef2full", "ipsae_min_ptxv2", "ipsae_min_odde",
    "ipsae_min_afm3", "ipsae_min_boltz2", "ipsae_min_chai1", "ipsae_min_of3",
    "ipsae_min_rf3", "ipsae_min_af3of3",
]
MIN4_CLAUDE = [
    "ipsae_min_ef2full", "ipsae_min_ptxv2", "ipsae_min_boltz2", "ipsae_min_chai1",
]
BLIND_STRUCT = [
    "esmfold2_ipsae_max", "protenix_ipsae_max", "boltz2_ipsae_max",
    "esmfold2_iptm", "protenix_iptm", "boltz2_iptm", "chai1_iptm",
]
PHYS_NAMES = [
    "length", "pI", "charge_pH74", "gravy", "max_kd_pos_run",
    "frac_DE", "frac_KR", "frac_FWY", "instability",
]

FIELDS = [
    "test", "dataset", "stratum", "method",
    "n", "n_pos", "n_neg", "k_median",
    "roc_auc", "auc_ci95_lo", "auc_ci95_hi", "pr_auc", "pr_baseline",
    "peak25_pos", "peak25_n", "peak25_purity",
    "peak33_pos", "peak33_n", "peak33_purity",
    "valley25_neg", "valley25_n", "valley25_purity",
    "valley33_neg", "valley33_n", "valley33_purity",
    "ef25", "ef33",
    "drop20_tp_lost", "drop20_fp_cleared", "drop20_n",
    "drop20_tp_retained_frac", "drop20_fp_cleared_frac",
    "drop30_tp_lost", "drop30_fp_cleared", "drop30_n",
    "drop30_tp_retained_frac", "drop30_fp_cleared_frac",
    "hard_tpr", "hard_tnr", "hard_ba", "hard_accuracy",
    "tail_bar_0.75",
    "n_both_pos", "n_both_neg", "n_a_only", "n_b_only", "n_discord",
    "discord_rate", "acc_ceiling_sym", "bayes_error", "acc_ceiling_reads",
    "n_peak", "n_transition", "n_valley", "n_conflict", "n_ood",
    "notes",
]


def log(msg: str) -> None:
    text = str(msg)
    if AA_RUN.search(text):
        raise SystemExit("refusing to print a string that looks like a raw sequence")
    print(text, flush=True)


def locked_k(n: int) -> int:
    return 5 if n >= 25 else 3


def k_grid(n: int) -> tuple[int, ...]:
    cands = (3, 5, 7) if n >= 25 else (3, 5)
    return tuple(k for k in cands if k <= n - 2)


def n_at(n: int, frac: float) -> int:
    """Half-up count. Exact for 0.20 and 0.30 on n=90."""
    return int(max(1, min(n - 1, np.floor(n * frac + 0.5))))


def roc_auc(y, s) -> float:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0 or len(y) == 0:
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


def average_precision(y, s) -> float:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    n_pos = int(y.sum())
    if n_pos == 0 or len(y) == 0:
        return float("nan")
    if np.unique(s).size < 2:
        return float(n_pos / len(y))
    order = np.argsort(-s, kind="mergesort")
    y_s = y[order]
    tp = np.cumsum(y_s)
    prec = tp / np.arange(1, len(y) + 1)
    return float(prec[y_s == 1].sum() / n_pos)


def bootstrap_auc(y, s, n_boot: int = 2000, seed: int = 42):
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    point = roc_auc(y, s)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        return point, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        ii = np.concatenate([
            rng.choice(pos, size=len(pos), replace=True),
            rng.choice(neg, size=len(neg), replace=True),
        ])
        aucs[b] = roc_auc(y[ii], s[ii])
    lo, hi = np.nanpercentile(aucs, [2.5, 97.5])
    return point, float(lo), float(hi)


def choose_threshold(y, s) -> float:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0 or len(y) == 0:
        return 0.5
    prev = n_pos / len(y)
    uniq = np.unique(s)
    cands = np.concatenate([uniq, [uniq[-1] + 1.0]])
    best_key = None
    best_t = float(uniq[0])
    for t in cands:
        pred = s >= t
        tp = int(np.sum(pred & (y == 1)))
        tn = int(np.sum(~pred & (y == 0)))
        ba = 0.5 * ((tp / n_pos) + (tn / n_neg))
        rate = float(pred.mean())
        key = (ba, -abs(rate - prev), float(t))
        if best_key is None or key > best_key:
            best_key = key
            best_t = float(t)
    return best_t


def hard_from_calls(y, calls) -> dict:
    y = np.asarray(y).astype(int)
    c = np.asarray(calls).astype(int)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    tp = int(np.sum((c == 1) & (y == 1)))
    tn = int(np.sum((c == 0) & (y == 0)))
    tpr = tp / n_pos if n_pos else float("nan")
    tnr = tn / n_neg if n_neg else float("nan")
    acc = (tp + tn) / len(y) if len(y) else float("nan")
    ba = 0.5 * (tpr + tnr) if np.isfinite(tpr) and np.isfinite(tnr) else float("nan")
    return {
        "hard_tpr": tpr,
        "hard_tnr": tnr,
        "hard_ba": ba,
        "hard_accuracy": acc,
    }


def nested_threshold_calls(s, y) -> np.ndarray:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    n = len(y)
    calls = np.zeros(n, dtype=int)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        t = choose_threshold(y[mask], s[mask])
        calls[i] = int(s[i] >= t)
    return calls


def neighbor_order(D: np.ndarray, id_codes: np.ndarray) -> np.ndarray:
    D = np.array(D, dtype=float, copy=True)
    np.fill_diagonal(D, np.inf)
    secondary = np.broadcast_to(np.asarray(id_codes), D.shape)
    return np.lexsort((secondary, D), axis=1)


def ranking_block(y, s, id_codes) -> dict:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    id_codes = np.asarray(id_codes)
    n = len(y)
    n_pos = int(y.sum())
    n_neg = n - n_pos
    auc, lo, hi = bootstrap_auc(y, s)
    pr = average_precision(y, s)
    base = n_pos / n if n else float("nan")
    order_asc = np.lexsort((id_codes, s))
    out = {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "roc_auc": auc,
        "auc_ci95_lo": lo,
        "auc_ci95_hi": hi,
        "pr_auc": pr,
        "pr_baseline": base,
    }
    specs = {
        "peak25": (0.25, False),
        "peak33": (0.33, False),
        "valley25": (0.25, True),
        "valley33": (0.33, True),
    }
    for key, (frac, low) in specs.items():
        m = n_at(n, frac)
        sel = order_asc[:m] if low else order_asc[-m:]
        if low:
            neg = int(np.sum(y[sel] == 0))
            out[f"{key}_neg"] = neg
            out[f"{key}_n"] = m
            out[f"{key}_purity"] = neg / m if m else float("nan")
        else:
            pos = int(np.sum(y[sel] == 1))
            out[f"{key}_pos"] = pos
            out[f"{key}_n"] = m
            out[f"{key}_purity"] = pos / m if m else float("nan")
    for frac, tag in ((0.25, "ef25"), (0.33, "ef33")):
        m = n_at(n, frac)
        sel = order_asc[-m:]
        pos = int(np.sum(y[sel] == 1))
        purity = pos / m if m else float("nan")
        out[tag] = purity / base if base and np.isfinite(purity) else float("nan")
    for frac, tag in ((0.20, "drop20"), (0.30, "drop30")):
        m = n_at(n, frac)
        sel = order_asc[:m]
        tp_lost = int(np.sum(y[sel] == 1))
        fp_cleared = int(np.sum(y[sel] == 0))
        out[f"{tag}_tp_lost"] = tp_lost
        out[f"{tag}_fp_cleared"] = fp_cleared
        out[f"{tag}_n"] = m
        out[f"{tag}_tp_retained_frac"] = (1.0 - tp_lost / n_pos) if n_pos else float("nan")
        out[f"{tag}_fp_cleared_frac"] = (fp_cleared / n_neg) if n_neg else float("nan")
    p25 = out["peak25_purity"]
    v25 = out["valley25_purity"]
    out["tail_bar_0.75"] = (
        "pass" if np.isfinite(p25) and np.isfinite(v25) and p25 >= 0.75 and v25 >= 0.75 else "fail"
    )
    return out


def loo_scaled_distance(X: np.ndarray) -> np.ndarray:
    """D[i, j] = Euclidean distance after z-scoring on every point except i."""
    X = np.asarray(X, dtype=float)
    n, _p = X.shape
    total = X.sum(axis=0)
    total_sq = np.sum(X * X, axis=0)
    mu = (total - X) / (n - 1)
    ex2 = (total_sq - X * X) / (n - 1)
    var = np.clip(ex2 - mu * mu, 0.0, None)
    sd = np.sqrt(var)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Z = (X[None, :, :] - mu[:, None, :]) / sd[:, None, :]
    Zi = Z[np.arange(n), np.arange(n), :]
    D = np.linalg.norm(Zi[:, None, :] - Z, axis=-1)
    np.fill_diagonal(D, np.inf)
    return D


def knn_mean(y_neighbors: np.ndarray) -> float:
    return float(np.mean(y_neighbors)) if len(y_neighbors) else float("nan")


def sequence_or_set_nested(D: np.ndarray, y, id_codes, ks: tuple[int, ...]):
    """Symmetric feature distance. Diagonal ignored. Labels of i never used for i."""
    y = np.asarray(y).astype(int)
    id_codes = np.asarray(id_codes)
    n = len(y)
    order = neighbor_order(D, id_codes)
    scores = np.zeros(n, dtype=float)
    calls = np.zeros(n, dtype=int)
    used = np.zeros(n, dtype=int)
    for i in range(n):
        S = np.array([j for j in range(n) if j != i])
        best_auc = -1.0
        best_k = ks[0]
        best_inner = None
        for k in ks:
            inner = np.empty(len(S), dtype=float)
            for t, j in enumerate(S):
                neigh = [p for p in order[j] if p != i][:k]
                inner[t] = y[neigh].mean()
            auc = roc_auc(y[S], inner)
            if (auc > best_auc + 1e-12) or (abs(auc - best_auc) <= 1e-12 and k < best_k):
                best_auc = auc
                best_k = k
                best_inner = inner
        neigh_i = [p for p in order[i] if p != i][:best_k]
        scores[i] = float(y[neigh_i].mean())
        t = choose_threshold(y[S], best_inner)
        calls[i] = int(scores[i] >= t)
        used[i] = best_k
    return scores, calls, used


def sequence_or_set_locked(D: np.ndarray, y, id_codes, k: int):
    y = np.asarray(y).astype(int)
    id_codes = np.asarray(id_codes)
    n = len(y)
    order = neighbor_order(D, id_codes)
    scores = np.zeros(n, dtype=float)
    calls = np.zeros(n, dtype=int)
    for i in range(n):
        S = np.array([j for j in range(n) if j != i])
        inner = np.empty(len(S), dtype=float)
        for t, j in enumerate(S):
            neigh = [p for p in order[j] if p != i][:k]
            inner[t] = y[neigh].mean()
        neigh_i = [p for p in order[i] if p != i][:k]
        scores[i] = float(y[neigh_i].mean())
        t = choose_threshold(y[S], inner)
        calls[i] = int(scores[i] >= t)
    return scores, calls


def phys_nested(X: np.ndarray, y, id_codes, ks: tuple[int, ...]):
    y = np.asarray(y).astype(int)
    id_codes = np.asarray(id_codes)
    n = len(y)
    scores = np.zeros(n, dtype=float)
    calls = np.zeros(n, dtype=int)
    used = np.zeros(n, dtype=int)
    for i in range(n):
        S = np.array([j for j in range(n) if j != i])
        Xs = X[S]
        ys = y[S]
        ids = id_codes[S]
        D_inner = loo_scaled_distance(Xs)
        order = neighbor_order(D_inner, ids)
        best_auc = -1.0
        best_k = ks[0]
        best_inner = None
        for k in ks:
            inner = ys[order[:, :k]].mean(axis=1)
            auc = roc_auc(ys, inner)
            if (auc > best_auc + 1e-12) or (abs(auc - best_auc) <= 1e-12 and k < best_k):
                best_auc = auc
                best_k = k
                best_inner = inner
        mu = Xs.mean(axis=0)
        sd = Xs.std(axis=0, ddof=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        Zs = (Xs - mu) / sd
        zi = (X[i] - mu) / sd
        d = np.linalg.norm(Zs - zi[None, :], axis=1)
        ord_i = np.lexsort((ids, d))
        scores[i] = float(ys[ord_i[:best_k]].mean())
        t = choose_threshold(ys, best_inner)
        calls[i] = int(scores[i] >= t)
        used[i] = best_k
    return scores, calls, used


def phys_locked(X: np.ndarray, y, id_codes, k: int):
    return phys_nested(X, y, id_codes, (k,))


def pca_project(X_train: np.ndarray, X_test: np.ndarray, n_comp: int = 5):
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0, ddof=0)
    keep = sd >= 1e-8
    if int(keep.sum()) == 0:
        ztr = np.zeros((len(X_train), 1))
        zte = np.zeros((len(X_test), 1))
        return ztr, zte
    sd_k = sd[keep]
    Ztr = (X_train[:, keep] - mu[keep]) / sd_k
    Zte = (X_test[:, keep] - mu[keep]) / sd_k
    _u, svals, vt = np.linalg.svd(Ztr, full_matrices=False)
    rank = int(np.sum(svals > 1e-8))
    r = max(1, min(n_comp, rank, vt.shape[0]))
    W = vt[:r].T
    return Ztr @ W, Zte @ W


def spectral_embed(Z: np.ndarray, k_graph: int = 10, n_comp: int = 2) -> np.ndarray:
    n = Z.shape[0]
    E = np.zeros((n, n_comp), dtype=float)
    if n < 5:
        return E
    diff = Z[:, None, :] - Z[None, :, :]
    D = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))
    np.fill_diagonal(D, np.inf)
    kg = int(min(k_graph, n - 1))
    idx = np.argsort(D, axis=1)[:, :kg]
    dists = np.take_along_axis(D, idx, axis=1)
    rho = dists[:, :1]
    target = np.log2(kg)
    delta = np.maximum(dists - rho, 0.0)
    lo = np.full(n, 1e-6)
    hi = np.full(n, 1.0)
    for _ in range(24):
        val = np.exp(-delta / hi[:, None]).sum(axis=1)
        if np.all(val >= target):
            break
        hi = np.where(val < target, hi * 2.0, hi)
    for _ in range(40):
        mid = (lo + hi) / 2.0
        val = np.exp(-delta / np.maximum(mid[:, None], 1e-12)).sum(axis=1)
        lo = np.where(val < target, mid, lo)
        hi = np.where(val < target, hi, mid)
    sigma = np.maximum((lo + hi) / 2.0, 1e-8)
    w = np.exp(-delta / sigma[:, None])
    W = np.zeros((n, n), dtype=float)
    rows = np.repeat(np.arange(n), kg)
    W[rows, idx.ravel()] = w.ravel()
    Wt = W.T
    W = W + Wt - W * Wt
    np.fill_diagonal(W, 0.0)
    deg = W.sum(axis=1)
    deg = np.where(deg < 1e-12, 1e-12, deg)
    dinv = 1.0 / np.sqrt(deg)
    M = dinv[:, None] * W * dinv[None, :]
    evals, evecs = np.linalg.eigh(M)
    order = [j for j in np.argsort(evals)[::-1] if evals[j] <= 1.0 - 1e-6]
    if len(order) < n_comp:
        order = list(np.argsort(evals)[::-1][1 : 1 + n_comp])
    take = order[:n_comp]
    E[:, : len(take)] = np.real(evecs[:, take])
    return E


def lle_oos(x: np.ndarray, X: np.ndarray, Y: np.ndarray, k: int = 8) -> np.ndarray:
    d = np.linalg.norm(X - x[None, :], axis=1)
    kk = int(min(k, len(X)))
    nn = np.argsort(d)[:kk]
    Z = X[nn] - x[None, :]
    C = Z @ Z.T
    trace = float(np.trace(C))
    C.flat[:: kk + 1] += 1e-3 * (trace if trace > 0 else 1.0)
    try:
        w = np.linalg.solve(C, np.ones(kk))
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(C, np.ones(kk), rcond=None)[0]
    w_sum = float(w.sum())
    if abs(w_sum) < 1e-12:
        w = np.full(kk, 1.0 / kk)
    else:
        w = w / w_sum
    return w @ Y[nn]


def embed_neighbor_index(X, train_idx, test_idx, id_codes) -> np.ndarray:
    Xtr = X[train_idx]
    Xte = X[test_idx][None, :]
    if len(train_idx) < 8:
        Ztr, Zte = pca_project(Xtr, Xte, n_comp=min(5, max(1, Xtr.shape[1]), max(1, len(train_idx) - 1)))
        Jtr, jte = Ztr, Zte[0]
    else:
        Ztr, Zte = pca_project(Xtr, Xte, n_comp=5)
        Etr = spectral_embed(Ztr, k_graph=min(10, len(train_idx) - 1), n_comp=2)
        Ete = lle_oos(Zte[0], Ztr, Etr, k=min(8, len(train_idx)))
        Jtr = np.concatenate([Ztr, Etr], axis=1)
        jte = np.concatenate([Zte[0], Ete])
    sd = Jtr.std(axis=0, ddof=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Jtr = Jtr / sd
    jte = jte / sd
    d = np.linalg.norm(Jtr - jte[None, :], axis=1)
    order = np.lexsort((id_codes[train_idx], d))
    return train_idx[order]


def manifold_family(X: np.ndarray, y, id_codes, ks: tuple[int, ...], label: str):
    """One embedding per training fold, then every k in `ks`.

    Returns nested (scores, calls, k_used) and a dict of locked-k results.
    The embedding does not depend on k, so locked and nested share fits.
    """
    y = np.asarray(y).astype(int)
    id_codes = np.asarray(id_codes)
    X = np.asarray(X, dtype=float)
    n = len(y)
    per_k_scores = {k: np.zeros(n, dtype=float) for k in ks}
    per_k_calls = {k: np.zeros(n, dtype=int) for k in ks}
    used = np.zeros(n, dtype=int)
    nested_scores = np.zeros(n, dtype=float)
    nested_calls = np.zeros(n, dtype=int)
    for i in range(n):
        if i % 10 == 0:
            log(f"  manifold {label} outer {i + 1}/{n}")
        S = np.array([j for j in range(n) if j != i])
        inner_by_k = {k: np.empty(len(S), dtype=float) for k in ks}
        for t, j in enumerate(S):
            train_idx = np.array([u for u in S if u != j])
            neigh = embed_neighbor_index(X, train_idx, j, id_codes)
            for k in ks:
                inner_by_k[k][t] = float(y[neigh[: min(k, len(neigh))]].mean())
        neigh_i = embed_neighbor_index(X, S, i, id_codes)
        best_auc = -1.0
        best_k = ks[0]
        for k in ks:
            auc = roc_auc(y[S], inner_by_k[k])
            if (auc > best_auc + 1e-12) or (abs(auc - best_auc) <= 1e-12 and k < best_k):
                best_auc = float(auc) if np.isfinite(auc) else -1.0
                best_k = k
            kk = min(k, len(neigh_i))
            per_k_scores[k][i] = float(y[neigh_i[:kk]].mean())
            tstar = choose_threshold(y[S], inner_by_k[k])
            per_k_calls[k][i] = int(per_k_scores[k][i] >= tstar)
        used[i] = best_k
        nested_scores[i] = per_k_scores[best_k][i]
        nested_calls[i] = per_k_calls[best_k][i]
    locked = {k: (per_k_scores[k], per_k_calls[k], np.full(n, k, dtype=int)) for k in ks}
    return (nested_scores, nested_calls, used), locked


def same_generator_fraction(D: np.ndarray, groups: np.ndarray, id_codes: np.ndarray, k: int) -> float:
    order = neighbor_order(D, id_codes)
    n = len(groups)
    fracs = []
    for i in range(n):
        neigh = order[i, :k]
        fracs.append(float(np.mean(groups[neigh] == groups[i])))
    return float(np.mean(fracs))


def norm_seq(seq: str) -> str:
    s = "".join(str(seq).split()).upper()
    bad = sorted(set(s) - AA)
    if bad or not s:
        raise SystemExit(f"nonstandard residue alphabet, bad={bad}, length={len(s)}")
    return s


def sha256_seq(seq: str) -> str:
    return hashlib.sha256(norm_seq(seq).encode("ascii")).hexdigest()


def physchem_row(seq: str) -> np.ndarray:
    seq = norm_seq(seq)
    pa = ProteinAnalysis(seq)
    hydro_run = 0
    best = 0
    for aa in seq:
        if KD[aa] > 0:
            hydro_run += 1
            best = max(best, hydro_run)
        else:
            hydro_run = 0
    L = float(len(seq))
    return np.array([
        L,
        float(pa.isoelectric_point()),
        float(pa.charge_at_pH(7.4)),
        float(pa.gravy()),
        float(best),
        (seq.count("D") + seq.count("E")) / L,
        (seq.count("K") + seq.count("R")) / L,
        (seq.count("F") + seq.count("W") + seq.count("Y")) / L,
        float(pa.instability_index()),
    ], dtype=float)


def parse_epitope(text: str) -> frozenset:
    out = []
    for tok in str(text).split(";"):
        num = ""
        for ch in reversed(tok.strip()):
            if ch.isdigit():
                num = ch + num
            else:
                break
        if num:
            out.append(int(num))
    return frozenset(out)


def jaccard_distance_sets(sets: list[frozenset]) -> np.ndarray:
    n = len(sets)
    D = np.zeros((n, n), dtype=float)
    for i in range(n):
        si = sets[i]
        for j in range(i + 1, n):
            sj = sets[j]
            union = len(si | sj)
            if union == 0:
                d = 1.0
            else:
                d = 1.0 - (len(si & sj) / union)
            D[i, j] = D[j, i] = d
    return D


def jaccard_distance_binary(B: np.ndarray) -> np.ndarray:
    B = np.asarray(B, dtype=float)
    inter = B @ B.T
    sizes = B.sum(axis=1)
    union = sizes[:, None] + sizes[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        jac = np.where(union > 0, inter / union, 0.0)
    D = 1.0 - jac
    np.fill_diagonal(D, 0.0)
    return D


def make_aligner() -> PairwiseAligner:
    return PairwiseAligner(
        mode="global",
        match_score=1,
        mismatch_score=-1,
        open_gap_score=-1,
        extend_gap_score=-0.5,
    )


def alignment_distance(a: str, b: str, aligner: PairwiseAligner) -> float:
    if a == b:
        return 0.0
    aln = aligner.align(a, b)[0]
    counts = aln.counts()
    denom = int(counts.identities) + int(counts.mismatches) + int(counts.gaps)
    if denom <= 0:
        return 1.0
    return 1.0 - (int(counts.identities) / denom)


def pairwise_alignment_distance(seqs: list[str], aligner: PairwiseAligner, label: str) -> np.ndarray:
    n = len(seqs)
    D = np.zeros((n, n), dtype=float)
    n_pairs = n * (n - 1) // 2
    done = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = alignment_distance(seqs[i], seqs[j], aligner)
            D[i, j] = D[j, i] = d
            done += 1
            if done % 1000 == 0:
                log(f"  alignment {label} {done}/{n_pairs}")
    return D


def query_alignment_distance(queries: list[str], refs: list[str], aligner: PairwiseAligner, label: str) -> np.ndarray:
    D = np.zeros((len(queries), len(refs)), dtype=float)
    total = len(queries) * len(refs)
    done = 0
    for i, q in enumerate(queries):
        for j, r in enumerate(refs):
            D[i, j] = alignment_distance(q, r, aligner)
            done += 1
            if done % 1000 == 0:
                log(f"  alignment {label} {done}/{total}")
    return D


def symmetric_rater_ceiling(n_discord: int, n: int) -> dict:
    """Equal-accuracy, conditionally independent two-rater bound.

    delta = 2 alpha (1 - alpha), alpha > 1/2, so
    alpha = [1 + sqrt(1 - 2 delta)] / 2.
    A predictor that recovers only the latent state cannot exceed alpha
    against a single rater, and the Bayes error on that rater is 1 - alpha.
    The read ceiling is the fraction of individual vendor reads matched by
    one call per molecule: (n + n_agree) / (2n).
    """
    if n <= 0 or n_discord > n or 2 * n_discord >= n:
        return {
            "discord_rate": float("nan"),
            "acc_ceiling_sym": float("nan"),
            "bayes_error": float("nan"),
            "acc_ceiling_reads": float("nan"),
        }
    delta = n_discord / n
    alpha = 0.5 * (1.0 + np.sqrt(1.0 - 2.0 * delta))
    n_agree = n - n_discord
    return {
        "discord_rate": delta,
        "acc_ceiling_sym": float(alpha),
        "bayes_error": float(1.0 - alpha),
        "acc_ceiling_reads": (n + n_agree) / (2.0 * n),
    }


def blank_row(**kwargs) -> dict:
    row = {k: "NA" for k in FIELDS}
    row.update(kwargs)
    return row


def fmt(value):
    if value is None:
        return "NA"
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "NA"
        return f"{float(value):.6f}"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return str(value)


def write_tsv(path: Path, rows: list[dict]) -> None:
    lines = ["\t".join(FIELDS)]
    for row in rows:
        lines.append("\t".join(fmt(row.get(k, "NA")) for k in FIELDS))
    text = "\n".join(lines) + "\n"
    if AA_RUN.search(text):
        raise SystemExit(f"refusing to write a sequence-like token into {path}")
    path.write_text(text)


def pack_method_row(test, dataset, stratum, method, y, s, calls, id_codes, k_used, notes) -> dict:
    block = ranking_block(y, s, id_codes)
    block.update(hard_from_calls(y, calls))
    if k_used is None:
        k_med = "NA"
    else:
        k_med = float(np.median(np.asarray(k_used)))
    row = blank_row(
        test=test,
        dataset=dataset,
        stratum=stratum,
        method=method,
        notes=notes,
        k_median=k_med,
    )
    for key, value in block.items():
        row[key] = value
    return row


def subset_frame(scores: dict, mask: np.ndarray, y, id_codes, calls_bank: dict):
    """Slice already-computed full-cohort scores. No refit."""
    out_scores = {k: v[mask] for k, v in scores.items()}
    out_calls = {k: v[mask] for k, v in calls_bank.items()}
    return out_scores, out_calls, y[mask], id_codes[mask]


def zone_from_score(score: float, dist: float, p25: float, p75: float, d95: float) -> str:
    if not np.isfinite(dist) or dist > d95:
        return "ood"
    if score >= p75:
        return "peak"
    if score <= p25:
        return "valley"
    return "transition"


def combine_zones(z1: str, z2: str) -> str:
    if z1 == "ood" and z2 == "ood":
        return "ood"
    if z1 == "ood":
        return z2
    if z2 == "ood":
        return z1
    if z1 == z2:
        return z1
    if {z1, z2} == {"peak", "valley"}:
        return "conflict"
    return "transition"


def consensus_zone(zc: str, zb: str) -> str:
    if zc == "peak" and zb == "peak":
        return "peak"
    if zc == "valley" and zb == "valley":
        return "valley"
    if zc == "ood" and zb == "ood":
        return "ood"
    return "transition"


def project_scores(query_X, ref_X, query_D, ref_D, ref_y, ref_ids, k: int):
    """Hit-rate of k nearest references. ref_D is square; query_D is (n_query, n_ref)."""
    ref_y = np.asarray(ref_y).astype(int)
    order_ref = neighbor_order(ref_D, ref_ids)
    ref_scores = ref_y[order_ref[:, :k]].mean(axis=1)
    ref_nn = []
    Dref = np.array(ref_D, copy=True)
    np.fill_diagonal(Dref, np.inf)
    for i in range(len(ref_y)):
        ref_nn.append(float(np.min(Dref[i])))
    ref_nn = np.asarray(ref_nn)
    q_scores = np.zeros(query_D.shape[0], dtype=float)
    q_nn = np.zeros(query_D.shape[0], dtype=float)
    for i in range(query_D.shape[0]):
        order = np.lexsort((ref_ids, query_D[i]))
        q_scores[i] = float(ref_y[order[:k]].mean())
        q_nn[i] = float(query_D[i, order[0]])
    return ref_scores, ref_nn, q_scores, q_nn


def project_phys(query_X, ref_X, ref_y, ref_ids, k: int):
    ref_y = np.asarray(ref_y).astype(int)
    D_loo = loo_scaled_distance(ref_X)
    ref_scores, _calls = sequence_or_set_locked(D_loo, ref_y, ref_ids, k)[:2] if False else (None, None)
    order = neighbor_order(D_loo, ref_ids)
    ref_scores = ref_y[order[:, :k]].mean(axis=1)
    ref_nn = np.min(np.where(np.isfinite(D_loo), D_loo, np.inf), axis=1)
    mu = ref_X.mean(axis=0)
    sd = ref_X.std(axis=0, ddof=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Zr = (ref_X - mu) / sd
    Zq = (query_X - mu) / sd
    q_scores = np.zeros(len(query_X), dtype=float)
    q_nn = np.zeros(len(query_X), dtype=float)
    for i in range(len(query_X)):
        d = np.linalg.norm(Zr - Zq[i][None, :], axis=1)
        order_i = np.lexsort((ref_ids, d))
        q_scores[i] = float(ref_y[order_i[:k]].mean())
        q_nn[i] = float(d[order_i[0]])
    return ref_scores, ref_nn, q_scores, q_nn


def tally(zones: list[str]) -> dict:
    keys = ["peak", "transition", "valley", "conflict", "ood"]
    return {f"n_{k}": int(sum(z == k for z in zones)) for k in keys}


def run_self_tests() -> None:
    y = np.array([0, 0, 1, 1])
    assert abs(roc_auc(y, np.array([0.0, 0.1, 0.8, 0.9])) - 1.0) < 1e-12
    assert abs(roc_auc(y, np.array([0.9, 0.8, 0.1, 0.0])) - 0.0) < 1e-12
    assert abs(roc_auc(y, np.array([1.0, 1.0, 1.0, 1.0])) - 0.5) < 1e-12
    assert abs(average_precision(y, np.array([0.0, 0.1, 0.8, 0.9])) - 1.0) < 1e-12
    D = np.array([
        [0.0, 0.1, 0.2, 0.9],
        [0.1, 0.0, 0.3, 0.8],
        [0.2, 0.3, 0.0, 0.4],
        [0.9, 0.8, 0.4, 0.0],
    ])
    ids = np.arange(4)
    scores, _calls = sequence_or_set_locked(D, y, ids, k=1)
    y2 = y.copy()
    y2[0] = 1 - y2[0]
    scores2, _ = sequence_or_set_locked(D, y2, ids, k=1)
    if abs(scores[0] - scores2[0]) > 1e-12:
        raise SystemExit("leakage self-test failed: locked kNN score depends on its own label")
    X = np.array([
        [0.0, 0.0],
        [0.1, -0.2],
        [5.0, 5.1],
        [5.2, 4.8],
        [0.2, 0.1],
        [4.7, 5.3],
    ], dtype=float)
    yy = np.array([0, 0, 1, 1, 0, 1])
    ps, pc, _u = phys_nested(X, yy, np.arange(6), (3,))
    yy2 = yy.copy()
    yy2[2] = 1 - yy2[2]
    ps2, _, _ = phys_nested(X, yy2, np.arange(6), (3,))
    if abs(ps[2] - ps2[2]) > 1e-9:
        raise SystemExit("leakage self-test failed: physicochem score depends on its own label")
    rng = np.random.default_rng(0)
    Xm = rng.normal(size=(12, 4))
    ym = (Xm[:, 0] + rng.normal(scale=0.5, size=12) > 0).astype(int)
    if ym.min() == ym.max():
        ym[0] = 1 - ym[0]
    (ms, _, _), _locked = manifold_family(Xm, ym, np.arange(12), (3,), label="selftest")
    ym2 = ym.copy()
    ym2[0] = 1 - ym2[0]
    (ms2, _, _), _locked2 = manifold_family(Xm, ym2, np.arange(12), (3,), label="selftest-flip")
    if abs(ms[0] - ms2[0]) > 1e-9:
        raise SystemExit("leakage self-test failed: manifold score depends on its own label")
    cap = symmetric_rater_ceiling(15, 90)
    if abs(cap["discord_rate"] - 15 / 90) > 1e-12:
        raise SystemExit("ceiling arithmetic failed")
    if not (0.90 < cap["acc_ceiling_sym"] < 0.92):
        raise SystemExit("unexpected symmetric ceiling on the 15/90 design example")
    aligner = make_aligner()
    if alignment_distance("ACDEFG", "ACDEFG", aligner) != 0.0:
        raise SystemExit("identical sequences must have alignment distance 0")
    log("self-tests passed")


def load_claude():
    base = pd.read_csv(ROOT / "data/experimental/claude_il7ra/il7ra_90.csv")
    summary = pd.read_csv(
        ROOT / "data/experimental/claude_il7ra/full_release/data/tables/design_summary.csv"
    )
    summary = summary.loc[summary["target"].astype(str).eq("IL-7Ra")].copy()
    if len(base) != 90 or len(summary) != 90:
        raise SystemExit(f"expected 90 IL-7Ra rows, got base={len(base)} summary={len(summary)}")
    if base["full_name"].duplicated().any() or summary["full_name"].duplicated().any():
        raise SystemExit("duplicate Claude full_name")
    keep = ["full_name", *IPSAE10]
    base_clean = base.drop(columns=[c for c in IPSAE10 if c in base.columns])
    merged = base_clean.merge(summary[keep], on="full_name", how="inner", validate="one_to_one")
    if len(merged) != 90:
        raise SystemExit(f"Claude ipSAE merge kept {len(merged)} rows")
    if merged[IPSAE10].isna().any().any():
        raise SystemExit("Claude ipSAE panel has missing values; imputation is not allowed")
    # Identity check without printing sequences.
    left = base.set_index("full_name")["sequence"].map(sha256_seq)
    right = summary.set_index("full_name")["sequence"].map(sha256_seq)
    if not left.sort_index().equals(right.sort_index()):
        raise SystemExit("Claude-90 sequence hash mismatch against design_summary")
    merged = merged.sort_values("full_name").reset_index(drop=True)
    seqs = [norm_seq(s) for s in merged["sequence"].tolist()]
    y = merged["binder_final"].astype(bool).astype(int).to_numpy()
    epitopes = [parse_epitope(s) for s in merged["epitope_residues"].tolist()]
    parsed_n = np.array([len(s) for s in epitopes], dtype=int)
    given_n = merged["epitope_n_residues"].to_numpy(dtype=int)
    n_mismatch = int(np.sum(parsed_n != given_n))
    generators = merged["generator"].astype(str).to_numpy()
    ids = merged["full_name"].astype(str).to_numpy()
    id_codes = np.arange(len(merged))
    X_struct = merged[IPSAE10].to_numpy(dtype=float)
    min4 = merged[MIN4_CLAUDE].min(axis=1).to_numpy(dtype=float)
    mean10 = merged[IPSAE10].mean(axis=1).to_numpy(dtype=float)
    epitope_n = given_n.astype(float)
    meta = {
        "n_epitope_parse_mismatch": n_mismatch,
        "binder_final_true": int(y.sum()),
        "binder_final_false": int((1 - y).sum()),
        "vendor_counts": merged["vendor_agreement"].value_counts().to_dict(),
        "generator_counts": merged["generator"].value_counts().to_dict(),
        "adaptyv_not_expressed": int((merged["adaptyv_binding"] == "not_expressed").sum()),
    }
    labels = merged[
        ["full_name", "generator", "adaptyv_binding", "twist_binding", "vendor_agreement", "binder_final"]
    ].copy()
    return {
        "ids": ids,
        "id_codes": id_codes,
        "seqs": seqs,
        "y": y,
        "generators": generators,
        "epitopes": epitopes,
        "X_struct": X_struct,
        "min4": min4,
        "mean10": mean10,
        "epitope_n": epitope_n,
        "labels": labels,
        "meta": meta,
        "hashes": [sha256_seq(s) for s in seqs],
    }


def load_blind():
    gt = pd.read_csv(ROOT / "data/benchmark/blind_42_ground_truth.csv")
    scores = pd.read_csv(ROOT / "runs/blind_42/blind_scores_full.csv")
    chai = pd.read_csv(ROOT / "runs/chai1_blind42/chai1_summary.csv")
    fp = pd.read_csv(ROOT / "runs/peak_valley_analysis/contact_fingerprint_193.csv")
    if len(gt) != 42 or gt["design_id"].nunique() != 42:
        raise SystemExit("Blind-42 ground truth is not 42 unique designs")
    chai = chai.loc[chai["status"].eq("ok"), ["design_id", "chai1_iptm"]]
    use_cols = ["design_id", "esmfold2_ipsae_max", "protenix_ipsae_max", "boltz2_ipsae_max",
                "esmfold2_iptm", "protenix_iptm", "boltz2_iptm"]
    m = gt.merge(scores[use_cols], on="design_id", how="left", validate="one_to_one")
    m = m.merge(chai, on="design_id", how="left", validate="one_to_one")
    fp_cols = [c for c in fp.columns if c != "design_id"]
    m = m.merge(fp, on="design_id", how="left", validate="one_to_one")
    if m[BLIND_STRUCT].isna().any().any() or m[fp_cols].isna().any().any():
        raise SystemExit("Blind-42 structural panel or contact fingerprint is incomplete")
    # Sequence identity against the score table, hash only.
    h_gt = gt.set_index("design_id")["sequence"].map(sha256_seq)
    h_sc = scores.set_index("design_id")["sequence"].map(sha256_seq)
    if not h_gt.sort_index().equals(h_sc.reindex(h_gt.index).sort_index()):
        raise SystemExit("Blind-42 sequence hash mismatch against blind_scores_full")
    m = m.sort_values("design_id").reset_index(drop=True)
    seqs = [norm_seq(s) for s in m["sequence"].tolist()]
    binary = m["adaptyv_binder"].isin(["strong", "none"]).to_numpy()
    y_map = {"strong": 1, "none": 0}
    return {
        "frame": m,
        "seqs_all": seqs,
        "hashes_all": [sha256_seq(s) for s in seqs],
        "binary_mask": binary,
        "fp_cols": fp_cols,
        "y_map": y_map,
    }


def load_our51():
    manifest = pd.read_csv(ROOT / "runs/portfolio_nov30/manifest_51.tsv", sep="\t")
    master = pd.read_csv(
        ROOT / "runs/leaderboard_v4_readonly/master_joined_v4.csv",
        usecols=["design_id", "sequence", "length", "v4_min4_with_chai"],
    )
    if len(manifest) != 51 or manifest["cluster_id"].nunique() != 51:
        raise SystemExit("manifest_51 is not 51 unique clusters")
    if manifest["design_id"].duplicated().any():
        raise SystemExit("duplicate design_id in manifest_51")
    merged = manifest.merge(master, on="design_id", how="left", validate="one_to_one", suffixes=("", "_master"))
    if merged["sequence"].isna().any():
        raise SystemExit("a manifest design is missing from master_joined_v4")
    if not np.allclose(
        merged["v4_min4_with_chai"].to_numpy(dtype=float),
        merged["v4_min4_with_chai_master"].to_numpy(dtype=float),
        equal_nan=True,
    ):
        raise SystemExit("manifest min4 does not match master_joined_v4")
    seqs = [norm_seq(s) for s in merged["sequence"].tolist()]
    lengths = np.array([len(s) for s in seqs], dtype=int)
    if not np.array_equal(lengths, merged["length"].to_numpy(dtype=int)):
        raise SystemExit("manifest length does not match sequence length")
    order = np.argsort(merged["rank"].to_numpy(), kind="mergesort")
    top20_ids = set(merged.iloc[order[:20]]["design_id"].tolist())
    merged["is_top20"] = merged["design_id"].isin(top20_ids).astype(int)
    return {
        "frame": merged,
        "seqs": seqs,
        "hashes": [sha256_seq(s) for s in seqs],
        "min4": merged["v4_min4_with_chai"].to_numpy(dtype=float),
    }


def overlap_count(a: list[str], b: list[str]) -> int:
    return len(set(a) & set(b))


def evaluate_suite(dataset, stratum, y, id_codes, bundles, notes_prefix, test="A"):
    rows = []
    for method, s, calls, k_used, note in bundles:
        rows.append(pack_method_row(
            test, dataset, stratum, method, y, s, calls, id_codes, k_used,
            notes=f"{notes_prefix} {note}".strip(),
        ))
    return rows


def build_distance_bundles(name, y, id_codes, seq_D, phys_X, struct_X, set_D, min4, mean10, epitope_n, do_manifold: bool):
    """Return list of (method, scores, calls, k_used, note)."""
    n = len(y)
    ks = k_grid(n)
    k_lock = locked_k(n)
    bundles = []
    log(f"{name}: sequence kNN n={n} locked_k={k_lock} grid={ks}")
    s, c = sequence_or_set_locked(seq_D, y, id_codes, k_lock)
    bundles.append((f"seq_knn_k{k_lock}", s, c, np.full(n, k_lock), f"pre-specified k={k_lock}"))
    s, c, used = sequence_or_set_nested(seq_D, y, id_codes, ks)
    bundles.append(("seq_knn_nested", s, c, used, f"nested k in {ks}"))
    log(f"{name}: physicochem kNN")
    s, c, used = phys_locked(phys_X, y, id_codes, k_lock)
    bundles.append((f"phys_knn_k{k_lock}", s, c, np.full(n, k_lock), f"pre-specified k={k_lock}"))
    s, c, used = phys_nested(phys_X, y, id_codes, ks)
    bundles.append(("phys_knn_nested", s, c, used, f"nested k in {ks}"))
    log(f"{name}: label-free scalar scores")
    bundles.append(("min4", min4, nested_threshold_calls(min4, y), None, "label-free; higher pre-registered as peak"))
    if mean10 is not None:
        bundles.append(("mean10", mean10, nested_threshold_calls(mean10, y), None, "label-free mean of 10 ipSAE columns"))
    bundles.append(("epitope_size", epitope_n, nested_threshold_calls(epitope_n, y), None, "label-free; higher pre-registered as peak"))
    log(f"{name}: epitope-set kNN")
    s, c = sequence_or_set_locked(set_D, y, id_codes, k_lock)
    bundles.append((f"epitope_set_knn_k{k_lock}", s, c, np.full(n, k_lock), f"pre-specified k={k_lock}"))
    s, c, used = sequence_or_set_nested(set_D, y, id_codes, ks)
    bundles.append(("epitope_set_knn_nested", s, c, used, f"nested k in {ks}"))
    if do_manifold:
        log(f"{name}: PCA-spectral manifold, nested and locked k from one fit family")
        (s, c, used), locked = manifold_family(struct_X, y, id_codes, ks, label=name)
        bundles.append(("pca_umap_spectral_nested", s, c, used, "PCA + UMAP fuzzy spectral layout; nested k"))
        s2, c2, used2 = locked[k_lock]
        bundles.append((
            f"pca_umap_spectral_k{k_lock}", s2, c2, used2,
            f"PCA + spectral layout; pre-specified k={k_lock}; same embeddings as the nested pass",
        ))
    return bundles


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(length=3.0, width=0.6, pad=2)


def panel_title(ax, letter, text):
    ax.set_title("")
    y = 8
    if letter:
        ax.annotate(
            letter, xy=(0, 1), xycoords="axes fraction",
            xytext=(0, y), textcoords="offset points",
            fontsize=15, fontweight="bold", va="bottom", ha="left",
            annotation_clip=False,
        )
        ax.annotate(
            text, xy=(0, 1), xycoords="axes fraction",
            xytext=(22, y), textcoords="offset points",
            fontsize=12, va="bottom", ha="left", annotation_clip=False,
        )
    else:
        ax.annotate(
            text, xy=(0, 1), xycoords="axes fraction",
            xytext=(0, y), textcoords="offset points",
            fontsize=12, va="bottom", ha="left", annotation_clip=False,
        )


def draw_figure(summary_rows, proj, zone_ref) -> None:
    plt.rcParams.update({
        "font.family": "Liberation Sans",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
        "figure.constrained_layout.use": False,
    })
    c_claude = "#0072B2"
    c_blind = "#E69F00"
    c_peak = "#0072B2"
    c_trans = "#E69F00"
    c_valley = "#D55E00"
    c_conflict = "#CC79A7"
    c_ood = "#7F7F7F"
    zone_color = {
        "peak": c_peak,
        "transition": c_trans,
        "valley": c_valley,
        "conflict": c_conflict,
        "ood": c_ood,
    }

    fig = plt.figure(figsize=(14, 10))
    fig.subplots_adjust(left=0.11, right=0.975, top=0.925, bottom=0.13, hspace=0.62, wspace=0.36)
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.36)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[0, 1])
    inner = gs[1, 0].subgridspec(1, 2, width_ratios=[0.92, 1.35], wspace=0.78)
    axC1 = fig.add_subplot(inner[0, 0])
    axC2 = fig.add_subplot(inner[0, 1])
    axD = fig.add_subplot(gs[1, 1])

    methods = [
        ("seq_knn_nested", "Sequence kNN"),
        ("phys_knn_nested", "Physicochem kNN"),
        ("min4", "min4"),
        ("mean10", "mean10"),
        ("pca_umap_spectral_nested", "PCA–spectral"),
        ("epitope_set_knn_nested", "Epitope set kNN"),
        ("epitope_size", "Epitope size"),
    ]
    by_key = {(r["test"], r["dataset"], r["stratum"], r["method"]): r for r in summary_rows}

    def auc_of(dataset, method):
        row = by_key.get(("A", dataset, "all", method))
        if row is None:
            return np.nan, np.nan, np.nan
        def f(key):
            v = row[key]
            return np.nan if v == "NA" else float(v)
        return f("roc_auc"), f("auc_ci95_lo"), f("auc_ci95_hi")

    ypos = np.arange(len(methods))[::-1]
    for shift, dataset, color, label in (
        (-0.16, "claude90", c_claude, "Claude-90"),
        (0.16, "blind42_strong_vs_none", c_blind, "Blind-42"),
    ):
        vals, los, his = [], [], []
        for method, _lab in methods:
            a, lo, hi = auc_of(dataset, method)
            vals.append(a)
            los.append(lo)
            his.append(hi)
        vals = np.asarray(vals, float)
        y = ypos + shift
        finite = np.isfinite(vals)
        axA.barh(y[finite], vals[finite], height=0.30, color=color, label=label, zorder=2)
        for yi, a, lo, hi in zip(y, vals, los, his):
            if np.isfinite(a) and np.isfinite(lo) and np.isfinite(hi):
                axA.plot([lo, hi], [yi, yi], color="0.15", lw=0.6, zorder=3, solid_capstyle="butt")
            elif not np.isfinite(a):
                axA.plot(0.03, yi, marker="x", color="0.45", ms=3.5, zorder=3)
    axA.axvline(0.5, color="0.65", lw=0.6, zorder=1)
    axA.set_yticks(ypos)
    axA.set_yticklabels([lab for _m, lab in methods])
    axA.set_xlabel("Nested LOO ROC-AUC")
    axA.set_xlim(0.0, 1.05)
    axA.set_ylim(-0.55, len(methods) - 0.45)
    axA.legend(
        frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.02),
        ncol=2, borderaxespad=0.0, handlelength=1.2, columnspacing=1.0,
    )
    style_axes(axA)
    panel_title(axA, "A", "Representation")

    # Panel B: within-generator nested AUCs.
    gen_order = [
        ("PXDesign", "PXDesign"),
        ("BoltzGen", "BoltzGen"),
        ("RFdiffusion3", "RFdiffusion3"),
        ("FreeBindCraft (BindCraft)", "BindCraft"),
        ("Proteina-Complexa", "Proteina"),
    ]
    yb = np.arange(len(gen_order))[::-1]
    for method, color, marker, dx in (
        ("min4", "#009E73", "o", -0.12),
        ("seq_knn_nested", c_claude, "s", 0.12),
    ):
        xs, xlo, xhi, ys = [], [], [], []
        for gi, (stratum, _lab) in enumerate(gen_order):
            row = by_key.get(("B", "claude90", stratum, method))
            if row is None:
                continue
            def f(key, row=row):
                v = row[key]
                return np.nan if v == "NA" else float(v)
            xs.append(f("roc_auc"))
            xlo.append(f("auc_ci95_lo"))
            xhi.append(f("auc_ci95_hi"))
            ys.append(yb[gi] + dx)
        xs = np.asarray(xs, float)
        axB.scatter(xs, ys, s=36, color=color, marker=marker, zorder=3, label={
            "min4": "min4, refit",
            "seq_knn_nested": "seq kNN, refit",
        }[method])
        for x, lo, hi, yi in zip(xs, xlo, xhi, ys):
            if np.isfinite(lo) and np.isfinite(hi):
                axB.plot([lo, hi], [yi, yi], color=color, lw=0.7, zorder=2)
    pooled_min4 = auc_of("claude90", "min4")[0]
    pooled_seq = auc_of("claude90", "seq_knn_nested")[0]
    if np.isfinite(pooled_min4):
        axB.axvline(pooled_min4, color="#009E73", lw=0.8, ls="--", label="pooled min4")
    if np.isfinite(pooled_seq):
        axB.axvline(pooled_seq, color=c_claude, lw=0.8, ls=":", label="pooled seq kNN")
    ylabels = []
    for stratum, lab in gen_order:
        row = by_key.get(("B", "claude90", stratum, "min4"))
        if row is None:
            ylabels.append(lab)
        else:
            ylabels.append(f"{lab}  {row['n_pos']}/{row['n']}")
    axB.set_yticks(yb)
    axB.set_yticklabels(ylabels)
    axB.set_xlabel("ROC-AUC inside the generator", labelpad=3)
    axB.set_xlim(0.0, 1.05)
    axB.legend(
        frameon=False, loc="upper center", bbox_to_anchor=(0.50, -0.24),
        ncol=2, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.0,
    )
    style_axes(axB)
    panel_title(axB, "B", "Generator")

    # Panel C heatmap from the vendor row notes / dedicated fields.
    vend = by_key.get(("C", "claude90", "all", "adaptyv_vs_twist"))
    mat = np.array([
        [float(vend["n_both_pos"]), float(vend["n_a_only"])],
        [float(vend["n_b_only"]), float(vend["n_both_neg"])],
    ], dtype=float)
    axC1.imshow(mat, cmap="Blues", vmin=0, vmax=max(40, mat.max()), aspect="equal")
    for i in range(2):
        for j in range(2):
            val = int(mat[i, j])
            color = "white" if val >= 24 else "black"
            axC1.text(j, i, str(val), ha="center", va="center", color=color, fontsize=12)
    axC1.set_xticks([0, 1])
    axC1.set_yticks([0, 1])
    axC1.set_xticklabels(["Twist binder", "Twist not"], fontsize=9)
    axC1.set_yticklabels(["Adaptyv binder", "Adaptyv not"], fontsize=9)
    axC1.tick_params(length=0, pad=3)
    for sp in axC1.spines.values():
        sp.set_visible(False)
    panel_title(axC1, "C", "Vendor calls")

    # Best hard accuracy among pre-specified Claude-90 test A methods.
    cand = []
    for r in summary_rows:
        if r["test"] == "A" and r["dataset"] == "claude90" and r["stratum"] == "all":
            if r["hard_accuracy"] != "NA":
                cand.append((float(r["hard_accuracy"]), r["method"]))
    best_acc, best_name = max(cand) if cand else (np.nan, "none")
    short = {
        "seq_knn_nested": "seq kNN",
        "phys_knn_nested": "phys kNN",
        "min4": "min4",
        "mean10": "mean10",
        "pca_umap_spectral_nested": "spectral",
        "epitope_set_knn_nested": "epitope",
        "epitope_size": "epitope n",
        "seq_knn_k5": "seq k=5",
        "phys_knn_k5": "phys k=5",
        "epitope_set_knn_k5": "epi k=5",
        "pca_umap_spectral_k5": "spec k=5",
    }.get(best_name, best_name)
    majority = float(vend["n_pos"]) / float(vend["n"]) if False else None
    # binder_final majority is stored in notes via headline; use claude min4 n_pos/n from test A.
    claude_all = by_key[("A", "claude90", "all", "min4")]
    majority = max(int(claude_all["n_pos"]), int(claude_all["n_neg"])) / int(claude_all["n"])
    agree = 1.0 - float(vend["discord_rate"])
    ceiling = float(vend["acc_ceiling_sym"])
    bar_vals = [majority, best_acc, agree, ceiling]
    bar_labs = [
        "Majority class",
        f"Best hard call ({short})",
        "Vendor agreement",
        "Latent-state ceiling",
    ]
    y2 = np.arange(len(bar_vals))[::-1]
    colors_b = ["#56B4E9", "#0072B2", "#009E73", "#D55E00"]
    axC2.barh(y2, bar_vals, color=colors_b, height=0.62)
    for yi, v in zip(y2, bar_vals):
        axC2.text(min(v + 0.02, 1.08), yi, f"{v:.3f}", va="center", ha="left", fontsize=9, color="0.1")
    axC2.set_yticks(y2)
    axC2.set_yticklabels(bar_labs)
    axC2.set_xlim(0, 1.28)
    axC2.set_xlabel("Proportion of Claude-90")
    style_axes(axC2)
    panel_title(axC2, "", "Noise ceiling")

    # Panel D
    p = proj
    x = p["blind_combined"].to_numpy(dtype=float)
    y = p["claude_combined"].to_numpy(dtype=float)
    zones = p["consensus_zone"].tolist()
    top = p["is_top20"].to_numpy(dtype=int)
    bx0, bx1 = zone_ref["blind"]["p25"], zone_ref["blind"]["p75"]
    by0, by1 = zone_ref["claude"]["p25"], zone_ref["claude"]["p75"]
    lo = float(min(x.min(), y.min(), bx0, by0))
    hi = float(max(x.max(), y.max(), bx1, by1))
    pad = 0.08 * (hi - lo if hi > lo else 1.0)
    lim = (lo - pad, hi + pad)
    axD.plot(lim, lim, color="0.85", lw=0.6, zorder=0)
    axD.axvline(bx0, color="0.35", lw=0.5, ls="--", zorder=1)
    axD.axvline(bx1, color="0.35", lw=0.5, ls="--", zorder=1)
    axD.axhline(by0, color="0.35", lw=0.5, ls=":", zorder=1)
    axD.axhline(by1, color="0.35", lw=0.5, ls=":", zorder=1)
    handles = []
    labels = []
    for zone in ["peak", "transition", "valley", "conflict", "ood"]:
        sel = np.array([z == zone and t == 0 for z, t in zip(zones, top)])
        if sel.any():
            axD.scatter(
                x[sel], y[sel], s=42, c=zone_color[zone], marker="o",
                linewidths=0, zorder=3, label=None,
            )
        sel_t = np.array([z == zone and t == 1 for z, t in zip(zones, top)])
        if sel_t.any():
            axD.scatter(
                x[sel_t], y[sel_t], s=78, facecolors=zone_color[zone],
                edgecolors="black", linewidths=0.7, marker="o", zorder=4,
            )
        n_z = int(sum(z == zone for z in zones))
        if n_z:
            handles.append(plt.Line2D(
                [0], [0], marker="o", color="none", markerfacecolor=zone_color[zone],
                markeredgecolor="none", markersize=5,
            ))
            labels.append(f"{zone} ({n_z})")
    handles.append(plt.Line2D(
        [0], [0], marker="o", color="none", markerfacecolor="white",
        markeredgecolor="black", markersize=5.5,
    ))
    labels.append(f"top 20 ({int(top.sum())})")
    axD.legend(
        handles, labels, frameon=False, loc="upper center",
        bbox_to_anchor=(0.5, -0.18), ncol=4, columnspacing=0.9, handletextpad=0.35,
        borderaxespad=0.0,
    )
    axD.set_xlim(*lim)
    axD.set_ylim(*lim)
    axD.set_xlabel("Blind-42 k=5 hit rate")
    axD.set_ylabel("Claude-90 k=5 hit rate")
    style_axes(axD)
    panel_title(axD, "D", "51 clusters")

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for ax in fig.axes:
        for text in list(ax.texts) + list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
            label = text.get_text().replace("\n", " ").strip()
            if label:
                boxes.append((label[:48], text.get_window_extent(renderer).expanded(0.5, 0.5)))
        for lab in (ax.xaxis.label, ax.yaxis.label):
            label = lab.get_text().strip()
            if label:
                boxes.append((label[:48], lab.get_window_extent(renderer).expanded(0.5, 0.5)))
        legend = ax.get_legend()
        if legend is not None:
            boxes.append((f"legend {legend.get_texts()[0].get_text()[:24]}", legend.get_window_extent(renderer)))
    overlaps = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                overlaps.append(f"{boxes[i][0]} || {boxes[j][0]}")
    if overlaps:
        raise SystemExit("text overlap:\n" + "\n".join(overlaps))
    fig.savefig(FIG_PNG, dpi=300, facecolor="white")
    fig.savefig(FIG_PDF, facecolor="white")
    plt.close(fig)
    log(f"wrote {FIG_PNG}")
    log(f"wrote {FIG_PDF}")
    return best_name, best_acc


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    run_self_tests()
    log("loading tables")
    claude = load_claude()
    blind_all = load_blind()
    ours = load_our51()
    aligner = make_aligner()

    n_overlap_cb = overlap_count(claude["hashes"], blind_all["hashes_all"])
    n_overlap_ours_c = overlap_count(ours["hashes"], claude["hashes"])
    n_overlap_ours_b = overlap_count(ours["hashes"], blind_all["hashes_all"])
    log(f"hash overlap Claude∩Blind-42={n_overlap_cb} ours∩Claude={n_overlap_ours_c} ours∩Blind-42={n_overlap_ours_b}")

    log("Claude pairwise alignment")
    seq_D = pairwise_alignment_distance(claude["seqs"], aligner, "claude")
    phys_X = np.vstack([physchem_row(s) for s in claude["seqs"]])
    epi_D = jaccard_distance_sets(claude["epitopes"])
    y = claude["y"]
    ids = claude["id_codes"]

    bundles = build_distance_bundles(
        "claude90", y, ids, seq_D, phys_X, claude["X_struct"], epi_D,
        claude["min4"], claude["mean10"], claude["epitope_n"], do_manifold=True,
    )
    rows = evaluate_suite(
        "claude90", "all", y, ids, bundles,
        notes_prefix="endpoint=binder_final.",
        test="A",
    )
    bundle_map = {b[0]: b for b in bundles}

    # Consensus cohort, refit inside the cohort.
    lab = claude["labels"]
    expressed_negative = (lab["adaptyv_binding"].eq("non_binder") & lab["twist_binding"].eq("non_binder")).to_numpy()
    both = lab["vendor_agreement"].eq("both_bind").to_numpy()
    consensus_mask = both | expressed_negative
    log(f"consensus cohort n={int(consensus_mask.sum())} pos={int(both.sum())} neg={int(expressed_negative.sum())}")
    idx_c = np.flatnonzero(consensus_mask)
    y_c = np.where(both[idx_c], 1, 0).astype(int)
    # both is positive; expressed_negative is the only other selected class.
    bundles_c = build_distance_bundles(
        "claude_consensus", y_c, ids[idx_c],
        seq_D[np.ix_(idx_c, idx_c)], phys_X[idx_c], claude["X_struct"][idx_c],
        epi_D[np.ix_(idx_c, idx_c)],
        claude["min4"][idx_c], claude["mean10"][idx_c], claude["epitope_n"][idx_c],
        do_manifold=True,
    )
    rows.extend(evaluate_suite(
        "claude90_vendor_consensus", "all", y_c, ids[idx_c], bundles_c,
        notes_prefix="positives=both_bind; negatives=Adaptyv non_binder AND Twist non_binder; not_expressed excluded.",
        test="A",
    ))

    # Blind-42 strong vs none.
    bmask = blind_all["binary_mask"]
    bf = blind_all["frame"].loc[bmask].reset_index(drop=True)
    b_seqs = [norm_seq(s) for s in bf["sequence"].tolist()]
    b_y = bf["adaptyv_binder"].map(blind_all["y_map"]).to_numpy(dtype=int)
    b_ids = np.arange(len(bf))
    log("Blind-42 pairwise alignment")
    b_seq_D = pairwise_alignment_distance(b_seqs, aligner, "blind")
    b_phys = np.vstack([physchem_row(s) for s in b_seqs])
    b_struct = bf[BLIND_STRUCT].to_numpy(dtype=float)
    b_min4 = np.min(np.column_stack([
        bf["esmfold2_ipsae_max"].to_numpy(float),
        bf["protenix_ipsae_max"].to_numpy(float),
        bf["boltz2_ipsae_max"].to_numpy(float),
        bf["chai1_iptm"].to_numpy(float),
    ]), axis=1)
    b_epi = jaccard_distance_binary(bf[blind_all["fp_cols"]].to_numpy(dtype=float))
    b_epitope_n = bf[blind_all["fp_cols"]].sum(axis=1).to_numpy(dtype=float)
    b_bundles = build_distance_bundles(
        "blind42", b_y, b_ids, b_seq_D, b_phys, b_struct, b_epi,
        b_min4, None, b_epitope_n, do_manifold=True,
    )
    rows.extend(evaluate_suite(
        "blind42_strong_vs_none", "all", b_y, b_ids, b_bundles,
        notes_prefix="endpoint=strong vs none; weak excluded. min4 uses Chai-1 ipTM as the fourth score. mean10 unavailable.",
        test="A",
    ))
    rows.append(blank_row(
        test="A", dataset="blind42_strong_vs_none", stratum="all", method="mean10",
        n=int(len(b_y)), n_pos=int(b_y.sum()), n_neg=int((1 - b_y).sum()),
        notes="not computed: Blind-42 does not have the ten-model ipSAE panel used for Claude mean10.",
    ))

    # Test B generator strata on Claude, refit inside the generator.
    log("generator strata")
    same_seq = same_generator_fraction(seq_D, claude["generators"], ids, k=5)
    Dphys = loo_scaled_distance(phys_X)
    same_phys = same_generator_fraction(Dphys, claude["generators"], ids, k=5)
    rows.append(blank_row(
        test="B", dataset="claude90", stratum="all", method="same_generator_neighbor_k5",
        n=90, n_pos=int(y.sum()), n_neg=int((1 - y).sum()),
        notes=f"mean fraction of k=5 neighbours from the same generator. sequence={same_seq:.6f}; physicochem={same_phys:.6f}.",
        roc_auc=same_seq,
    ))
    wanted = [
        "PXDesign", "BoltzGen", "RFdiffusion3",
        "FreeBindCraft (BindCraft)", "Proteina-Complexa",
    ]
    for gen in wanted:
        mask = claude["generators"] == gen
        idx = np.flatnonzero(mask)
        yg = y[idx]
        if len(np.unique(yg)) < 2:
            rows.append(blank_row(
                test="B", dataset="claude90", stratum=gen, method="min4",
                n=int(len(idx)), n_pos=int(yg.sum()), n_neg=int(len(idx) - yg.sum()),
                notes="AUC undefined: one class only.",
            ))
            continue
        log(f"generator {gen} n={len(idx)}")
        gb = build_distance_bundles(
            f"gen-{gen}", yg, ids[idx],
            seq_D[np.ix_(idx, idx)], phys_X[idx], claude["X_struct"][idx],
            epi_D[np.ix_(idx, idx)],
            claude["min4"][idx], claude["mean10"][idx], claude["epitope_n"][idx],
            do_manifold=True,
        )
        # Keep the nested / label-free rows, not every locked twin, plus min4.
        keep = {
            "seq_knn_nested", "phys_knn_nested", "min4", "mean10",
            "pca_umap_spectral_nested", "epitope_set_knn_nested", "epitope_size",
        }
        gb_keep = [b for b in gb if b[0] in keep]
        note = (
            f"refit inside generator only. base_rate={int(yg.sum())}/{len(yg)}. "
            f"min4_median={float(np.median(claude['min4'][idx])):.4f}."
        )
        rows.extend(evaluate_suite("claude90", gen, yg, ids[idx], gb_keep, notes_prefix=note, test="B"))
        # Pooled nested scores sliced into the generator (neighbourhood may leave the generator).
        for method in ("seq_knn_nested", "phys_knn_nested", "pca_umap_spectral_nested"):
            s_full, c_full, _k_used, _note = bundle_map[method][1], bundle_map[method][2], bundle_map[method][3], bundle_map[method][4]
            rows.append(pack_method_row(
                "B", "claude90", gen, f"{method}_pooled_sliced",
                yg, s_full[idx], c_full[idx], ids[idx], None,
                notes="same full-cohort nested scores, metrics recomputed inside the generator. No refit.",
            ))

    # Combined BindCraft + Proteina, refit, as the paired small-generator check.
    pair_name = "BindCraft_plus_Proteina"
    pair_mask = np.isin(claude["generators"], ["FreeBindCraft (BindCraft)", "Proteina-Complexa"])
    idx = np.flatnonzero(pair_mask)
    yg = y[idx]
    log(f"generator pair n={len(idx)}")
    gb = build_distance_bundles(
        "gen-pair", yg, ids[idx],
        seq_D[np.ix_(idx, idx)], phys_X[idx], claude["X_struct"][idx],
        epi_D[np.ix_(idx, idx)],
        claude["min4"][idx], claude["mean10"][idx], claude["epitope_n"][idx],
        do_manifold=True,
    )
    keep = {"seq_knn_nested", "min4", "mean10", "pca_umap_spectral_nested"}
    rows.extend(evaluate_suite(
        "claude90", pair_name, yg, ids[idx], [b for b in gb if b[0] in keep],
        notes_prefix=f"pooled small generators. base_rate={int(yg.sum())}/{len(yg)}.",
        test="B",
    ))

    # Test C. Vendor table and external overlaps.
    log("test C overlaps")
    a_bind = lab["adaptyv_binding"].eq("binder").to_numpy()
    t_bind = lab["twist_binding"].eq("binder").to_numpy()
    n_both_pos = int(np.sum(a_bind & t_bind))
    n_both_neg = int(np.sum(~a_bind & ~t_bind))
    n_a_only = int(np.sum(a_bind & ~t_bind))
    n_b_only = int(np.sum(~a_bind & t_bind))
    n_discord = n_a_only + n_b_only
    cap = symmetric_rater_ceiling(n_discord, 90)
    cap89 = symmetric_rater_ceiling(n_discord, 89)
    # binder_final on the discordant slice.
    disc = a_bind != t_bind
    n_disc_final_pos = int(np.sum(disc & (y == 1)))
    rows.append(blank_row(
        test="C", dataset="claude90", stratum="all", method="adaptyv_vs_twist",
        n=90, n_pos=int(y.sum()), n_neg=int((1 - y).sum()),
        n_both_pos=n_both_pos, n_both_neg=n_both_neg,
        n_a_only=n_a_only, n_b_only=n_b_only, n_discord=n_discord,
        discord_rate=cap["discord_rate"],
        acc_ceiling_sym=cap["acc_ceiling_sym"],
        bayes_error=cap["bayes_error"],
        acc_ceiling_reads=cap["acc_ceiling_reads"],
        notes=(
            f"Adaptyv not-binder includes non_binder and {claude['meta']['adaptyv_not_expressed']} not_expressed. "
            f"discordant binder_final positive {n_disc_final_pos}/{n_discord}. "
            f"expressed-only n=89 ceiling_sym={cap89['acc_ceiling_sym']:.6f} bayes_error={cap89['bayes_error']:.6f}."
        ),
    ))

    over = pd.read_csv(ROOT / "data/experimental/overath_2025/il7ra_171.csv")
    if over["SeqB"].map(lambda s: len(norm_seq(s))).nunique() != 1:
        raise SystemExit("Overath SeqB is not a single target length")
    over_map = {sha256_seq(s): int(lab_) for s, lab_ in zip(over["SeqA"], over["labels"])}
    pb = pd.read_csv(ROOT / "data/experimental/proteinbase/il7r_96.csv")
    pb_map = {sha256_seq(s): bool(flag) for s, flag in zip(pb["sequence"], pb["any_binder"])}

    def paired_conflict(frame_hashes, frame_labels, other_map, positive_values, negative_values):
        both_pos = both_neg = a_only = b_only = 0
        weak_pos = weak_neg = 0
        for h, lab_ in zip(frame_hashes, frame_labels):
            if h not in other_map:
                continue
            other = other_map[h]
            other_pos = bool(other)
            if lab_ in positive_values:
                if other_pos:
                    both_pos += 1
                else:
                    a_only += 1
            elif lab_ in negative_values:
                if other_pos:
                    b_only += 1
                else:
                    both_neg += 1
            else:
                if other_pos:
                    weak_pos += 1
                else:
                    weak_neg += 1
        return both_pos, both_neg, a_only, b_only, weak_pos, weak_neg

    blind_labels = blind_all["frame"]["adaptyv_binder"].tolist()
    bp, bn, ba, bb, wp, wn = paired_conflict(
        blind_all["hashes_all"], blind_labels, over_map, {"strong"}, {"none"},
    )
    n_pair = bp + bn + ba + bb
    cap_o = symmetric_rater_ceiling(ba + bb, n_pair) if n_pair else symmetric_rater_ceiling(1, 1)
    rows.append(blank_row(
        test="C", dataset="blind42_vs_overath", stratum="strong_vs_none",
        method="sequence_hash_join",
        n=n_pair, n_pos=bp + ba, n_neg=bn + bb,
        n_both_pos=bp, n_both_neg=bn, n_a_only=ba, n_b_only=bb, n_discord=ba + bb,
        discord_rate=cap_o["discord_rate"],
        acc_ceiling_sym=cap_o["acc_ceiling_sym"],
        bayes_error=cap_o["bayes_error"],
        acc_ceiling_reads=cap_o["acc_ceiling_reads"],
        notes=(
            f"Blind strong/none joined to Overath SeqA by SHA-256. "
            f"weak overlap positive-label {wp}, negative-label {wn}, not in the conflict denominator. "
            f"Overath n={len(over)}."
        ),
    ))
    # Any-bind (strong+weak) vs none, still reported separately.
    bp2, bn2, ba2, bb2, _, _ = paired_conflict(
        blind_all["hashes_all"], blind_labels, over_map, {"strong", "weak"}, {"none"},
    )
    n_pair2 = bp2 + bn2 + ba2 + bb2
    rows.append(blank_row(
        test="C", dataset="blind42_vs_overath", stratum="anybind_vs_none",
        method="sequence_hash_join",
        n=n_pair2, n_pos=bp2 + ba2, n_neg=bn2 + bb2,
        n_both_pos=bp2, n_both_neg=bn2, n_a_only=ba2, n_b_only=bb2, n_discord=ba2 + bb2,
        discord_rate=(ba2 + bb2) / n_pair2 if n_pair2 else "NA",
        notes="strong and weak both counted as Blind positive. Not the primary conflict rate.",
    ))
    pp, pn, pa, pb_, wp, wn = paired_conflict(
        blind_all["hashes_all"], blind_labels, pb_map, {"strong"}, {"none"},
    )
    n_pb = pp + pn + pa + pb_
    rows.append(blank_row(
        test="C", dataset="blind42_vs_proteinbase", stratum="strong_vs_none",
        method="sequence_hash_join",
        n=n_pb, n_pos=pp + pa, n_neg=pn + pb_,
        n_both_pos=pp, n_both_neg=pn, n_a_only=pa, n_b_only=pb_, n_discord=pa + pb_,
        discord_rate=(pa + pb_) / n_pb if n_pb else "NA",
        notes=(
            f"ProteinBase any_binder. weak overlap pos {wp} neg {wn}. "
            f"ProteinBase design_method counts are not an independent assay certificate; "
            f"perfect agreement is recorded and not treated as a second noise estimate."
        ),
    ))
    # Original paper label vs Adaptyv on the 27.
    orig = blind_all["frame"]["orig_binder"].astype(bool).tolist()
    adap = blind_all["frame"]["adaptyv_binder"].tolist()
    # strong should match orig True, none should match orig False, if the retest agreed.
    st_pos = st_neg = none_pos = none_neg = 0
    for o, a in zip(orig, adap):
        if a == "strong":
            st_pos += int(o)
            st_neg += int(not o)
        elif a == "none":
            none_pos += int(o)
            none_neg += int(not o)
    n_retest = st_pos + st_neg + none_pos + none_neg
    # conflict: strong but orig False, or none but orig True
    n_conf = st_neg + none_pos
    cap_r = symmetric_rater_ceiling(n_conf, n_retest)
    rows.append(blank_row(
        test="C", dataset="blind42_orig_vs_adaptyv", stratum="strong_vs_none",
        method="same_row_retest",
        n=n_retest, n_pos=st_pos + st_neg, n_neg=none_pos + none_neg,
        n_both_pos=st_pos, n_both_neg=none_neg, n_a_only=st_neg, n_b_only=none_pos,
        n_discord=n_conf,
        discord_rate=cap_r["discord_rate"],
        acc_ceiling_sym=cap_r["acc_ceiling_sym"],
        bayes_error=cap_r["bayes_error"],
        acc_ceiling_reads=cap_r["acc_ceiling_reads"],
        notes="orig_binder vs Adaptyv strong/none on the same  design rows. weak excluded. n_a_only = strong with orig False; n_b_only = none with orig True.",
    ))

    # Test D is the enrichment / pruning block already stored on every A/B row.
    # Add an explicit index row pointing at the Claude locked and nested families.
    for r in list(rows):
        if r["test"] == "A" and r["method"] not in ("mean10",) or (
            r["test"] == "A" and r["dataset"] == "claude90"
        ):
            if r["test"] == "A" and r["roc_auc"] != "NA":
                drow = dict(r)
                drow["test"] = "D"
                drow["notes"] = "enrichment and valley-pruning of the same LOO scores as test A. " + str(r["notes"])
                rows.append(drow)

    # Test E projection.
    log("projecting 51 clusters")
    k_map = 5
    our_phys = np.vstack([physchem_row(s) for s in ours["seqs"]])
    log("alignment ours vs Claude")
    qD_c = query_alignment_distance(ours["seqs"], claude["seqs"], aligner, "ours-claude")
    log("alignment ours vs Blind")
    qD_b = query_alignment_distance(ours["seqs"], b_seqs, aligner, "ours-blind")
    c_seq_ref, c_seq_nn, c_seq_q, c_seq_qnn = project_scores(
        our_phys, phys_X, qD_c, seq_D, y, ids, k_map,
    )
    b_seq_ref, b_seq_nn, b_seq_q, b_seq_qnn = project_scores(
        our_phys, b_phys, qD_b, b_seq_D, b_y, b_ids, k_map,
    )
    c_ph_ref, c_ph_nn, c_ph_q, c_ph_qnn = project_phys(our_phys, phys_X, y, ids, k_map)
    b_ph_ref, b_ph_nn, b_ph_q, b_ph_qnn = project_phys(our_phys, b_phys, b_y, b_ids, k_map)

    def quartiles(scores):
        return float(np.percentile(scores, 25)), float(np.percentile(scores, 75))

    c_comb_ref = 0.5 * (c_seq_ref + c_ph_ref)
    b_comb_ref = 0.5 * (b_seq_ref + b_ph_ref)
    c_p25, c_p75 = quartiles(c_comb_ref)
    b_p25, b_p75 = quartiles(b_comb_ref)
    # Per-space thresholds for the zone call use that space's own LOO scores.
    c_seq_p25, c_seq_p75 = quartiles(c_seq_ref)
    c_ph_p25, c_ph_p75 = quartiles(c_ph_ref)
    b_seq_p25, b_seq_p75 = quartiles(b_seq_ref)
    b_ph_p25, b_ph_p75 = quartiles(b_ph_ref)
    c_seq_d95 = float(np.percentile(c_seq_nn, 95))
    c_ph_d95 = float(np.percentile(c_ph_nn, 95))
    b_seq_d95 = float(np.percentile(b_seq_nn, 95))
    b_ph_d95 = float(np.percentile(b_ph_nn, 95))
    c_comb_q = 0.5 * (c_seq_q + c_ph_q)
    b_comb_q = 0.5 * (b_seq_q + b_ph_q)

    def space_zone(scores, dists, p25, p75, d95):
        return [zone_from_score(s, d, p25, p75, d95) for s, d in zip(scores, dists)]

    c_seq_z = space_zone(c_seq_q, c_seq_qnn, c_seq_p25, c_seq_p75, c_seq_d95)
    c_ph_z = space_zone(c_ph_q, c_ph_qnn, c_ph_p25, c_ph_p75, c_ph_d95)
    b_seq_z = space_zone(b_seq_q, b_seq_qnn, b_seq_p25, b_seq_p75, b_seq_d95)
    b_ph_z = space_zone(b_ph_q, b_ph_qnn, b_ph_p25, b_ph_p75, b_ph_d95)
    c_zone = [combine_zones(a, b) for a, b in zip(c_seq_z, c_ph_z)]
    b_zone = [combine_zones(a, b) for a, b in zip(b_seq_z, b_ph_z)]
    cons = [consensus_zone(a, b) for a, b in zip(c_zone, b_zone)]
    # Blind min4 empirical percentile of our v4 min4. Descriptive only.
    b_min4_sorted = np.sort(b_min4)
    percentiles = np.array([
        float(np.searchsorted(b_min4_sorted, v, side="right") / len(b_min4_sorted))
        for v in ours["min4"]
    ])

    fr = ours["frame"]
    proj = pd.DataFrame({
        "rank": fr["rank"].to_numpy(int),
        "cluster_id": fr["cluster_id"].to_numpy(int),
        "design_id": fr["design_id"].astype(str).to_numpy(),
        "length": fr["length"].to_numpy(int),
        "is_top20": fr["is_top20"].to_numpy(int),
        "claude_seq_score": c_seq_q,
        "claude_phys_score": c_ph_q,
        "claude_combined": c_comb_q,
        "claude_seq_nn_dist": c_seq_qnn,
        "claude_phys_nn_dist": c_ph_qnn,
        "claude_seq_zone": c_seq_z,
        "claude_phys_zone": c_ph_z,
        "claude_zone": c_zone,
        "blind_seq_score": b_seq_q,
        "blind_phys_score": b_ph_q,
        "blind_combined": b_comb_q,
        "blind_seq_nn_dist": b_seq_qnn,
        "blind_phys_nn_dist": b_ph_qnn,
        "blind_seq_zone": b_seq_z,
        "blind_phys_zone": b_ph_z,
        "blind_zone": b_zone,
        "blind_min4_percentile": percentiles,
        "consensus_zone": cons,
    })
    proj_text = proj.to_csv(sep="\t", index=False, float_format="%.6f")
    if AA_RUN.search(proj_text):
        raise SystemExit("projection table contains a sequence-like token")
    PROJ_PATH.write_text(proj_text)

    def add_tally(stratum_name, mask):
        zc = [z for z, m in zip(c_zone, mask) if m]
        zb = [z for z, m in zip(b_zone, mask) if m]
        zk = [z for z, m in zip(cons, mask) if m]
        for method, zz in (("claude_zone", zc), ("blind_zone", zb), ("consensus_zone", zk)):
            rec = tally(zz)
            rows.append(blank_row(
                test="E", dataset="our51", stratum=stratum_name, method=method,
                n=int(sum(mask)), **rec,
                notes=(
                    "k=5 locked projection. peak/valley cut-points are the reference LOO "
                    "quartiles in each space. OOD = nearest-reference distance above the "
                    "reference LOO nearest-distance 95th percentile. Combined zone uses "
                    "sequence and physicochem; conflict is peak in one space and valley in the other."
                ),
            ))

    add_tally("all51", np.ones(len(proj), dtype=bool))
    add_tally("top20", proj["is_top20"].to_numpy(dtype=bool))

    zone_ref = {
        "claude": {
            "p25": c_p25, "p75": c_p75,
            "seq_p25": c_seq_p25, "seq_p75": c_seq_p75, "seq_d95": c_seq_d95,
            "phys_p25": c_ph_p25, "phys_p75": c_ph_p75, "phys_d95": c_ph_d95,
            "combined_loo_mean": float(np.mean(c_comb_ref)),
        },
        "blind": {
            "p25": b_p25, "p75": b_p75,
            "seq_p25": b_seq_p25, "seq_p75": b_seq_p75, "seq_d95": b_seq_d95,
            "phys_p25": b_ph_p25, "phys_p75": b_ph_p75, "phys_d95": b_ph_d95,
            "combined_loo_mean": float(np.mean(b_comb_ref)),
        },
    }
    best_name, best_acc = draw_figure(rows, proj, zone_ref)

    write_tsv(SUMMARY_PATH, rows)
    log(f"wrote {SUMMARY_PATH}")
    log(f"wrote {PROJ_PATH}")

    def jsonable(row):
        out = {}
        for k, v in row.items():
            if isinstance(v, (np.floating, float)):
                out[k] = None if not np.isfinite(v) else float(v)
            elif isinstance(v, (np.integer, int)):
                out[k] = int(v)
            else:
                out[k] = v
        return out

    payload = {
        "protocol": {
            "endpoint_claude": "binder_final",
            "endpoint_blind": "strong_vs_none",
            "locked_k": "5 if n>=25 else 3",
            "nested_k": "inner LOO AUC, smaller k on ties",
            "hard_bar": "peak25 purity and valley25 purity both >= 0.75",
            "manifold": "PCA (<=5) concatenated with spectral layout of a UMAP fuzzy kNN graph",
            "no_sequence_in_outputs": True,
            "cpu_only": True,
        },
        "overlaps": {
            "claude_blind": n_overlap_cb,
            "ours_claude": n_overlap_ours_c,
            "ours_blind": n_overlap_ours_b,
            "epitope_parse_mismatch": claude["meta"]["n_epitope_parse_mismatch"],
        },
        "neighbor_purity": {"sequence_k5": same_seq, "physicochem_k5": same_phys},
        "zone_thresholds": zone_ref,
        "best_claude_hard_call": {"method": best_name, "accuracy": best_acc},
        "vendor": {
            "both_bind": n_both_pos,
            "neither_including_not_expressed": n_both_neg,
            "adaptyv_only": n_a_only,
            "twist_only": n_b_only,
            **cap,
        },
        "overath_strong_none": {
            "n": n_pair, "both_pos": bp, "both_neg": bn, "blind_pos_overath_neg": ba,
            "blind_neg_overath_pos": bb, "weak_pos": wp, "weak_neg": wn, **cap_o,
        },
        "orig_vs_adaptyv": {
            "n": n_retest, "strong_orig_true": st_pos, "strong_orig_false": st_neg,
            "none_orig_true": none_pos, "none_orig_false": none_neg, **cap_r,
        },
        "proteinbase_strong_none": {
            "n": n_pb, "both_pos": pp, "both_neg": pn, "conflict": pa + pb_,
        },
        "rows": [jsonable(r) for r in rows],
    }
    JSON_PATH.write_text(json.dumps(payload, indent=2))
    log(f"wrote {JSON_PATH}")
    log(f"best Claude hard call {best_name} accuracy={best_acc:.4f}")
    log("EXEC6_COMPUTE_OK")


def redraw_from_disk() -> None:
    """Redraw Fig 5 from the saved TSV and metrics JSON. No realignment."""
    summary = pd.read_csv(SUMMARY_PATH, sep="\t", dtype=str, keep_default_na=False)
    proj = pd.read_csv(PROJ_PATH, sep="\t")
    zone_ref = json.loads(JSON_PATH.read_text())["zone_thresholds"]
    draw_figure(summary.to_dict(orient="records"), proj, zone_ref)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--redraw":
        redraw_from_disk()
    else:
        main()
