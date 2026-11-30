#!/usr/bin/env python3
"""Filter, cluster, and select at most 20 competition-ready IL-7Rα minibinders.

CPU only. This script never imports a GPU library and never reads blinded labels.

It pools one or more score tables produced by ``04_score_candidates.py`` (and
optional PyRosetta columns), then enforces the Changjiang Cup hard rules:

  * at most 20 mutually distinct single-chain sequences
  * length 40-100, standard 20 amino acids, no His-tag / Fc / signal peptide
  * novelty versus ``data/novelty_db`` (122 public IL-7Rα minibinders):
    internal safety line max identity <= 0.60, and the official line
    identity <= 0.70 whenever coverage >= 0.80
  * glycan / epitope geometry gates when those columns exist
  * developability: Cys, NG/NS, DG, pI, GRAVY

Default ranking after the 42-design Adaptyv unblinding (missing optional
terms contribute 0, they are not imputed)::

    rank_score = w_calibrated * neural_core
               + w_sc * pyr_sc_value
               + w_dg * clip(-pyr_dG_separated / dg_scale, 0, 1.5)
               + w_gate * esmfold2_ipsae_max
               + w_unsat * 1 / (1 + max(0, delta_unsatHbonds))
               - w_liability * (n_NG + n_NS + n_DG)

``neural_core`` is ``calibrated_score`` when that column exists. Otherwise it
is recomputed as ``0.40 * esmfold2_ipsae_max + 0.30 * esmfold2_iptm + 0.30 *
mean_ipsae_all``, dropping missing terms and renormalizing the remaining
weights. There is no RMSD penalty on this core. Only when none of those terms
exist does the core fall back to ``consensus_score``, then the pre-registered
``composite_score``, then ``0.65 * mean(ipSAE) + 0.35 * mean(ipTM)``.
``w_consensus`` weights that fallback; it is not added on top of a calibrated
core. Defaults are ``w_calibrated=1``, ``w_sc=0.25``, ``w_dg=0.15``,
``dg_scale=60``, ``w_liability=0.015``, ``w_gate=0``, ``w_unsat=0``.
PyRosetta FastRelax SC and −ΔG are an orthogonal tie-break, not a second
neural score. ``consensus_score`` remains in the table for retrospective
comparison with the original RMSD-penalized unblinding.

The official ESMFold2 ipSAE value is already inside ``calibrated_score``, so
its extra rank weight defaults to 0. A numeric floor is applied only when
``esmfold2_ipsae_max`` is present in the table (or when ``--require_esmfold2``
is set). The default floor is 0.0 because this repository does not publish a
numeric ipSAE cutoff; set ``--min_esmfold2_ipsae`` to the announced floor
before a real submission. A preview can still be ranked from a single model,
but ``submission_ready`` stays false until the ESMFold2 gate has actually
been applied.

Diversity: greedy clustering by pairwise global identity (same definition as
``check_novelty.global_alignment_stats``). Candidates are walked in rank order.
Each new cluster keeps at most ``--max_per_cluster`` members (default 1;
1 or 2 is the intended operating range). Route quotas are filled from that
diversified pool so one model cannot occupy every slot.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

# Hide accelerators before any scientific import. This script is CPU-only.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from check_novelty import global_alignment_stats, read_fasta  # noqa: E402
from ipsae_utils import compute_sequence_developability  # noqa: E402

STANDARD_AAS = set("ACDEFGHIKLMNPQRSTVWY")
MAX_SUBMISSION = 20
EXPECTED_NOVELTY_N = 122

# Human IgG1 Fc fragments long enough that a 40-100 aa minibinder will not
# contain them by chance. Used only as an exact substring blacklist.
FC_MOTIFS = (
    "EPKSCDKTHT",
    "DKTHTCPPCP",
    "CPPCPAPELL",
    "SVFLFPPKPK",
    "GQPREPQVYT",
    "PAPELLGGPS",
    "FNWYVDGVEV",
    "KCKVSNKALP",
)

# Commercial E. coli / yeast signal peptides. Matched as exact substrings.
SIGNAL_MOTIFS = (
    "MKYLLPTAAAGLLLLAAQPAMA",  # pelB
    "MKKTAIAIAVALAGFATVAQA",  # ompA
    "MKQSTIALALLPLLFTPVTKA",  # phoA
    "MKKLLFAIPLVVPFYSHS",  # malE leader
    "MRFPSIFTAVLFAASSALA",  # alpha-factor pre
)

HIS_TAG_RE = re.compile(r"H{6,}")
HYDROPHOBIC = set("ILVFWYMA")

DG_KEYS = (
    "pyr_dG_separated",
    "dG_separated",
    "dg_separated",
    "dG_separated_binder",
    "interface_dG",
    "pyrosetta_dG_separated",
)
SC_KEYS = (
    "pyr_sc_value",
    "sc_value",
    "interface_sc",
    "shape_complementarity",
    "pyrosetta_sc",
)
UNSAT_KEYS = (
    "pyr_delta_unsatHbonds",
    "delta_unsatHbonds",
    "delta_unsat_hbonds",
    "interface_delta_unsatHbonds",
    "pyrosetta_delta_unsatHbonds",
)

SCORE_MODELS = ("esmfold2", "protenix", "boltz2")
RMSD_COLUMNS = ("rmsd_esm_ptx", "rmsd_esm_btz", "rmsd_ptx_btz")

FORMULA = (
    "rank_score = w_calibrated * neural_core"
    " + w_sc * pyr_sc_value"
    " + w_dg * clip(-pyr_dG_separated / dg_scale, 0, 1.5)"
    " + w_gate * esmfold2_ipsae_max"
    " + w_unsat * 1/(1+max(0, delta_unsatHbonds))"
    " - w_liability * (n_NG + n_NS + n_DG);"
    " neural_core = calibrated_score"
    " (0.40*esmfold2_ipsae_max + 0.30*esmfold2_iptm + 0.30*mean_ipsae_all,"
    " renormalized over available terms, no RMSD penalty)"
    " else consensus_score or composite_score or 0.65*mean(ipSAE)+0.35*mean(ipTM);"
    " defaults w_calibrated=1, w_sc=0.25, w_dg=0.15, dg_scale=60,"
    " w_liability=0.015, w_gate=0, w_unsat=0"
)

_ALIGNER = None


@dataclass
class SelectConfig:
    top_n: int = 20
    min_len: int = 40
    max_len: int = 100
    max_identity: float = 0.60
    min_coverage: float = 0.80
    official_identity: float = 0.70
    official_coverage: float = 0.80
    cluster_id: float = 0.50
    max_per_cluster: int = 1
    min_per_route: int = 0
    max_per_route: int = 0
    route_quota: dict = field(default_factory=dict)
    max_cys: int = 0
    max_ng_ns: int = 2
    max_dg: int = 1
    pi_min: float = 4.0
    pi_max: float = 9.5
    gravy_min: float = -1.5
    gravy_max: float = 0.5
    enforce_pi_gravy: bool = True
    min_glycan_ca_dist: float = 10.0
    max_glycan_clashes: int = 0
    min_cterm_ca_dist: float = 20.0
    min_epitope_contacts: int = 6
    min_esmfold2_ipsae: float = 0.0
    require_esmfold2: bool = False
    w_calibrated: float = 1.0
    w_consensus: float = 1.0
    w_gate: float = 0.0
    w_dg: float = 0.15
    w_sc: float = 0.25
    w_unsat: float = 0.0
    w_liability: float = 0.015
    dg_scale: float = 60.0
    internal_identity_flag: float = 0.60
    duplicate_identity: float = 0.999
    duplicate_coverage: float = 0.90
    default_route: str = ""
    route_from_stem: bool = False
    dry_run: bool = False
    expected_novelty_n: int = EXPECTED_NOVELTY_N

    def validate(self) -> None:
        if not 1 <= self.top_n <= MAX_SUBMISSION:
            raise ValueError(f"top_n must be in 1..{MAX_SUBMISSION}, got {self.top_n}")
        if self.max_per_cluster < 1:
            raise ValueError("max_per_cluster must be >= 1")
        if not 0.0 < self.cluster_id <= 1.0:
            raise ValueError("cluster_id must be in (0, 1]")
        if self.dg_scale <= 0:
            raise ValueError("dg_scale must be positive")
        for name in ("w_calibrated", "w_consensus", "w_gate", "w_dg", "w_sc", "w_unsat", "w_liability"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")


def assert_safe_input_path(path: Path) -> None:
    """Refuse blinded ground-truth tables. This script is a pre-submission filter."""
    text = str(path).replace("\\", "/").lower()
    if "ground_truth" in text or "ground-truth" in text:
        raise SystemExit(f"Refusing to read blinded labels: {path}")


def parse_float(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            return None
        return float(value)
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "na", "null"}:
        return None
    try:
        out = float(text)
    except ValueError:
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def alignment_stats(seq_a: str, seq_b: str) -> tuple[float, float]:
    """Pairwise global identity and coverage.

    Identity and coverage match ``check_novelty.global_alignment_stats``.
    The Biopython aligner is reused so a few thousand 40-100 aa pairs stay
    on CPU without rebuilding the aligner each call. Identical strings
    short-circuit to (1, 1).
    """
    if seq_a == seq_b:
        return 1.0, 1.0
    global _ALIGNER
    try:
        from Bio import Align
    except ImportError:
        return global_alignment_stats(seq_a, seq_b)
    if _ALIGNER is None:
        aligner = Align.PairwiseAligner()
        aligner.mode = "global"
        aligner.match_score = 2.0
        aligner.mismatch_score = -1.0
        aligner.open_gap_score = -5.0
        aligner.extend_gap_score = -0.5
        _ALIGNER = aligner
    aln = _ALIGNER.align(seq_a, seq_b)[0]
    matches = 0
    aligned_both = 0
    for (a0, a1), (b0, b1) in zip(*aln.aligned):
        seg_len = a1 - a0
        aligned_both += seg_len
        for i in range(seg_len):
            if seq_a[a0 + i] == seq_b[b0 + i]:
                matches += 1
    shortest = max(1, min(len(seq_a), len(seq_b)))
    cov = aligned_both / shortest
    ident_over_aligned = matches / max(1, aligned_both)
    ident_over_full = matches / shortest
    return float(max(ident_over_aligned, ident_over_full)), float(cov)


class IdentityCache:
    def __init__(self) -> None:
        self._cache: dict[tuple[str, str], tuple[float, float]] = {}

    def pair(self, seq_a: str, seq_b: str) -> tuple[float, float]:
        if seq_a > seq_b:
            seq_a, seq_b = seq_b, seq_a
        key = (seq_a, seq_b)
        hit = self._cache.get(key)
        if hit is None:
            hit = alignment_stats(seq_a, seq_b)
            self._cache[key] = hit
        return hit


def isoelectric_point(seq: str) -> float:
    """Bjellqvist pI (Electrophoresis 1993/1994) by bisection on [1, 14].

    The bracket is wider than Biopython's default ``[4.05, 12]`` so very
    acidic binders are not clamped into the window. On ordinary sequences the
    two agree to ~0.01 pH.
    """
    if not seq:
        return float("nan")
    pos_pk = {"K": 10.0, "R": 12.0, "H": 5.98}
    neg_pk = {"D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}
    pk_n = {"A": 7.59, "M": 7.0, "S": 6.93, "P": 8.36, "T": 6.82, "V": 7.44, "E": 7.7}
    pk_c = {"D": 4.55, "E": 4.75}
    nterm = pk_n.get(seq[0], 7.5)
    cterm = pk_c.get(seq[-1], 3.55)
    counts = {aa: seq.count(aa) for aa in "KRHDECY"}

    def charge(ph: float) -> float:
        positive = 1.0 / (10 ** (ph - nterm) + 1.0)
        for aa, pka in pos_pk.items():
            positive += counts[aa] / (10 ** (ph - pka) + 1.0)
        negative = 1.0 / (10 ** (cterm - ph) + 1.0)
        for aa, pka in neg_pk.items():
            negative += counts[aa] / (10 ** (pka - ph) + 1.0)
        return positive - negative

    lo, hi = 1.0, 14.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if charge(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _clean_seq(seq: str) -> str:
    return "".join(str(seq).split()).upper()


def looks_like_signal_peptide(seq: str) -> bool:
    """Exact commercial leaders, plus a strict uncharged hydrophobic N-terminus.

    Designed helical minibinders often start with Met and still carry Lys/Glu
    in the first 20 residues. Those are kept. A leader is flagged only when
    the first 22 residues contain at most one charged residue and a hydrophobic
    run of at least 9.
    """
    if any(motif in seq for motif in SIGNAL_MOTIFS):
        return True
    if len(seq) < 40 or not seq.startswith("M"):
        return False
    window = seq[:22]
    charged = sum(window.count(aa) for aa in "DEKRH")
    max_run = 0
    cur = 0
    for aa in window[:18]:
        if aa in HYDROPHOBIC:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            cur = 0
    return charged <= 1 and max_run >= 9


def sequence_reasons(seq: str, cfg: SelectConfig) -> list[str]:
    reasons: list[str] = []
    if any(ch in seq for ch in "/:|"):
        reasons.append("multi_chain")
    if not seq or not set(seq).issubset(STANDARD_AAS):
        reasons.append("nonstandard_aa")
    if not (cfg.min_len <= len(seq) <= cfg.max_len):
        reasons.append("length")
    if HIS_TAG_RE.search(seq):
        reasons.append("his_tag")
    if any(motif in seq for motif in FC_MOTIFS):
        reasons.append("fc_fusion")
    if looks_like_signal_peptide(seq):
        reasons.append("signal_peptide")
    return reasons


def _suffix_values(row: dict, suffix: str) -> list[tuple[str, float]]:
    hits: list[tuple[str, float]] = []
    if suffix in row:
        value = parse_float(row.get(suffix))
        if value is not None:
            hits.append(("", value))
    token = "_" + suffix
    for key, raw in row.items():
        if key == "feat" or not isinstance(key, str):
            continue
        if key.endswith(token) and key != suffix:
            value = parse_float(raw)
            if value is not None:
                hits.append((key[: -len(token)], value))
    return hits


def geometry_features(row: dict) -> dict:
    gly = _suffix_values(row, "min_glycan_ca_dist")
    clashes = _suffix_values(row, "n_glycan_clashes_8A")
    cterm = _suffix_values(row, "min_cterm_ca_dist")
    epitope = _suffix_values(row, "n_il7_epitope_contacts")
    return {
        "glycan_dist": min((v for _, v in gly), default=None),
        "glycan_clashes": max((v for _, v in clashes), default=None),
        "cterm_dist": min((v for _, v in cterm), default=None),
        "epitope": min((v for _, v in epitope), default=None),
        "glycan_by_model": {name or "unprefixed": value for name, value in gly},
        "clash_by_model": {name or "unprefixed": value for name, value in clashes},
        "cterm_by_model": {name or "unprefixed": value for name, value in cterm},
        "epitope_by_model": {name or "unprefixed": value for name, value in epitope},
    }


def geometry_reasons(geom: dict, cfg: SelectConfig) -> list[str]:
    reasons = []
    if geom["glycan_dist"] is not None and geom["glycan_dist"] < cfg.min_glycan_ca_dist:
        reasons.append("glycan_distance")
    if geom["glycan_clashes"] is not None and geom["glycan_clashes"] > cfg.max_glycan_clashes:
        reasons.append("glycan_clash")
    if geom["cterm_dist"] is not None and geom["cterm_dist"] < cfg.min_cterm_ca_dist:
        reasons.append("cterm_distance")
    if geom["epitope"] is not None and geom["epitope"] < cfg.min_epitope_contacts:
        reasons.append("epitope_contacts")
    return reasons


def first_named_float(row: dict, names: tuple[str, ...]) -> float | None:
    lookup = {key.lower(): key for key in row.keys() if isinstance(key, str)}
    for name in names:
        key = lookup.get(name.lower())
        if key is None:
            continue
        value = parse_float(row.get(key))
        if value is not None:
            return value
    return None


def model_metric_values(row: dict, suffix: str) -> list[float]:
    values = []
    for model in SCORE_MODELS:
        value = parse_float(row.get(f"{model}_{suffix}"))
        if value is not None:
            values.append(value)
    if not values:
        for _name, value in _suffix_values(row, suffix):
            values.append(value)
    return values


# Must stay identical to CALIBRATED_TERMS / calibrated_neural_score in
# scripts/04_score_candidates.py. Post-unblinding neural core: no RMSD term.
_CALIBRATED_TERMS = (
    ("esmfold2_ipsae_max", 0.40),
    ("esmfold2_iptm", 0.30),
    ("mean_ipsae_all", 0.30),
)


def calibrated_neural_score(terms: dict) -> float | None:
    """``0.40*esmfold2 ipSAE + 0.30*esmfold2 ipTM + 0.30*mean ipSAE``.

    Missing terms are dropped and the remaining weights are renormalized.
    """
    acc = 0.0
    weight = 0.0
    for key, term_weight in _CALIBRATED_TERMS:
        value = parse_float(terms.get(key))
        if value is None:
            continue
        acc += term_weight * value
        weight += term_weight
    if weight <= 0.0:
        return None
    return acc / weight


def resolve_calibrated(row: dict) -> tuple[float | None, str]:
    """Prefer a stored calibrated_score, else rebuild it from components."""
    direct = parse_float(row.get("calibrated_score"))
    if direct is not None:
        return direct, "calibrated_score"
    mean_ipsae = parse_float(row.get("mean_ipsae_all"))
    if mean_ipsae is None:
        ipsae_vals = model_metric_values(row, "ipsae_max")
        if ipsae_vals:
            mean_ipsae = sum(ipsae_vals) / len(ipsae_vals)
    score = calibrated_neural_score({
        "esmfold2_ipsae_max": parse_float(row.get("esmfold2_ipsae_max")),
        "esmfold2_iptm": parse_float(row.get("esmfold2_iptm")),
        "mean_ipsae_all": mean_ipsae,
    })
    if score is None:
        return None, ""
    return score, "calibrated_from_components"


def consensus_of(row: dict) -> tuple[float, str]:
    for key in ("consensus_score", "composite_score"):
        value = parse_float(row.get(key))
        if value is not None:
            return value, key
    ipsae = model_metric_values(row, "ipsae_max")
    iptm = model_metric_values(row, "iptm")
    if ipsae and iptm:
        return 0.65 * (sum(ipsae) / len(ipsae)) + 0.35 * (sum(iptm) / len(iptm)), "computed_ipsae_iptm"
    if ipsae:
        return sum(ipsae) / len(ipsae), "computed_mean_ipsae"
    return 0.0, "missing"


def rank_score(feat: dict, cfg: SelectConfig) -> float:
    source = str(feat.get("rank_core_source") or "")
    if source.startswith("calibrated"):
        core_term = cfg.w_calibrated * feat["rank_core"]
    else:
        core_term = cfg.w_consensus * feat["rank_core"]
    gate = feat["esmfold2_ipsae"]
    gate_term = cfg.w_gate * gate if gate is not None else 0.0
    dg = feat["dG"]
    if dg is None:
        dg_term = 0.0
    else:
        dg_term = cfg.w_dg * max(0.0, min(1.5, -dg / cfg.dg_scale))
    sc = feat["sc"]
    # Raw FastRelax shape complementarity. The 42-design retest used the
    # unclipped value; missing columns contribute 0.
    sc_term = cfg.w_sc * sc if sc is not None else 0.0
    unsat = feat["unsat"]
    unsat_term = cfg.w_unsat * (1.0 / (1.0 + max(0.0, unsat))) if unsat is not None else 0.0
    liability = feat["n_NG"] + feat["n_NS"] + feat["n_DG"]
    return (
        core_term
        + gate_term
        + dg_term
        + sc_term
        + unsat_term
        - cfg.w_liability * liability
    )


def novelty_against(
    seq: str,
    known: list[tuple[str, str]],
    cache: IdentityCache,
    min_coverage: float,
    official_coverage: float,
    official_identity: float,
) -> dict:
    """Track the worst identity among hits that already clear each coverage floor."""
    safety_id, safety_cov, safety_ref = 0.0, 0.0, ""
    official_id, official_cov, official_ref = 0.0, 0.0, ""
    any_id, any_cov, any_ref = 0.0, 0.0, ""
    for ref_id, ref_seq in known:
        ident, cov = cache.pair(seq, ref_seq)
        if ident > any_id or (ident == any_id and cov > any_cov):
            any_id, any_cov, any_ref = ident, cov, ref_id
        if cov >= min_coverage and ident > safety_id:
            safety_id, safety_cov, safety_ref = ident, cov, ref_id
        if cov >= official_coverage and ident > official_id:
            official_id, official_cov, official_ref = ident, cov, ref_id
    return {
        "max_known_identity": safety_id,
        "matched_coverage": safety_cov,
        "closest_known": safety_ref,
        "official_identity": official_id,
        "official_coverage": official_cov,
        "official_closest": official_ref,
        "max_identity_any": any_id,
        "any_coverage": any_cov,
        "closest_any": any_ref,
        "official_margin": official_identity - official_id,
    }


def developability_reasons(feat: dict, cfg: SelectConfig) -> list[str]:
    reasons = []
    if feat["n_cys"] > cfg.max_cys:
        reasons.append("n_cys")
    if feat["n_NG"] + feat["n_NS"] > cfg.max_ng_ns:
        reasons.append("ng_ns_overload")
    if feat["n_DG"] > cfg.max_dg:
        reasons.append("dg_overload")
    if cfg.enforce_pi_gravy:
        if not (cfg.pi_min <= feat["pI"] <= cfg.pi_max):
            reasons.append("pi_out_of_range")
        if not (cfg.gravy_min <= feat["gravy"] <= cfg.gravy_max):
            reasons.append("gravy_out_of_range")
    return reasons


def esmfold2_reasons(feat: dict, cfg: SelectConfig, gate_active: bool) -> list[str]:
    if not gate_active and not cfg.require_esmfold2:
        return []
    value = feat["esmfold2_ipsae"]
    if value is None:
        return ["esmfold2_missing"]
    if value < cfg.min_esmfold2_ipsae:
        return ["esmfold2_ipsae"]
    return []


def hard_reasons(row: dict, cfg: SelectConfig, gate_active: bool) -> list[str]:
    feat = row["feat"]
    reasons = list(sequence_reasons(row["sequence"], cfg))
    if "nonstandard_aa" not in reasons and row["sequence"]:
        reasons.extend(developability_reasons(feat, cfg))
        reasons.extend(geometry_reasons(feat, cfg))
        if feat["max_known_identity"] > cfg.max_identity:
            reasons.append("novelty_safety")
        if feat["official_identity"] > cfg.official_identity:
            reasons.append("novelty_official")
        reasons.extend(esmfold2_reasons(feat, cfg, gate_active))
    return reasons


def _route_of(raw: dict, stem: str, cfg: SelectConfig) -> str:
    route = str(raw.get("route") or "").strip()
    if route:
        return route
    if cfg.route_from_stem and stem:
        return stem
    if cfg.default_route:
        return cfg.default_route
    return "unspecified"


def _merge_fields(base: dict, extra: dict) -> tuple[dict, list[str]]:
    merged = dict(base)
    conflicts = []
    for key, value in extra.items():
        if key in {"feat"}:
            continue
        new = "" if value is None else str(value).strip()
        if new == "" or new.lower() in {"nan", "none", "null"}:
            continue
        old_raw = merged.get(key, "")
        old = "" if old_raw is None else str(old_raw).strip()
        if old == "" or old.lower() in {"nan", "none", "null"}:
            merged[key] = value
        elif old != new:
            conflicts.append(key)
    return merged, conflicts


def _numeric_fill(row: dict) -> int:
    n = 0
    for key, value in row.items():
        if key in {"design_id", "sequence", "route", "feat"}:
            continue
        if parse_float(value) is not None:
            n += 1
    return n


def load_novelty_db(directory: Path) -> list[tuple[str, str]]:
    assert_safe_input_path(directory)
    known: list[tuple[str, str]] = []
    if not directory.is_dir():
        raise SystemExit(f"Novelty database directory not found: {directory}")
    for fasta in sorted(directory.glob("*.fasta")):
        assert_safe_input_path(fasta)
        for name, seq in read_fasta(fasta):
            known.append((name.split("|")[0], seq))
    return known


def load_candidate_table(paths: list[Path], cfg: SelectConfig) -> tuple[list[dict], dict]:
    grouped: dict[str, list[dict]] = {}
    order: list[str] = []
    inputs = []
    id_conflicts = []
    for path in paths:
        path = Path(path)
        assert_safe_input_path(path)
        if not path.is_file():
            raise SystemExit(f"Score table not found: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        n_rows = 0
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or "sequence" not in reader.fieldnames:
                raise SystemExit(f"{path} must be a CSV with a sequence column")
            for raw in reader:
                n_rows += 1
                item = {}
                for key, value in raw.items():
                    if key is None:
                        continue
                    item[key.strip()] = "" if value is None else str(value).strip()
                seq = _clean_seq(item.get("sequence", ""))
                design_id = (
                    item.get("design_id")
                    or item.get("candidate_id")
                    or item.get("id")
                    or f"unnamed_{path.stem}_{n_rows}"
                ).strip()
                item["design_id"] = design_id
                item["sequence"] = seq
                item["route"] = _route_of(item, path.stem, cfg)
                item["_source"] = path.name
                if design_id not in grouped:
                    grouped[design_id] = []
                    order.append(design_id)
                grouped[design_id].append(item)
        inputs.append({"path": str(path), "sha256": digest, "n_rows": n_rows, "stem": path.stem})

    merged_by_id = []
    for design_id in order:
        parts = grouped[design_id]
        sequences = {part["sequence"] for part in parts}
        if len(sequences) > 1:
            id_conflicts.append({
                "design_id": design_id,
                "n_sequences": len(sequences),
                "reason": "design_id_sequence_conflict",
            })
            continue
        acc = dict(parts[0])
        conflicts: list[str] = []
        for part in parts[1:]:
            acc, conf = _merge_fields(acc, part)
            conflicts.extend(conf)
        acc["_field_conflicts"] = sorted(set(conflicts))
        merged_by_id.append(acc)

    by_seq: dict[str, list[dict]] = {}
    seq_order: list[str] = []
    for row in merged_by_id:
        seq = row["sequence"]
        if seq not in by_seq:
            by_seq[seq] = []
            seq_order.append(seq)
        by_seq[seq].append(row)

    rows = []
    sequence_dupes = []
    for seq in seq_order:
        group = by_seq[seq]
        group.sort(key=lambda item: (-_numeric_fill(item), item["design_id"]))
        kept = dict(group[0])
        for other in group[1:]:
            kept, _conf = _merge_fields(kept, other)
            sequence_dupes.append({
                "dropped_id": other["design_id"],
                "kept_id": kept["design_id"],
                "reason": "duplicate_sequence",
            })
        if len(group) > 1:
            kept["alias_ids"] = [other["design_id"] for other in group[1:]]
        rows.append(kept)

    report = {
        "inputs": inputs,
        "n_input_rows": sum(item["n_rows"] for item in inputs),
        "n_id_conflicts": len(id_conflicts),
        "id_conflicts": id_conflicts,
        "n_sequence_dedup_dropped": len(sequence_dupes),
        "sequence_duplicates": sequence_dupes,
        "n_after_dedup": len(rows),
    }
    return rows, report


def _copy_row(raw: dict, cfg: SelectConfig) -> dict:
    row = {}
    for key, value in raw.items():
        if key == "feat":
            continue
        row[key] = value
    row["sequence"] = _clean_seq(row.get("sequence", ""))
    design_id = str(row.get("design_id") or row.get("candidate_id") or row.get("id") or "").strip()
    row["design_id"] = design_id or "unnamed"
    route = str(row.get("route") or "").strip()
    row["route"] = route or cfg.default_route or "unspecified"
    return row


def annotate_rows(
    rows: list[dict],
    known: list[tuple[str, str]],
    cfg: SelectConfig,
    cache: IdentityCache | None = None,
) -> list[dict]:
    cache = cache or IdentityCache()
    annotated = []
    for raw in rows:
        row = _copy_row(raw, cfg)
        seq = row["sequence"]
        dev = compute_sequence_developability(seq) if seq else {
            "length": 0, "n_cys": 0, "gravy": 0.0, "n_deamidation": 0,
            "n_isomerization": 0, "n_nxst_sequon": 0, "max_homopolymer": 0,
        }
        consensus, source = consensus_of(row)
        calibrated, calibrated_source = resolve_calibrated(row)
        if calibrated is not None:
            rank_core, rank_core_source = calibrated, calibrated_source
        else:
            rank_core, rank_core_source = consensus, source
        geom = geometry_features(row)
        nov = novelty_against(
            seq, known, cache, cfg.min_coverage, cfg.official_coverage, cfg.official_identity,
        ) if seq and set(seq).issubset(STANDARD_AAS) else {
            "max_known_identity": 0.0,
            "matched_coverage": 0.0,
            "closest_known": "",
            "official_identity": 0.0,
            "official_coverage": 0.0,
            "official_closest": "",
            "max_identity_any": 0.0,
            "any_coverage": 0.0,
            "closest_any": "",
            "official_margin": cfg.official_identity,
        }
        feat = {
            "length": int(dev["length"]),
            "pI": isoelectric_point(seq) if seq and set(seq).issubset(STANDARD_AAS) else float("nan"),
            "gravy": float(dev["gravy"]),
            "n_cys": int(dev["n_cys"]),
            "n_NG": seq.count("NG"),
            "n_NS": seq.count("NS"),
            "n_DG": seq.count("DG"),
            "n_deamidation": int(dev["n_deamidation"]),
            "n_isomerization": int(dev["n_isomerization"]),
            "n_nxst": int(dev["n_nxst_sequon"]),
            "max_homopolymer": int(dev["max_homopolymer"]),
            "consensus": consensus,
            "consensus_source": source,
            "calibrated": calibrated,
            "rank_core": rank_core,
            "rank_core_source": rank_core_source,
            "esmfold2_ipsae": parse_float(row.get("esmfold2_ipsae_max")),
            "dG": first_named_float(row, DG_KEYS),
            "sc": first_named_float(row, SC_KEYS),
            "unsat": first_named_float(row, UNSAT_KEYS),
            **geom,
            **nov,
        }
        feat["rank_score"] = rank_score(feat, cfg)
        row["feat"] = feat
        annotated.append(row)
    return annotated


def _score_key(row: dict) -> tuple:
    return (-row["feat"]["rank_score"], row["design_id"])


def greedy_cluster(rows: list[dict], cfg: SelectConfig, cache: IdentityCache) -> tuple[list[dict], list[dict]]:
    ordered = sorted(rows, key=_score_key)
    clusters: list[dict] = []
    redundant: list[dict] = []
    for row in ordered:
        placed = False
        for cluster in clusters:
            ident, _cov = cache.pair(row["sequence"], cluster["rep_seq"])
            if ident >= cfg.cluster_id:
                placed = True
                if len(cluster["members"]) < cfg.max_per_cluster:
                    row["cluster_index"] = cluster["index"]
                    row["cluster_rep"] = cluster["rep_id"]
                    row["identity_to_rep"] = round(float(ident), 4)
                    cluster["members"].append(row)
                else:
                    row["cluster_index"] = cluster["index"]
                    row["cluster_rep"] = cluster["rep_id"]
                    row["identity_to_rep"] = round(float(ident), 4)
                    row["redundant"] = True
                    redundant.append(row)
                break
        if not placed:
            cluster = {
                "index": len(clusters) + 1,
                "rep_id": row["design_id"],
                "rep_seq": row["sequence"],
                "members": [],
            }
            row["cluster_index"] = cluster["index"]
            row["cluster_rep"] = row["design_id"]
            row["identity_to_rep"] = 1.0
            cluster["members"].append(row)
            clusters.append(cluster)
    kept = [member for cluster in clusters for member in cluster["members"]]
    kept.sort(key=_score_key)
    return kept, redundant


def _near_duplicate(row: dict, picked: list[dict], cfg: SelectConfig, cache: IdentityCache) -> bool:
    for prev in picked:
        ident, cov = cache.pair(row["sequence"], prev["sequence"])
        if ident >= cfg.duplicate_identity and cov >= cfg.duplicate_coverage:
            return True
    return False


def _scale_quotas(quotas: dict[str, int], top_n: int) -> dict[str, int]:
    total = sum(quotas.values())
    if total <= top_n:
        return dict(quotas)
    raw = {route: quota * top_n / total for route, quota in quotas.items()}
    floors = {route: int(math.floor(value)) for route, value in raw.items()}
    remainder = top_n - sum(floors.values())
    order = sorted(quotas, key=lambda route: (raw[route] - floors[route], quotas[route]), reverse=True)
    for route in order:
        if remainder <= 0:
            break
        floors[route] += 1
        remainder -= 1
    return floors


def select_with_quotas(
    diversified: list[dict],
    cfg: SelectConfig,
    cache: IdentityCache,
) -> tuple[list[dict], dict]:
    quotas: dict[str, int] = {}
    for route, quota in cfg.route_quota.items():
        if quota > 0:
            quotas[route] = int(quota)
    if cfg.min_per_route > 0:
        seen = []
        for row in diversified:
            if row["route"] not in seen:
                seen.append(row["route"])
        for route in seen:
            quotas[route] = max(quotas.get(route, 0), cfg.min_per_route)
    quotas = _scale_quotas(quotas, cfg.top_n)

    picked: list[dict] = []
    route_counts: Counter = Counter()

    def take(row: dict) -> bool:
        if len(picked) >= cfg.top_n:
            return False
        if any(item is row for item in picked):
            return False
        if cfg.max_per_route > 0 and route_counts[row["route"]] >= cfg.max_per_route:
            return False
        if _near_duplicate(row, picked, cfg, cache):
            return False
        picked.append(row)
        route_counts[row["route"]] += 1
        return True

    obtained = Counter()
    for route, need in quotas.items():
        for row in diversified:
            if row["route"] != route or any(item is row for item in picked):
                continue
            if take(row):
                obtained[route] += 1
            if obtained[route] >= need or len(picked) >= cfg.top_n:
                break
    for row in diversified:
        if len(picked) >= cfg.top_n:
            break
        if any(item is row for item in picked):
            continue
        take(row)

    picked.sort(key=_score_key)
    for rank, row in enumerate(picked, start=1):
        row["rank"] = rank
    quota_report = {
        "requested": quotas,
        "obtained": {route: obtained[route] for route in quotas},
        "met": {route: obtained[route] >= quotas[route] for route in quotas},
    }
    return picked, quota_report


def _round(value, digits: int = 4):
    if value is None:
        return None
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, digits)
    return value


def summarize(values: list[float]) -> dict:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not clean:
        return {"n": 0, "status": "no_numeric_values"}
    xs = sorted(clean)

    def quantile(p: float) -> float:
        if len(xs) == 1:
            return xs[0]
        pos = p * (len(xs) - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            return xs[lo]
        return xs[lo] * (hi - pos) + xs[hi] * (pos - lo)

    return {
        "n": len(xs),
        "status": "ok",
        "min": round(xs[0], 4),
        "q25": round(quantile(0.25), 4),
        "median": round(quantile(0.5), 4),
        "q75": round(quantile(0.75), 4),
        "max": round(xs[-1], 4),
        "mean": round(sum(xs) / len(xs), 4),
    }


def _column_summary(rows: list[dict], column: str) -> dict:
    if not rows or not any(column in row for row in rows):
        return {"status": "column_absent", "n": 0}
    values = [parse_float(row.get(column)) for row in rows]
    values = [value for value in values if value is not None]
    if not values:
        return {"status": "column_present_but_empty", "n": 0}
    return summarize(values)


def _feat_summary(rows: list[dict], key: str) -> dict:
    if not rows:
        return {"status": "no_rows", "n": 0}
    values = []
    present = False
    for row in rows:
        if key not in row["feat"]:
            continue
        present = True
        value = row["feat"][key]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not (isinstance(value, float) and math.isnan(value)):
                values.append(float(value))
    if not present:
        return {"status": "column_absent", "n": 0}
    if not values:
        return {"status": "column_present_but_empty", "n": 0}
    return summarize(values)


def discover_model_columns(rows: list[dict]) -> list[str]:
    found = []
    for row in rows:
        for key in row:
            if not isinstance(key, str):
                continue
            if key.endswith("_ipsae_max") or key.endswith("_iptm") or key.startswith("rmsd_"):
                if key not in found:
                    found.append(key)
    return found


def internal_identity(selected: list[dict], cfg: SelectConfig, cache: IdentityCache) -> dict:
    pairs = []
    flagged = []
    duplicates = []
    max_ident = None
    max_pair = None
    for i, left in enumerate(selected):
        for right in selected[i + 1:]:
            ident, cov = cache.pair(left["sequence"], right["sequence"])
            rec = {
                "a": left["design_id"],
                "b": right["design_id"],
                "identity": round(float(ident), 4),
                "coverage": round(float(cov), 4),
            }
            if max_ident is None or ident > max_ident:
                max_ident = ident
                max_pair = rec
            if ident > cfg.internal_identity_flag:
                flagged.append(rec)
            if ident >= cfg.duplicate_identity and cov >= cfg.duplicate_coverage:
                duplicates.append(rec)
            pairs.append(rec)
    return {
        "n_pairs": len(pairs),
        "max_identity": None if max_ident is None else round(float(max_ident), 4),
        "max_pair": max_pair,
        "n_above_flag": len(flagged),
        "flag_threshold": cfg.internal_identity_flag,
        "above_flag": flagged,
        "near_duplicates": duplicates,
        "unique_sequences": len({row["sequence"] for row in selected}) == len(selected),
    }


def _rule(rule_id: str, title: str, passed: bool, observed, limit: str, status: str = "checked", detail: str = "") -> dict:
    return {
        "id": rule_id,
        "title": title,
        "pass": bool(passed),
        "status": status,
        "observed": observed,
        "limit": limit,
        "detail": detail,
    }


def _all_selected(selected: list[dict], predicate) -> tuple[bool, str]:
    if not selected:
        return False, "no_selected_sequences"
    ok = all(predicate(row) for row in selected)
    return ok, "checked"


def build_audit(
    *,
    cfg: SelectConfig,
    load_report: dict,
    known: list[tuple[str, str]],
    annotated: list[dict],
    passed: list[dict],
    redundant: list[dict],
    selected: list[dict],
    quota_report: dict,
    cache: IdentityCache,
    gate_active: bool,
    violations: list[dict],
) -> dict:
    n = len(selected)
    seq_ok, seq_status = _all_selected(
        selected,
        lambda row: cfg.min_len <= len(row["sequence"]) <= cfg.max_len,
    )
    aa_ok, aa_status = _all_selected(
        selected,
        lambda row: set(row["sequence"]).issubset(STANDARD_AAS) and "/" not in row["sequence"] and ":" not in row["sequence"],
    )
    single_ok, single_status = _all_selected(
        selected,
        lambda row: all(ch not in row["sequence"] for ch in "/:|"),
    )
    his_ok, his_status = _all_selected(selected, lambda row: HIS_TAG_RE.search(row["sequence"]) is None)
    fc_ok, fc_status = _all_selected(selected, lambda row: not any(m in row["sequence"] for m in FC_MOTIFS))
    sig_ok, sig_status = _all_selected(selected, lambda row: not looks_like_signal_peptide(row["sequence"]))
    cys_ok, cys_status = _all_selected(selected, lambda row: row["feat"]["n_cys"] <= cfg.max_cys)
    ng_ok, ng_status = _all_selected(
        selected, lambda row: row["feat"]["n_NG"] + row["feat"]["n_NS"] <= cfg.max_ng_ns
    )
    dg_ok, dg_status = _all_selected(selected, lambda row: row["feat"]["n_DG"] <= cfg.max_dg)
    if cfg.enforce_pi_gravy:
        pi_ok, pi_status = _all_selected(
            selected, lambda row: cfg.pi_min <= row["feat"]["pI"] <= cfg.pi_max
        )
        gravy_ok, gravy_status = _all_selected(
            selected, lambda row: cfg.gravy_min <= row["feat"]["gravy"] <= cfg.gravy_max
        )
    else:
        pi_ok, pi_status = True, "gate_disabled"
        gravy_ok, gravy_status = True, "gate_disabled"

    if n == 0:
        nov_ok, nov_status = False, "no_selected_sequences"
        off_ok, off_status = False, "no_selected_sequences"
        max_ident = None
        max_any = None
        margin = None
        closest = ""
    else:
        max_ident = max(row["feat"]["max_known_identity"] for row in selected)
        max_any = max(row["feat"]["max_identity_any"] for row in selected)
        official_hit = max(row["feat"]["official_identity"] for row in selected)
        margin = cfg.official_identity - official_hit
        closest_row = max(selected, key=lambda row: row["feat"]["max_known_identity"])
        closest = closest_row["feat"]["closest_known"]
        nov_ok = all(row["feat"]["max_known_identity"] <= cfg.max_identity for row in selected)
        nov_status = "checked"
        off_ok = all(row["feat"]["official_identity"] <= cfg.official_identity for row in selected)
        off_status = "checked"

    internal = internal_identity(selected, cfg, cache)
    if n == 0:
        uniq_ok, uniq_status = False, "no_selected_sequences"
        dup_ok, dup_status = False, "no_selected_sequences"
    elif n == 1:
        uniq_ok, uniq_status = internal["unique_sequences"], "checked"
        dup_ok, dup_status = True, "single_sequence"
    else:
        uniq_ok = internal["unique_sequences"]
        uniq_status = "checked"
        dup_ok = len(internal["near_duplicates"]) == 0
        dup_status = "checked"

    geom_applicable = any(
        row["feat"]["glycan_dist"] is not None
        or row["feat"]["glycan_clashes"] is not None
        or row["feat"]["cterm_dist"] is not None
        or row["feat"]["epitope"] is not None
        for row in annotated
    )
    if not geom_applicable:
        gly_ok, gly_status = True, "column_absent"
        clash_ok, clash_status = True, "column_absent"
        ct_ok, ct_status = True, "column_absent"
        ep_ok, ep_status = True, "column_absent"
    elif n == 0:
        gly_ok, gly_status = False, "no_selected_sequences"
        clash_ok, clash_status = False, "no_selected_sequences"
        ct_ok, ct_status = False, "no_selected_sequences"
        ep_ok, ep_status = False, "no_selected_sequences"
    else:
        def _geom_ok(key, compare):
            used = [row for row in selected if row["feat"][key] is not None]
            if not used:
                return True, "column_absent_on_selected"
            return all(compare(row["feat"][key]) for row in used), "checked"

        gly_ok, gly_status = _geom_ok("glycan_dist", lambda v: v >= cfg.min_glycan_ca_dist)
        clash_ok, clash_status = _geom_ok("glycan_clashes", lambda v: v <= cfg.max_glycan_clashes)
        ct_ok, ct_status = _geom_ok("cterm_dist", lambda v: v >= cfg.min_cterm_ca_dist)
        ep_ok, ep_status = _geom_ok("epitope", lambda v: v >= cfg.min_epitope_contacts)

    if not gate_active and not cfg.require_esmfold2:
        esm_ok, esm_status = False, "column_absent"
    elif n == 0:
        esm_ok, esm_status = False, "no_selected_sequences"
    else:
        esm_ok = all(
            row["feat"]["esmfold2_ipsae"] is not None
            and row["feat"]["esmfold2_ipsae"] >= cfg.min_esmfold2_ipsae
            for row in selected
        )
        esm_status = "checked"

    unique_known = len({seq for _id, seq in known})
    rules = [
        _rule("n_le_20", "序列数不超过 20", n <= MAX_SUBMISSION, n, f"<={MAX_SUBMISSION}"),
        _rule("sequences_unique", "提交序列互异", uniq_ok, n if uniq_ok else "duplicate", "all distinct", uniq_status),
        _rule("length_40_100", "长度严格 40–100", seq_ok, _length_span(selected), f"{cfg.min_len}-{cfg.max_len}", seq_status),
        _rule("single_chain", "单链（无链分隔符）", single_ok, "single" if single_ok else "break", "no / : |", single_status),
        _rule("standard_aa", "仅 20 种标准氨基酸", aa_ok, "ACDEFGHIKLMNPQRSTVWY" if aa_ok else "nonstandard", "standard 20", aa_status),
        _rule("no_his_tag", "无 His-tag（H≥6）", his_ok, "none" if his_ok else "present", "no HHHHHH", his_status),
        _rule("no_fc", "无 Fc 融合片段", fc_ok, "none" if fc_ok else "present", "no IgG1 Fc motifs", fc_status),
        _rule("no_signal", "无信号肽", sig_ok, "none" if sig_ok else "present", "no leader peptide", sig_status),
        _rule(
            "novelty_safety",
            "原创性安全线 max identity ≤ 0.60（coverage ≥ 0.80）",
            nov_ok,
            None if max_ident is None else round(max_ident, 4),
            f"<={cfg.max_identity} at coverage>={cfg.min_coverage}",
            nov_status,
            closest,
        ),
        _rule(
            "novelty_official_margin",
            "官方红线 identity ≤ 0.70（coverage ≥ 0.80）及余量",
            off_ok,
            None if margin is None else round(margin, 4),
            f"margin to {cfg.official_identity} >= 0",
            off_status,
        ),
        _rule(
            "internal_no_full_duplicate",
            "内部无 coverage≥0.90 且 identity≥0.999 的重复",
            dup_ok,
            internal["near_duplicates"],
            f"identity<{cfg.duplicate_identity} or coverage<{cfg.duplicate_coverage}",
            dup_status,
        ),
        _rule(
            "internal_max_identity_reported",
            "内部两两最大 identity 已报告（>0.60 仅标记，不作为硬淘汰）",
            True if n >= 1 else False,
            internal["max_identity"],
            f"flag > {cfg.internal_identity_flag}",
            "checked" if n >= 1 else "no_selected_sequences",
            f"pairs above flag: {internal['n_above_flag']}",
        ),
        _rule("n_cys", "Cys 数目不超过配置上限", cys_ok, _feat_max(selected, "n_cys"), f"<={cfg.max_cys}", cys_status),
        _rule("ng_ns", "NG/NS 脱酰胺热点未过载", ng_ok, _feat_max_sum(selected, ("n_NG", "n_NS")), f"<={cfg.max_ng_ns}", ng_status),
        _rule("dg", "DG 异构热点未过载", dg_ok, _feat_max(selected, "n_DG"), f"<={cfg.max_dg}", dg_status),
        _rule("pi_window", "pI 位于配置窗口", pi_ok, _feat_span(selected, "pI"), f"{cfg.pi_min}-{cfg.pi_max}", pi_status),
        _rule("gravy_window", "GRAVY 位于配置窗口", gravy_ok, _feat_span(selected, "gravy"), f"{cfg.gravy_min}-{cfg.gravy_max}", gravy_status),
        _rule(
            "esmfold2_ipsae_gate",
            "官方门禁 esmfold2_ipsae_max 已执行",
            esm_ok,
            _feat_span(selected, "esmfold2_ipsae") if gate_active else "column_absent",
            f">={cfg.min_esmfold2_ipsae}",
            esm_status,
            "列不存在时不把单模型预览当作可提交结果" if esm_status == "column_absent" else "",
        ),
        _rule(
            "glycan_distance",
            "糖基化 CA 最近距离",
            gly_ok,
            _feat_span(selected, "glycan_dist"),
            f">={cfg.min_glycan_ca_dist} Å",
            gly_status,
        ),
        _rule(
            "glycan_clashes",
            "8 Å 糖基化冲突数",
            clash_ok,
            _feat_span(selected, "glycan_clashes"),
            f"<={cfg.max_glycan_clashes}",
            clash_status,
        ),
        _rule(
            "cterm_distance",
            "C 端 His-tag 区 CA 最近距离",
            ct_ok,
            _feat_span(selected, "cterm_dist"),
            f">={cfg.min_cterm_ca_dist} Å",
            ct_status,
        ),
        _rule(
            "epitope_contacts",
            "IL-7 表位接触数",
            ep_ok,
            _feat_span(selected, "epitope"),
            f">={cfg.min_epitope_contacts}",
            ep_status,
        ),
    ]

    warnings = []
    if cfg.dry_run:
        warnings.append("dry_run：产物只用于审计，不是竞赛上传包。")
    if n < cfg.top_n:
        warnings.append(f"入选 {n} 条，少于请求的 {cfg.top_n} 条。通过硬性规则的序列不足。")
    if esm_status == "column_absent":
        warnings.append("esmfold2_ipsae_max 列不存在，官方门禁未执行，submission_ready=false。")
    if internal["n_above_flag"]:
        warnings.append(
            f"有 {internal['n_above_flag']} 对入选序列 identity > {cfg.internal_identity_flag}。"
            "聚类阈值允许簇内保留 1–2 条时会出现这种情况。"
        )
    unmet = [route for route, ok in quota_report.get("met", {}).items() if not ok]
    if unmet:
        warnings.append("路线保底未补满: " + ", ".join(unmet))
    if cfg.max_per_cluster > 2:
        warnings.append("max_per_cluster > 2，多样性弱于建议的每簇 1–2 条。")
    present_models = [model for model in SCORE_MODELS if any(parse_float(row.get(f"{model}_ipsae_max")) is not None for row in annotated)]
    if present_models and set(present_models) != set(SCORE_MODELS):
        missing = [model for model in SCORE_MODELS if model not in present_models]
        warnings.append("打分模型不齐: 缺失 " + ", ".join(missing))

    hard_rule_ids = {
        "n_le_20", "sequences_unique", "length_40_100", "single_chain", "standard_aa",
        "no_his_tag", "no_fc", "no_signal", "novelty_safety", "novelty_official_margin",
        "internal_no_full_duplicate", "n_cys", "ng_ns", "dg", "pi_window", "gravy_window",
        "esmfold2_ipsae_gate", "glycan_distance", "glycan_clashes", "cterm_distance",
        "epitope_contacts",
    }
    preview_ids = hard_rule_ids - {"esmfold2_ipsae_gate"}
    by_id = {rule["id"]: rule for rule in rules}
    preview_consistent = n > 0 and all(by_id[rule_id]["pass"] for rule_id in preview_ids) and not violations
    submission_ready = preview_consistent and by_id["esmfold2_ipsae_gate"]["pass"] and esm_status == "checked"

    reason_counts = Counter()
    for row in annotated:
        if row.get("reject_reasons"):
            for reason in row["reject_reasons"]:
                reason_counts[reason] += 1
    for row in redundant:
        reason_counts["cluster_redundancy"] += 1
    dropped_dupes = int(load_report.get("n_sequence_dedup_dropped") or 0)
    if dropped_dupes:
        reason_counts["duplicate_sequence"] += dropped_dupes

    scopes = {"input": annotated, "hard_pass": passed, "selected": selected}
    model_cols = []
    for model in SCORE_MODELS:
        for suffix in ("ipsae_max", "iptm", "ipsae_b2t", "plddt_binder", "pae_inter"):
            model_cols.append(f"{model}_{suffix}")
    for extra in discover_model_columns(annotated):
        if extra not in model_cols:
            model_cols.append(extra)
    score_dist = {
        scope: {col: _column_summary(rows_in_scope, col) for col in model_cols}
        for scope, rows_in_scope in scopes.items()
    }
    rmsd_cols = list(RMSD_COLUMNS)
    for col in discover_model_columns(annotated):
        if col.startswith("rmsd_") and col not in rmsd_cols:
            rmsd_cols.append(col)
    rmsd_dist = {
        scope: {col: _column_summary(rows_in_scope, col) for col in rmsd_cols}
        for scope, rows_in_scope in scopes.items()
    }
    glycan_dist = {
        scope: {
            "min_glycan_ca_dist_worst": _feat_summary(rows_in_scope, "glycan_dist"),
            "n_glycan_clashes_8A_worst": _feat_summary(rows_in_scope, "glycan_clashes"),
            "min_cterm_ca_dist_worst": _feat_summary(rows_in_scope, "cterm_dist"),
            "n_il7_epitope_contacts_worst": _feat_summary(rows_in_scope, "epitope"),
        }
        for scope, rows_in_scope in scopes.items()
    }
    dev_dist = {
        scope: {
            key: _feat_summary(rows_in_scope, key)
            for key in ("length", "pI", "gravy", "n_cys", "n_NG", "n_NS", "n_DG")
        }
        for scope, rows_in_scope in scopes.items()
    }

    def route_counts(rows_in_scope: list[dict]) -> dict:
        return dict(Counter(row["route"] for row in rows_in_scope))

    selected_brief = [_brief(row) for row in selected]
    rejected_brief = [_brief(row, include_reasons=True) for row in annotated if row.get("reject_reasons")]
    redundant_brief = [_brief(row, include_reasons=True) for row in redundant]
    for item in redundant_brief:
        item["reasons"] = ["cluster_redundancy"]
    passer_ids = {row["design_id"] for row in selected}
    not_selected = []
    for row in passed:
        if row["design_id"] in passer_ids:
            continue
        if any(item["design_id"] == row["design_id"] for item in redundant):
            continue
        brief = _brief(row)
        brief["reasons"] = ["not_in_top_n"]
        not_selected.append(brief)

    return {
        "schema": "changjiang_top20_audit_v1",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dry_run": cfg.dry_run,
        "submission_ready": submission_ready,
        "preview_consistent": preview_consistent,
        "formula": FORMULA,
        "weights": {
            "w_calibrated": cfg.w_calibrated,
            "w_consensus": cfg.w_consensus,
            "w_gate": cfg.w_gate,
            "w_dg": cfg.w_dg,
            "w_sc": cfg.w_sc,
            "w_unsat": cfg.w_unsat,
            "w_liability": cfg.w_liability,
            "dg_scale": cfg.dg_scale,
            "min_esmfold2_ipsae": cfg.min_esmfold2_ipsae,
            "require_esmfold2": cfg.require_esmfold2,
            "esmfold2_gate_active": gate_active,
        },
        "inputs": load_report.get("inputs", []),
        "novelty_db": {
            "n_records": len(known),
            "n_unique_sequences": unique_known,
            "expected_records": cfg.expected_novelty_n,
            "count_matches_expected": len(known) == cfg.expected_novelty_n,
        },
        "funnel": {
            "n_input_rows": load_report.get("n_input_rows", len(annotated)),
            "n_id_conflicts": load_report.get("n_id_conflicts", 0),
            "n_sequence_dedup_dropped": load_report.get("n_sequence_dedup_dropped", 0),
            "n_after_dedup": len(annotated),
            "n_hard_pass": len(passed),
            "n_cluster_redundant": len(redundant),
            "n_cluster_kept": len(passed) - len(redundant),
            "n_selected": n,
            "top_n_requested": cfg.top_n,
        },
        "rejection_reason_counts": dict(reason_counts),
        "rules": rules,
        "route_distribution": {
            "input": route_counts(annotated),
            "hard_pass": route_counts(passed),
            "selected": route_counts(selected),
        },
        "route_quota": quota_report,
        "internal_identity": internal,
        "novelty_on_selected": {
            "max_identity_at_cov80": None if max_ident is None else round(max_ident, 4),
            "max_identity_any_coverage": None if max_any is None else round(max_any, 4),
            "official_margin_to_0.70": None if margin is None else round(margin, 4),
            "closest_known_at_cov80": closest,
            "safety_limit": cfg.max_identity,
            "official_limit": cfg.official_identity,
            "min_coverage": cfg.min_coverage,
        },
        "score_distributions": score_dist,
        "rmsd_distributions": rmsd_dist,
        "glycan_epitope_distributions": glycan_dist,
        "developability_distributions": dev_dist,
        "selected": selected_brief,
        "rejected": rejected_brief,
        "cluster_redundant": redundant_brief,
        "passed_not_selected": not_selected,
        "warnings": warnings,
        "selected_violations": violations,
        "submission_sha256": hashlib.sha256(
            "\n".join(f"{row['design_id']}\t{row['sequence']}" for row in selected).encode()
        ).hexdigest(),
        "cluster_id": cfg.cluster_id,
        "max_per_cluster": cfg.max_per_cluster,
    }


def _length_span(rows: list[dict]):
    if not rows:
        return None
    lengths = [len(row["sequence"]) for row in rows]
    return {"min": min(lengths), "max": max(lengths)}


def _feat_span(rows: list[dict], key: str):
    values = []
    for row in rows:
        value = row["feat"].get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and not (isinstance(value, float) and math.isnan(value)):
            values.append(float(value))
    if not values:
        return None
    return {"min": round(min(values), 4), "max": round(max(values), 4)}


def _feat_max(rows: list[dict], key: str):
    span = _feat_span(rows, key)
    if span is None:
        return None
    return span["max"]


def _feat_max_sum(rows: list[dict], keys: tuple[str, ...]):
    if not rows:
        return None
    return max(sum(row["feat"][key] for key in keys) for row in rows)


def _brief(row: dict, include_reasons: bool = False) -> dict:
    feat = row["feat"]
    out = {
        "design_id": row["design_id"],
        "route": row["route"],
        "length": len(row["sequence"]),
        "sequence": row["sequence"],
        "rank": row.get("rank"),
        "cluster_index": row.get("cluster_index"),
        "rank_score": _round(feat["rank_score"], 6),
        "rank_core": _round(feat.get("rank_core")),
        "rank_core_source": feat.get("rank_core_source", ""),
        "calibrated_score": _round(feat.get("calibrated")),
        "consensus": _round(feat["consensus"]),
        "consensus_source": feat["consensus_source"],
        "esmfold2_ipsae_max": _round(feat["esmfold2_ipsae"]),
        "max_known_identity": _round(feat["max_known_identity"]),
        "matched_coverage": _round(feat["matched_coverage"]),
        "closest_known": feat["closest_known"],
        "official_margin": _round(feat["official_margin"]),
        "max_identity_any": _round(feat["max_identity_any"]),
        "pI": _round(feat["pI"], 3),
        "gravy": _round(feat["gravy"], 3),
        "n_cys": feat["n_cys"],
        "n_NG": feat["n_NG"],
        "n_NS": feat["n_NS"],
        "n_DG": feat["n_DG"],
        "glycan_ca_dist": _round(feat["glycan_dist"], 2),
        "glycan_clashes": feat["glycan_clashes"],
        "cterm_ca_dist": _round(feat["cterm_dist"], 2),
        "epitope_contacts": feat["epitope"],
        "dG_separated": _round(feat["dG"], 3),
        "sc_value": _round(feat["sc"], 3),
        "delta_unsatHbonds": _round(feat["unsat"], 3),
    }
    if include_reasons:
        out["reasons"] = list(row.get("reject_reasons") or [])
    return out


def render_markdown(audit: dict) -> str:
    lines = []
    ready = "是" if audit["submission_ready"] else "否"
    preview = "是" if audit["preview_consistent"] else "否"
    lines.append("# 长江杯 minibinder Top-20 合规审计")
    lines.append("")
    lines.append(f"- 生成时间（UTC）：{audit['generated_at']}")
    lines.append(f"- dry_run：{audit['dry_run']}")
    lines.append(f"- 预览集自身一致（不含官方 ESMFold2 门禁）：{preview}")
    lines.append(f"- 可以提交（submission_ready）：{ready}")
    lines.append(f"- 提交序列 sha256：`{audit['submission_sha256']}`")
    lines.append("")
    lines.append("## 排序公式")
    lines.append("")
    lines.append(f"`{audit['formula']}`")
    lines.append("")
    weights = audit["weights"]
    lines.append(
        "- 权重："
        f"calibrated={weights['w_calibrated']}, consensus_fallback={weights['w_consensus']}, "
        f"gate={weights['w_gate']}, dG={weights['w_dg']}, sc={weights['w_sc']}, "
        f"unsat={weights['w_unsat']}, liability={weights['w_liability']}, "
        f"dg_scale={weights['dg_scale']}, min_esmfold2_ipsae={weights['min_esmfold2_ipsae']}"
    )
    lines.append(
        "- ESMFold2 门禁状态："
        + ("已执行" if weights["esmfold2_gate_active"] else "未执行（列缺失，且未设置 --require_esmfold2）")
    )
    lines.append("")
    lines.append("## 硬性规则")
    lines.append("")
    lines.append("| 规则 | 结果 | 状态 | 观测 | 阈值 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for rule in audit["rules"]:
        mark = "通过" if rule["pass"] else "未通过"
        observed = json.dumps(rule["observed"], ensure_ascii=False) if isinstance(rule["observed"], (dict, list)) else rule["observed"]
        lines.append(
            f"| {rule['title']} | {mark} | {rule['status']} | {observed} | {rule['limit']} |"
        )
    lines.append("")
    lines.append("## 过滤漏斗")
    lines.append("")
    for key, value in audit["funnel"].items():
        lines.append(f"- {key}: {value}")
    lines.append("")
    lines.append("## 淘汰原因计数")
    lines.append("")
    if audit["rejection_reason_counts"]:
        for key, value in sorted(audit["rejection_reason_counts"].items()):
            lines.append(f"- {key}: {value}")
    else:
        lines.append("- 无")
    lines.append("")
    lines.append("## 路线来源")
    lines.append("")
    lines.append(f"- 输入：{json.dumps(audit['route_distribution']['input'], ensure_ascii=False)}")
    lines.append(f"- 硬性通过：{json.dumps(audit['route_distribution']['hard_pass'], ensure_ascii=False)}")
    lines.append(f"- 入选：{json.dumps(audit['route_distribution']['selected'], ensure_ascii=False)}")
    lines.append(f"- 配额：{json.dumps(audit['route_quota'], ensure_ascii=False)}")
    lines.append("")
    nov = audit["novelty_on_selected"]
    lines.append("## 原创性")
    lines.append("")
    lines.append(f"- 新颖性库记录数：{audit['novelty_db']['n_records']}（期望 {audit['novelty_db']['expected_records']}，唯一序列 {audit['novelty_db']['n_unique_sequences']}）")
    lines.append(f"- 入选集在 coverage≥0.80 下的最大 identity：{nov['max_identity_at_cov80']}")
    lines.append(f"- 入选集任意 coverage 下的最大 identity：{nov['max_identity_any_coverage']}")
    lines.append(f"- 相对官方 0.70 红线的余量：{nov['official_margin_to_0.70']}")
    lines.append(f"- coverage≥0.80 下最近的公开序列：{nov['closest_known_at_cov80'] or '无'}")
    lines.append("")
    internal = audit["internal_identity"]
    lines.append("## 内部去冗余")
    lines.append("")
    lines.append(f"- 配对数：{internal['n_pairs']}")
    lines.append(f"- 最大两两 identity：{internal['max_identity']}")
    lines.append(f"- 最大配对：{json.dumps(internal['max_pair'], ensure_ascii=False)}")
    lines.append(f"- identity > {internal['flag_threshold']} 的配对数：{internal['n_above_flag']}")
    lines.append(f"- 聚类阈值 cluster_id={audit['cluster_id']}，每簇最多 {audit['max_per_cluster']} 条")
    lines.append("")
    lines.append("## 三模型打分与 RMSD")
    lines.append("")
    lines.append(_dist_section(audit["score_distributions"]))
    lines.append("")
    lines.append("### 跨模型 binder CA RMSD")
    lines.append("")
    lines.append(_dist_section(audit["rmsd_distributions"]))
    lines.append("")
    lines.append("## 糖基化、C 端距离与表位接触")
    lines.append("")
    lines.append("几何量在多模型同时存在时取最保守值：距离取最小，冲突数取最大，表位接触取最小。列缺失则该门禁不生效。")
    lines.append("")
    lines.append(_dist_section(audit["glycan_epitope_distributions"]))
    lines.append("")
    lines.append("## 可开发性")
    lines.append("")
    lines.append(_dist_section(audit["developability_distributions"]))
    lines.append("")
    lines.append("## 警告")
    lines.append("")
    if audit["warnings"]:
        for warning in audit["warnings"]:
            lines.append(f"- {warning}")
    else:
        lines.append("- 无")
    lines.append("")
    lines.append("## 入选列表")
    lines.append("")
    if not audit["selected"]:
        lines.append("无序列通过当前硬性规则。")
    else:
        lines.append("| rank | design_id | route | L | rank_score | consensus | max_identity | pI | GRAVY | glycan_A | epitope |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in audit["selected"]:
            lines.append(
                f"| {row['rank']} | {row['design_id']} | {row['route']} | {row['length']} | "
                f"{row['rank_score']} | {row['consensus']} | {row['max_known_identity']} | "
                f"{row['pI']} | {row['gravy']} | {row['glycan_ca_dist']} | {row['epitope_contacts']} |"
            )
    lines.append("")
    return "\n".join(lines) + "\n"


def _dist_section(block: dict) -> str:
    lines = []
    for scope, metrics in block.items():
        lines.append(f"### {scope}")
        lines.append("")
        lines.append("| 指标 | 状态 | n | min | median | max |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for name, summary in metrics.items():
            lines.append(
                f"| {name} | {summary.get('status')} | {summary.get('n', 0)} | "
                f"{summary.get('min', '')} | {summary.get('median', '')} | {summary.get('max', '')} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def _detailed_row(row: dict) -> dict:
    feat = row["feat"]
    return {
        "design_id": row["design_id"],
        "rank": row.get("rank", ""),
        "route": row["route"],
        "cluster_index": row.get("cluster_index", ""),
        "cluster_rep": row.get("cluster_rep", ""),
        "identity_to_rep": row.get("identity_to_rep", ""),
        "sequence": row["sequence"],
        "length": len(row["sequence"]),
        "rank_score": _round(feat["rank_score"], 6),
        "calibrated_score": _blank(feat.get("calibrated")),
        "rank_core_source": feat.get("rank_core_source", ""),
        "consensus_score": _round(feat["consensus"]),
        "consensus_source": feat["consensus_source"],
        "esmfold2_ipsae_max": _blank(feat["esmfold2_ipsae"]),
        "protenix_ipsae_max": _blank(parse_float(row.get("protenix_ipsae_max"))),
        "boltz2_ipsae_max": _blank(parse_float(row.get("boltz2_ipsae_max"))),
        "esmfold2_iptm": _blank(parse_float(row.get("esmfold2_iptm"))),
        "protenix_iptm": _blank(parse_float(row.get("protenix_iptm"))),
        "boltz2_iptm": _blank(parse_float(row.get("boltz2_iptm"))),
        "mean_ipsae_all": _blank(parse_float(row.get("mean_ipsae_all"))),
        "mean_iptm_all": _blank(parse_float(row.get("mean_iptm_all"))),
        "composite_score": _blank(parse_float(row.get("composite_score"))),
        "rmsd_esm_ptx": _blank(parse_float(row.get("rmsd_esm_ptx"))),
        "rmsd_esm_btz": _blank(parse_float(row.get("rmsd_esm_btz"))),
        "rmsd_ptx_btz": _blank(parse_float(row.get("rmsd_ptx_btz"))),
        "min_glycan_ca_dist": _blank(feat["glycan_dist"]),
        "n_glycan_clashes_8A": _blank(feat["glycan_clashes"]),
        "min_cterm_ca_dist": _blank(feat["cterm_dist"]),
        "n_il7_epitope_contacts": _blank(feat["epitope"]),
        "n_cys": feat["n_cys"],
        "pI": _round(feat["pI"], 4),
        "gravy": feat["gravy"],
        "n_NG": feat["n_NG"],
        "n_NS": feat["n_NS"],
        "n_DG": feat["n_DG"],
        "n_deamidation": feat["n_deamidation"],
        "n_isomerization": feat["n_isomerization"],
        "max_known_identity": _round(feat["max_known_identity"]),
        "matched_coverage": _round(feat["matched_coverage"]),
        "closest_known": feat["closest_known"],
        "official_margin": _round(feat["official_margin"]),
        "max_identity_any": _round(feat["max_identity_any"]),
        "dG_separated": _blank(feat["dG"]),
        "sc_value": _blank(feat["sc"]),
        "delta_unsatHbonds": _blank(feat["unsat"]),
    }


def _blank(value):
    rounded = _round(value, 4) if isinstance(value, float) else value
    return "" if rounded is None else rounded


DETAILED_FIELDS = list(_detailed_row({
    "design_id": "",
    "route": "",
    "sequence": "A",
        "feat": {
        "rank_score": 0.0, "consensus": 0.0, "consensus_source": "",
        "calibrated": None, "rank_core": 0.0, "rank_core_source": "",
        "esmfold2_ipsae": None, "glycan_dist": None, "glycan_clashes": None,
        "cterm_dist": None, "epitope": None, "n_cys": 0, "pI": 0.0, "gravy": 0.0,
        "n_NG": 0, "n_NS": 0, "n_DG": 0, "n_deamidation": 0, "n_isomerization": 0,
        "max_known_identity": 0.0, "matched_coverage": 0.0, "closest_known": "",
        "official_margin": 0.0, "max_identity_any": 0.0, "dG": None, "sc": None, "unsat": None,
    },
}).keys())


def write_outputs(out_dir: Path, selected: list[dict], rejected: list[dict], audit: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    sub_path = out_dir / "submission_top20.csv"
    with sub_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["design_id", "sequence"])
        writer.writeheader()
        for row in selected:
            writer.writerow({"design_id": row["design_id"], "sequence": row["sequence"]})

    det_path = out_dir / "top20_detailed.csv"
    with det_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DETAILED_FIELDS)
        writer.writeheader()
        for row in selected:
            writer.writerow(_detailed_row(row))

    fasta_path = out_dir / "submission_top20.fasta"
    chunks = []
    for row in selected:
        seq = row["sequence"]
        wrapped = "\n".join(seq[i:i + 60] for i in range(0, len(seq), 60))
        chunks.append(f">{row['design_id']}\n{wrapped}\n")
    fasta_path.write_text("".join(chunks))

    rej_path = out_dir / "rejected.csv"
    with rej_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["design_id", "route", "reasons", "rank_score", "max_known_identity", "closest_known", "sequence"],
        )
        writer.writeheader()
        for row in rejected:
            feat = row["feat"]
            writer.writerow({
                "design_id": row["design_id"],
                "route": row["route"],
                "reasons": ";".join(row.get("reject_reasons") or []),
                "rank_score": _round(feat["rank_score"], 6),
                "max_known_identity": _round(feat["max_known_identity"]),
                "closest_known": feat["closest_known"],
                "sequence": row["sequence"],
            })

    (out_dir / "audit_report.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    (out_dir / "audit_report.md").write_text(render_markdown(audit))


def run_selection(
    rows: list[dict],
    known: list[tuple[str, str]],
    cfg: SelectConfig,
    load_report: dict | None = None,
) -> dict:
    """Annotate, hard-filter, cluster, and pick at most 20 sequences.

    ``rows`` may be raw CSV dicts or already merged records. ``known`` is the
    public novelty set as ``(id, sequence)`` pairs.
    """
    cfg.validate()
    cache = IdentityCache()
    if load_report is None:
        load_report = {
            "inputs": [],
            "n_input_rows": len(rows),
            "n_id_conflicts": 0,
            "n_sequence_dedup_dropped": 0,
        }
    else:
        load_report = dict(load_report)
    annotated = annotate_rows(rows, known, cfg, cache)
    unique_rows: list[dict] = []
    seen: dict[str, dict] = {}
    duplicate_rows: list[dict] = []
    for row in annotated:
        prev = seen.get(row["sequence"])
        if prev is None:
            seen[row["sequence"]] = row
            unique_rows.append(row)
            continue
        replace = row["feat"]["rank_score"] > prev["feat"]["rank_score"] or (
            row["feat"]["rank_score"] == prev["feat"]["rank_score"] and row["design_id"] < prev["design_id"]
        )
        if replace:
            prev["reject_reasons"] = ["duplicate_sequence"]
            duplicate_rows.append(prev)
            seen[row["sequence"]] = row
            unique_rows[unique_rows.index(prev)] = row
        else:
            row["reject_reasons"] = ["duplicate_sequence"]
            duplicate_rows.append(row)
    annotated = unique_rows
    load_report["n_sequence_dedup_dropped"] = load_report.get("n_sequence_dedup_dropped", 0) + len(duplicate_rows)
    gate_active = cfg.require_esmfold2 or any(row["feat"]["esmfold2_ipsae"] is not None for row in annotated)
    passed = []
    rejected = []
    for row in annotated:
        reasons = hard_reasons(row, cfg, gate_active)
        row["reject_reasons"] = reasons
        if reasons:
            rejected.append(row)
        else:
            passed.append(row)
    rejected.extend(duplicate_rows)
    diversified, redundant = greedy_cluster(passed, cfg, cache)
    selected, quota_report = select_with_quotas(diversified, cfg, cache)
    violations = []
    for row in selected:
        again = hard_reasons(row, cfg, gate_active)
        if again:
            violations.append({"design_id": row["design_id"], "reasons": again})
        if _near_duplicate(row, [other for other in selected if other is not row], cfg, cache):
            violations.append({"design_id": row["design_id"], "reasons": ["internal_near_duplicate"]})
    if len(selected) > MAX_SUBMISSION:
        violations.append({"design_id": "*", "reasons": ["more_than_20"]})
    if len({row["sequence"] for row in selected}) != len(selected):
        violations.append({"design_id": "*", "reasons": ["duplicate_sequence_in_selection"]})
    audit = build_audit(
        cfg=cfg,
        load_report=load_report,
        known=known,
        annotated=annotated,
        passed=passed,
        redundant=redundant,
        selected=selected,
        quota_report=quota_report,
        cache=cache,
        gate_active=gate_active,
        violations=violations,
    )
    return {
        "selected": selected,
        "rejected": rejected,
        "redundant": redundant,
        "passed": passed,
        "audit": audit,
        "violations": violations,
        "gate_active": gate_active,
    }


def parse_route_quota(text: str) -> dict[str, int]:
    quotas: dict[str, int] = {}
    if not text or not str(text).strip():
        return quotas
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" in part:
            key, value = part.split("=", 1)
        elif ":" in part:
            key, value = part.split(":", 1)
        else:
            raise argparse.ArgumentTypeError(f"route quota entry must be name=N, got {part}")
        key = key.strip()
        quota = int(value.strip())
        if quota < 0:
            raise argparse.ArgumentTypeError("route quota cannot be negative")
        quotas[key] = quota
    return quotas


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Cluster a multi-route IL-7Rα minibinder pool and write a compliant top-20 submission.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--scores", nargs="+", required=True, help="One or more candidate score CSVs")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--novelty_dir", default=str(ROOT / "data" / "novelty_db"))
    parser.add_argument("--expected_novelty_n", type=int, default=EXPECTED_NOVELTY_N)
    parser.add_argument("--top_n", type=int, default=20)
    parser.add_argument("--max_identity", type=float, default=0.60, help="Internal novelty safety line")
    parser.add_argument("--min_coverage", type=float, default=0.80)
    parser.add_argument("--cluster_id", type=float, default=0.50, help="Greedy cluster identity, e.g. 0.55")
    parser.add_argument("--max_per_cluster", type=int, default=1, help="Keep 1 or 2 sequences per cluster")
    parser.add_argument("--min_per_route", type=int, default=0, help="Minimum picks for every route that survived filters")
    parser.add_argument("--max_per_route", type=int, default=0, help="0 means no per-route cap")
    parser.add_argument("--route_quota", type=parse_route_quota, default={}, help="name=N pairs, comma-separated")
    parser.add_argument("--route_from_stem", action="store_true", help="Use each CSV file stem as route when route is empty")
    parser.add_argument("--default_route", default="")
    parser.add_argument("--max_cys", type=int, default=0)
    parser.add_argument("--max_ng_ns", type=int, default=2)
    parser.add_argument("--max_dg", type=int, default=1)
    parser.add_argument("--pi_min", type=float, default=4.0)
    parser.add_argument("--pi_max", type=float, default=9.5)
    parser.add_argument("--gravy_min", type=float, default=-1.5)
    parser.add_argument("--gravy_max", type=float, default=0.5)
    parser.add_argument("--no_pi_gravy_gate", action="store_true")
    parser.add_argument("--min_glycan_ca_dist", type=float, default=10.0)
    parser.add_argument("--max_glycan_clashes", type=int, default=0)
    parser.add_argument("--min_cterm_ca_dist", type=float, default=20.0)
    parser.add_argument("--min_epitope_contacts", type=int, default=6)
    parser.add_argument(
        "--min_esmfold2_ipsae",
        type=float,
        default=0.0,
        help="Floor on esmfold2_ipsae_max when that column exists. Default 0.0 does not invent an unpublished cutoff.",
    )
    parser.add_argument("--require_esmfold2", action="store_true", help="Drop rows that lack esmfold2_ipsae_max")
    parser.add_argument("--w_calibrated", type=float, default=1.0, help="Weight on calibrated_score (or its recomputed neural core)")
    parser.add_argument("--w_consensus", type=float, default=1.0, help="Weight used only when no calibrated neural core is available")
    parser.add_argument("--w_gate", type=float, default=0.0, help="Extra weight on esmfold2_ipsae_max. Default 0 because calibrated_score already includes it")
    parser.add_argument("--w_dg", type=float, default=0.15, help="Weight on clip(-pyr_dG_separated / dg_scale, 0, 1.5)")
    parser.add_argument("--w_sc", type=float, default=0.25, help="Weight on pyr_sc_value (0 when the column is missing)")
    parser.add_argument("--w_unsat", type=float, default=0.0, help="Optional unsatisfied-Hbond term. Default 0 after the 42-design retest")
    parser.add_argument("--w_liability", type=float, default=0.015, help="Penalty per NG/NS/DG motif")
    parser.add_argument("--dg_scale", type=float, default=60.0, help="Scale for -dG before clipping to [0, 1.5]")
    parser.add_argument("--dry_run", action="store_true", help="Run every check and write outputs, labeled as not a submission upload")
    return parser


def config_from_args(args: argparse.Namespace) -> SelectConfig:
    cfg = SelectConfig(
        top_n=args.top_n,
        max_identity=args.max_identity,
        min_coverage=args.min_coverage,
        cluster_id=args.cluster_id,
        max_per_cluster=args.max_per_cluster,
        min_per_route=args.min_per_route,
        max_per_route=args.max_per_route,
        route_quota=dict(args.route_quota or {}),
        max_cys=args.max_cys,
        max_ng_ns=args.max_ng_ns,
        max_dg=args.max_dg,
        pi_min=args.pi_min,
        pi_max=args.pi_max,
        gravy_min=args.gravy_min,
        gravy_max=args.gravy_max,
        enforce_pi_gravy=not args.no_pi_gravy_gate,
        min_glycan_ca_dist=args.min_glycan_ca_dist,
        max_glycan_clashes=args.max_glycan_clashes,
        min_cterm_ca_dist=args.min_cterm_ca_dist,
        min_epitope_contacts=args.min_epitope_contacts,
        min_esmfold2_ipsae=args.min_esmfold2_ipsae,
        require_esmfold2=args.require_esmfold2,
        w_calibrated=args.w_calibrated,
        w_consensus=args.w_consensus,
        w_gate=args.w_gate,
        w_dg=args.w_dg,
        w_sc=args.w_sc,
        w_unsat=args.w_unsat,
        w_liability=args.w_liability,
        dg_scale=args.dg_scale,
        default_route=args.default_route,
        route_from_stem=args.route_from_stem,
        dry_run=args.dry_run,
        expected_novelty_n=args.expected_novelty_n,
    )
    cfg.validate()
    return cfg


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = config_from_args(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    novelty_dir = Path(args.novelty_dir)
    known = load_novelty_db(novelty_dir)
    if len(known) != cfg.expected_novelty_n:
        print(
            f"ERROR: novelty db has {len(known)} sequences, expected {cfg.expected_novelty_n}.",
            file=sys.stderr,
        )
        return 1
    rows, load_report = load_candidate_table([Path(p) for p in args.scores], cfg)
    result = run_selection(rows, known, cfg, load_report)
    if result["violations"]:
        print("ERROR: selected set violates a hard rule:", result["violations"], file=sys.stderr)
        return 1
    out_dir = Path(args.out_dir)
    redundant_for_csv = []
    for row in result["redundant"]:
        tagged = dict(row)
        tagged["reject_reasons"] = ["cluster_redundancy"]
        redundant_for_csv.append(tagged)
    write_outputs(out_dir, result["selected"], result["rejected"] + redundant_for_csv, result["audit"])
    audit = result["audit"]
    mode = "DRY RUN" if cfg.dry_run else "RUN"
    print(
        f"[{mode}] input={audit['funnel']['n_input_rows']} "
        f"dedup={audit['funnel']['n_after_dedup']} "
        f"hard_pass={audit['funnel']['n_hard_pass']} "
        f"selected={audit['funnel']['n_selected']} "
        f"submission_ready={audit['submission_ready']} "
        f"novelty_db={len(known)}"
    )
    print(f"[{mode}] wrote {out_dir}")
    if cfg.dry_run:
        print("[DRY RUN] Outputs are audit artifacts, not a competition upload.")
    if not audit["submission_ready"]:
        print("[WARN] submission_ready=false. See audit_report.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
