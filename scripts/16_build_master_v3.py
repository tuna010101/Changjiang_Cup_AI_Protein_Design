#!/usr/bin/env python3
"""Build the CPU-only Master Leaderboard v3 from official ESMFold2 + ipSAE tables.

Missing inputs are skipped. This process never imports torch and never
allocates GPU memory. Novelty still uses the check_novelty.py global alignment
(coverage >= 0.80). Clustering does not: two designs share a cluster only when
global_identity = exact_matches / max(len(a), len(b)) is >= 0.50. That identity
comes from Bio.Align.PairwiseAligner(mode="global", match_score=1, mismatch_score=0,
open_gap_score=-2, extend_gap_score=-0.5).

physics_score = 0.70*ipSAE + 0.30*ipTM + 0.25*sc + 0.15*clip(-dG/60, 0, 1.5)
esmf_pre_score = 0.70*ipSAE + 0.30*ipTM

FastRelax tables under runs/pyrosetta_v3_*/ are joined automatically, including
runs/pyrosetta_v3_morning23/ and runs/pyrosetta_v3_b3_all/. Orthogonal scores prefer
runs/orthogonal_master_v3_top40/orthogonal_summary.csv, then fill
orthogonal_morning_stars, orthogonal_pxdesign_b3 and orthogonal_wave4_expand.
Chai-1 from chai1_*/chai1_summary.csv, those orthogonal directories, and
chai1_wave4_expand contributes
chai1_iptm, chai1_ptm and chai1_aggregate_score only. NetSolP and VenusG from
runs/cloud_submissions_nov25/ are joined by design_id. None of Chai-1, NetSolP,
or VenusG enters physics_score.
"""

from __future__ import annotations

import csv
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

ROOT = Path("/root/autodl-tmp/changjiang")
sys.path.insert(0, str(ROOT / "scripts"))

from ipsae_utils import compute_sequence_developability  # noqa: E402

STANDARD_AAS = set("ACDEFGHIKLMNPQRSTVWY")
OUT_DIR = ROOT / "runs" / "master_leaderboard_v3"
NOVELTY_DIR = ROOT / "data" / "novelty_db"
IDENTITY_CLUSTER = 0.50
MIN_COVERAGE = 0.80
SAFETY_IDENTITY = 0.60
OFFICIAL_IDENTITY = 0.70
MIN_LEN = 40
MAX_LEN = 100
FASTRELAX_IPSAE = 0.78
TOP_N = 40
TOP_CLUSTER_REPS = 32
TOP_RUNNERS = 8
CLEAN_PHYSICS_MARGIN = 0.025
CLEAN_HYDRO_MAX = 5
CLEAN_SAP_MAX = 0.55
CLEAN_PI_MAX = 7.5
MUST_SPLIT_IDS = (
    "boltz2_core_L96_b011_r0__ng_8",
    "boltz2_core_L80_b002_r0__ng_14",
    "il7ra_core_l79_s398192_mpnn1",
    "il7ra_core_L68_rank_99__fd_5",
    "il7ra_wide_L80_rank_1__ssm_1",
    "il7ra_wide_L92_rank_77__ssm_4",
    "il7ra_core_L68_rank_35__hot2_2",
)

# Original v2 pools, then the new pools. Extra esmfold2_* summaries are discovered.
NAMED_POOLS = [
    ("pxdesign_b1", "runs/esmfold2_pxdesign_b1/esmfold2_summary.csv", "PXDesign B1", False),
    ("pxdesign_b2", "runs/esmfold2_pxdesign_b2/esmfold2_summary.csv", "PXDesign B2", False),
    ("bindcraft_core", "runs/esmfold2_bindcraft_core/esmfold2_summary.csv", "BindCraft Core", False),
    ("mosaic_boltz2_core", "runs/esmfold2_mosaic_boltz2/esmfold2_summary.csv", "Mosaic-Boltz2", False),
    ("boltzgen", "runs/esmfold2_boltzgen/esmfold2_summary.csv", "BoltzGen", False),
    ("mosaic_protenix", "runs/esmfold2_mosaic_protenix/esmfold2_summary.csv", "Mosaic-Protenix", False),
    ("mosaic_boltz2_wide", "runs/esmfold2_mosaic_boltz2_wide/esmfold2_summary.csv", "Mosaic-Boltz2 Wide", True),
    ("directed_evo_all", "runs/esmfold2_directed_evo_all/esmfold2_summary.csv", "Directed Evolution", True),
    ("rfd3", "runs/esmfold2_rfd3/esmfold2_summary.csv", "RFdiffusion3", True),
    ("pxdesign_b1_rest360", "runs/esmfold2_pxdesign_b1_rest360/esmfold2_summary.csv", "PXDesign B1 rest360", True),
    ("bindcraft_wide", "runs/esmfold2_bindcraft_wide/esmfold2_summary.csv", "BindCraft Wide", True),
    ("bindcraft_wide_batch3", "runs/esmfold2_bindcraft_wide_batch3/esmfold2_summary.csv", "BindCraft Wide Batch 3", True),
    ("pxdesign_b3", "runs/esmfold2_pxdesign_b3/esmfold2_summary.csv", "PXDesign B3", True),
]

V2_POOL_KEYS = {key for key, _rel, _route, is_new in NAMED_POOLS if not is_new}

FASTA_GLOBS = [
    "runs/gen_pxdesign/*.fasta",
    "runs/gen_mosaic_protenix/*.fasta",
    "runs/gen_mosaic_boltz2/*.fasta",
    "runs/gen_mosaic_boltz2_wide/*.fasta",
    "runs/gen_boltzgen/*.fasta",
    "runs/gen_rfd3/*.fasta",
    "runs/directed_evo_*/*.fasta",
    "runs/esmfold2_*/*.fasta",
    "runs/master_leaderboard/*.fasta",
]

BINDCRAFT_TABLES = [
    (ROOT / ".." / "autodl-cloud" / "changjiang_sync" / "bindcraft_core" / "final_design_stats.csv", "Accepted"),
    (Path("/root/autodl-cloud/changjiang_sync/bindcraft_core/final_design_stats.csv"), "Accepted"),
    (Path("/root/autodl-cloud/changjiang_sync/bindcraft_wide/final_design_stats.csv"), "Accepted"),
    (Path("/root/autodl-cloud/changjiang_sync/bindcraft_core/mpnn_design_stats.csv"), "Rejected"),
    (Path("/root/autodl-cloud/changjiang_sync/bindcraft_wide/mpnn_design_stats.csv"), "Rejected"),
]

DEV_KEEP = (
    "net_charge_pH74",
    "pI",
    "gravy",
    "instability_index",
    "max_hydro_run",
    "monomer_ref2015_per_res",
    "monomer_sap_total",
    "monomer_sap_per_res",
    "monomer_sap_max_res",
    "monomer_buried_unsat",
    "surface_hydrophobic_frac",
    "packstat",
    "a3d_avg_score",
    "a3d_max_score",
)

ALL_FIELDS = [
    "design_id", "route", "pool", "source_pools", "source_csv", "duplicate_ids", "n_duplicates",
    "length", "sequence",
    "esmfold2_ipsae", "esmfold2_iptm", "esmfold2_ptm", "esmfold2_plddt_binder",
    "esmfold2_pae_inter", "n_il7_epitope_contacts", "min_glycan_ca_dist", "n_glycan_clashes_8A",
    "cys_count", "n_NG", "n_NS", "n_DG", "n_NXS", "n_NXT", "n_nxst", "chem_hotspot_count",
    "pass_length_40_100", "pass_0cys", "valid_aa",
    "max_known_identity_cov80", "matched_cov", "closest_known", "safety_pass", "official_pass",
    "known_db_size",
    "esmf_pre_score", "has_fastrelax", "fastrelax_source",
    "pyr_sc_value", "pyr_dG", "pyr_unsat_hbonds", "pyr_dSASA", "pyr_hbonds_int",
    "neural_term", "sc_term", "dg_term", "physics_score",
    "cluster_id", "cluster_rep_id",
    "bindcraft_status",
    "protenix_ipsae_max", "protenix_iptm", "boltz2_ipsae_max", "boltz2_iptm", "orthogonal_source",
    "chai1_iptm", "chai1_ptm", "chai1_aggregate_score",
    "dev_net_charge_pH74", "dev_pI", "dev_gravy", "dev_instability_index", "dev_max_hydro_run",
    "dev_monomer_ref2015_per_res", "dev_monomer_sap_per_res", "dev_monomer_buried_unsat",
    "dev_surface_hydrophobic_frac", "dev_source",
    "netsolp_solubility", "venusg_sol_class", "venusg_sol_conf", "venusg_tm_C", "venusg_fasta_match",
]

RANK_FIELDS = ["rank"] + ALL_FIELDS


def read_fasta(path: Path) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    name = None
    buf: list[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return items
    for line in text.splitlines():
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


def read_csv(path: Path) -> list[dict]:
    try:
        with path.open(newline="", encoding="utf-8", errors="replace") as handle:
            return list(csv.DictReader(handle))
    except OSError as exc:
        print(f"[skip] cannot read {path}: {exc}")
        return []


def fnum(value) -> float | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return number


def metric(row: dict, *names: str) -> float | None:
    for name in names:
        if name in row:
            number = fnum(row.get(name))
            if number is not None:
                return number
    return None


def fmt(value, digits: int = 4) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return ""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.{digits}f}"
    return str(value)


def clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for header, seq in records:
            handle.write(f">{header}\n{seq}\n")


def chem_hotspots(seq: str) -> dict:
    n_ng = seq.count("NG")
    n_ns = seq.count("NS")
    n_dg = seq.count("DG")
    n_nxs = 0
    n_nxt = 0
    for i in range(len(seq) - 2):
        if seq[i] == "N" and seq[i + 1] != "P":
            if seq[i + 2] == "S":
                n_nxs += 1
            elif seq[i + 2] == "T":
                n_nxt += 1
    n_nxst = n_nxs + n_nxt
    return {
        "n_NG": n_ng,
        "n_NS": n_ns,
        "n_DG": n_dg,
        "n_NXS": n_nxs,
        "n_NXT": n_nxt,
        "n_nxst": n_nxst,
        "chem_hotspot_count": n_ng + n_ns + n_dg + n_nxst,
        "cys_count": seq.count("C"),
    }


class Aligner:
    def __init__(self) -> None:
        self._aligner = None
        try:
            from Bio import Align
            aligner = Align.PairwiseAligner()
            aligner.mode = "global"
            aligner.match_score = 2.0
            aligner.mismatch_score = -1.0
            aligner.open_gap_score = -5.0
            aligner.extend_gap_score = -0.5
            self._aligner = aligner
        except ImportError:
            self._aligner = None
        self.cache: dict[tuple[str, str], tuple[float, float]] = {}

    def stats(self, s1: str, s2: str) -> tuple[float, float]:
        key = (s1, s2) if s1 <= s2 else (s2, s1)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        if self._aligner is not None:
            result = self._bio(s1, s2)
        else:
            result = self._dp(s1, s2)
        self.cache[key] = result
        return result

    def _bio(self, s1: str, s2: str) -> tuple[float, float]:
        aln = self._aligner.align(s1, s2)[0]
        matches = 0
        aligned = 0
        for (a0, a1), (b0, b1) in zip(*aln.aligned):
            seg = a1 - a0
            aligned += seg
            for i in range(seg):
                if s1[a0 + i] == s2[b0 + i]:
                    matches += 1
        return _ident_cov(matches, aligned, len(s1), len(s2))

    @staticmethod
    def _dp(s1: str, s2: str) -> tuple[float, float]:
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
                score = prev[j - 1] + (2 if c1 == s2[j - 1] else -1)
                up = prev[j] - 2
                left = row[j - 1] - 2
                if score >= up and score >= left:
                    row[j] = score
                    brow[j] = 0
                elif up >= left:
                    row[j] = up
                    brow[j] = 1
                else:
                    row[j] = left
                    brow[j] = 2
        i, j = n, m
        matches = 0
        aligned = 0
        while i > 0 or j > 0:
            move = bt[i][j]
            if move == 0:
                aligned += 1
                if s1[i - 1] == s2[j - 1]:
                    matches += 1
                i -= 1
                j -= 1
            elif move == 1:
                i -= 1
            else:
                j -= 1
        return _ident_cov(matches, aligned, n, m)


def _ident_cov(matches: int, aligned: int, n: int, m: int) -> tuple[float, float]:
    shorter = max(1, min(n, m))
    cov = aligned / shorter
    ident_aligned = matches / max(1, aligned)
    ident_full = matches / shorter
    return max(ident_aligned, ident_full), cov


def composition_global_upper(a: str, b: str) -> float:
    """Upper bound on exact_matches / max(len(a), len(b))."""
    if not a or not b:
        return 0.0
    counts_b = Counter(b)
    matches = 0
    for aa, count in Counter(a).items():
        matches += min(count, counts_b.get(aa, 0))
    return matches / max(len(a), len(b))


def _count_exact_matches(s1: str, s2: str, aligned) -> int:
    matches = 0
    for (a0, a1), (b0, b1) in zip(*aligned):
        for i in range(a1 - a0):
            if s1[a0 + i] == s2[b0 + i]:
                matches += 1
    return matches


class ClusterAligner:
    """Full-length global identity. Novelty alignment stays on Aligner."""

    def __init__(self) -> None:
        self.cache: dict[tuple[str, str], float] = {}
        try:
            from Bio.Align import PairwiseAligner
            self._aligner = PairwiseAligner(
                mode="global",
                match_score=1.0,
                mismatch_score=0.0,
                open_gap_score=-2.0,
                extend_gap_score=-0.5,
            )
        except ImportError:
            self._aligner = None

    def global_identity(self, s1: str, s2: str) -> float:
        if not s1 or not s2:
            return 0.0
        if s1 == s2:
            return 1.0
        key = (s1, s2) if s1 <= s2 else (s2, s1)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        if self._aligner is not None:
            matches = _count_exact_matches(s1, s2, self._aligner.align(s1, s2)[0].aligned)
        else:
            matches = self._dp_matches(s1, s2)
        ident = matches / max(len(s1), len(s2))
        self.cache[key] = ident
        return ident

    @staticmethod
    def _dp_matches(s1: str, s2: str) -> int:
        """Affine Needleman-Wunsch. gap(k) = open + (k-1)*extend, matching Biopython."""
        n, m = len(s1), len(s2)
        neg = -1e18
        open_gap = -2.0
        extend_gap = -0.5
        score = [[[neg] * (m + 1) for _ in range(n + 1)] for _ in range(3)]
        prev = [[[-1] * (m + 1) for _ in range(n + 1)] for _ in range(3)]
        score[0][0][0] = 0.0
        for i in range(1, n + 1):
            score[1][i][0] = open_gap + (i - 1) * extend_gap
            prev[1][i][0] = 1 if i > 1 else 0
        for j in range(1, m + 1):
            score[2][0][j] = open_gap + (j - 1) * extend_gap
            prev[2][0][j] = 2 if j > 1 else 0
        for i in range(1, n + 1):
            aa = s1[i - 1]
            for j in range(1, m + 1):
                sub = 1.0 if aa == s2[j - 1] else 0.0
                cands = (score[0][i - 1][j - 1], score[1][i - 1][j - 1], score[2][i - 1][j - 1])
                best_k = max(range(3), key=lambda k: cands[k])
                score[0][i][j] = sub + cands[best_k]
                prev[0][i][j] = best_k
                cands = (
                    score[0][i - 1][j] + open_gap,
                    score[1][i - 1][j] + extend_gap,
                    score[2][i - 1][j] + open_gap,
                )
                best_k = max(range(3), key=lambda k: cands[k])
                score[1][i][j] = cands[best_k]
                prev[1][i][j] = best_k
                cands = (
                    score[0][i][j - 1] + open_gap,
                    score[1][i][j - 1] + open_gap,
                    score[2][i][j - 1] + extend_gap,
                )
                best_k = max(range(3), key=lambda k: cands[k])
                score[2][i][j] = cands[best_k]
                prev[2][i][j] = best_k
        state = max(range(3), key=lambda k: score[k][n][m])
        i, j = n, m
        matches = 0
        while i > 0 or j > 0:
            parent = prev[state][i][j]
            if state == 0:
                if s1[i - 1] == s2[j - 1]:
                    matches += 1
                i -= 1
                j -= 1
            elif state == 1:
                i -= 1
            else:
                j -= 1
            state = parent
            if i == 0 and j == 0:
                break
        return matches


def composition_ident_upper(a: str, b: str) -> float:
    """Upper bound on identity when coverage of the shorter sequence is >= 0.80."""
    if not a or not b:
        return 0.0
    counts_b = Counter(b)
    matches = 0
    for aa, count in Counter(a).items():
        matches += min(count, counts_b.get(aa, 0))
    shorter = min(len(a), len(b))
    return matches / (MIN_COVERAGE * shorter)


def load_known() -> list[tuple[str, str]]:
    known: list[tuple[str, str]] = []
    if not NOVELTY_DIR.is_dir():
        print(f"[warn] novelty db missing: {NOVELTY_DIR}")
        return known
    for path in sorted(NOVELTY_DIR.glob("*.fasta")):
        known.extend(read_fasta(path))
    return known


def load_sequence_index() -> dict[str, str]:
    index: dict[str, str] = {}

    def add(design_id: str, seq: str, overwrite: bool = False) -> None:
        design_id = (design_id or "").strip().split()[0]
        seq = "".join((seq or "").split()).upper()
        if not design_id or not seq:
            return
        if overwrite or design_id not in index:
            index[design_id] = seq

    for pattern in FASTA_GLOBS:
        for path in sorted(ROOT.glob(pattern)):
            if not path.is_file():
                continue
            for design_id, seq in read_fasta(path):
                add(design_id, seq)
    for path in (
        ROOT / "runs" / "master_leaderboard" / "master_ranked_v2.csv",
        ROOT / "runs" / "master_leaderboard" / "novelty_hotspot_merged.csv",
        ROOT / "runs" / "master_leaderboard" / "fastrelax_b2_selection.csv",
        ROOT / "runs" / "master_leaderboard" / "fastrelax_rest_selection.csv",
    ):
        if not path.is_file():
            continue
        for row in read_csv(path):
            add(row.get("design_id") or row.get("Design") or "", row.get("sequence") or row.get("Sequence") or "", True)
    return index


def discover_pools() -> list[tuple[str, Path, str, bool]]:
    pools: list[tuple[str, Path, str, bool]] = []
    seen: set[Path] = set()
    for key, rel, route, is_new in NAMED_POOLS:
        path = ROOT / rel
        if path.is_file() and path.stat().st_size > 0:
            pools.append((key, path, route, is_new))
            seen.add(path.resolve())
        else:
            print(f"[skip] missing pool {key}: {path}")
    runs = ROOT / "runs"
    if runs.is_dir():
        for path in sorted(runs.glob("esmfold2_*/esmfold2_summary.csv")):
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if resolved in seen or path.stat().st_size == 0:
                continue
            key = path.parent.name.replace("esmfold2_", "", 1)
            route = key.replace("_", " ")
            is_new = key not in V2_POOL_KEYS and key != "mosaic_boltz2"
            pools.append((key, path, route, is_new))
            seen.add(resolved)
            print(f"[discover] extra pool {key}: {path}")
    return pools


def parse_esm_row(row: dict, pool: str, route: str, source: Path, sequences: dict[str, str]) -> dict | None:
    design_id = (row.get("design_id") or row.get("Design") or "").strip().split()[0]
    if not design_id:
        return None
    seq = "".join((row.get("sequence") or row.get("Sequence") or "").split()).upper()
    if not seq:
        seq = sequences.get(design_id, "")
    ipsae = metric(row, "esmfold2_ipsae_max", "ipsae_max", "ipsae", "esmfold2_ipsae")
    iptm = metric(row, "esmfold2_iptm", "iptm")
    if ipsae is None or iptm is None:
        return None
    rec = {
        "design_id": design_id,
        "route": route,
        "pool": pool,
        "source_pools": {pool},
        "source_csv": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "duplicate_ids": [],
        "sequence": seq,
        "sequence_missing": seq == "",
        "ipsae": ipsae,
        "iptm": iptm,
        "ptm": metric(row, "esmfold2_ptm", "ptm"),
        "plddt_binder": metric(row, "esmfold2_plddt_binder", "plddt_binder"),
        "pae_inter": metric(row, "esmfold2_pae_inter", "pae_inter"),
        "n_epitope": metric(row, "esmfold2_n_il7_epitope_contacts", "n_il7_epitope_contacts"),
        "min_glycan": metric(row, "esmfold2_min_glycan_ca_dist", "min_glycan_ca_dist"),
        "n_glycan_clashes": metric(row, "esmfold2_n_glycan_clashes_8A", "n_glycan_clashes_8A"),
        "bindcraft_status": (row.get("bindcraft_status") or "").strip(),
        "fastrelax": None,
    }
    return rec


def is_true(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "t", "yes", "y"}


def looks_like_fastrelax(path: Path, header: list[str]) -> str | None:
    names = {h.strip() for h in header}
    lower = path.name.lower()
    if "pyr_sc_value" in names and "pyr_dG" in names:
        return "leaderboard_pyr"
    if "fastrelax" in lower:
        return "fastrelax_csv"
    if path.name == "pyrosetta_v3_new_hits.csv":
        return "pyrosetta_v3"
    if "sc_value" in names and ("dG_separated" in names or "pyr_dG" in names):
        if "relax" in names or "pyrosetta" in lower:
            return "pyrosetta_table"
    # Fallback only. Files already classified above keep the same kind, so the
    # v2 227/227 physics check is unchanged. Future pyrosetta_v3_*.csv still join.
    if (
        path.parent.name.startswith("pyrosetta_v3_")
        and path.name.startswith("pyrosetta_v3_")
        and ("sc_value" in names or "pyr_sc_value" in names)
    ):
        return "pyrosetta_v3"
    return None


def discover_fastrelax() -> list[Path]:
    found: list[Path] = []
    explicit = [
        ROOT / "runs" / "master_leaderboard" / "master_ranked_v2.csv",
        ROOT / "runs" / "master_leaderboard" / "master_fastrelax_b2.csv",
        ROOT / "runs" / "master_leaderboard" / "master_fastrelax_rest.csv",
        ROOT / "runs" / "pyrosetta_v3_new_hits" / "pyrosetta_v3_new_hits.csv",
        ROOT / "runs" / "pyrosetta_v3_morning23" / "pyrosetta_v3_morning23.csv",
        ROOT / "runs" / "pyrosetta_v3_b3_all" / "pyrosetta_v3_b3_all.csv",
    ]
    for path in explicit:
        if path.is_file() and path.stat().st_size > 0:
            found.append(path)
        else:
            print(f"[skip] fastrelax source absent: {path}")
    runs = ROOT / "runs"
    seen = {p.resolve() for p in found}
    if runs.is_dir():
        for path in sorted(runs.glob("pyrosetta_v3_*/pyrosetta_v3_*.csv")):
            if not path.is_file():
                continue
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if resolved in seen or path.stat().st_size == 0 or path.stat().st_size > 200_000_000:
                continue
            found.append(path)
            seen.add(resolved)
            print(f"[discover] pyrosetta_v3 {path.relative_to(ROOT)}")
        for pattern in ("*.csv", "*/*.csv", "*/*/*.csv"):
            for path in runs.glob(pattern):
                if not path.is_file():
                    continue
                name = path.name.lower()
                if "timing" in name:
                    continue
                if "fastrelax" not in name and "pyrosetta" not in name:
                    continue
                try:
                    resolved = path.resolve()
                except OSError:
                    continue
                if resolved in seen or path.stat().st_size == 0 or path.stat().st_size > 200_000_000:
                    continue
                found.append(path)
                seen.add(resolved)
    return found


def load_fastrelax() -> dict[str, dict]:
    """design_id -> relax metrics. Explicit FastRelax CSVs override the v2 copy."""
    by_id: dict[str, dict] = {}
    ranked_copy: dict[str, dict] = {}
    for path in discover_fastrelax():
        with path.open(newline="", encoding="utf-8", errors="replace") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                continue
            kind = looks_like_fastrelax(path, list(reader.fieldnames))
            if kind is None:
                print(f"[skip] not a FastRelax table: {path}")
                continue
            n_ok = 0
            for row in reader:
                design_id = (row.get("design_id") or "").strip().split()[0]
                if not design_id:
                    continue
                if "relax" in row and str(row.get("relax") or "").strip() != "" and not is_true(row.get("relax")):
                    continue
                status = (row.get("status") or "").strip().lower()
                if status and status not in {"ok", "success", "true"}:
                    continue
                sc = metric(row, "sc_value", "pyr_sc_value")
                dg = metric(row, "dG_separated", "pyr_dG", "dG")
                if sc is None or dg is None:
                    continue
                rec = {
                    "sc": sc,
                    "dG": dg,
                    "unsat": metric(row, "delta_unsatHbonds", "pyr_unsat_hbonds"),
                    "dSASA": metric(row, "dSASA_int", "pyr_dSASA"),
                    "hbonds": metric(row, "hbonds_int", "pyr_hbonds_int"),
                    "source": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                    "kind": kind,
                }
                n_ok += 1
                if kind == "leaderboard_pyr":
                    ranked_copy[design_id] = rec
                else:
                    by_id[design_id] = rec
            print(f"[fastrelax] {path.name} usable={n_ok} kind={kind}")
    for design_id, rec in ranked_copy.items():
        by_id.setdefault(design_id, rec)
    return by_id


def load_developability() -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    by_seq: dict[str, dict] = {}
    runs = ROOT / "runs"
    paths: list[Path] = []
    if runs.is_dir():
        for pattern in ("*developability*.csv", "*/*developability*.csv", "*/*/*developability*.csv"):
            paths.extend(p for p in runs.glob(pattern) if p.is_file())
        paths.extend(
            p for p in runs.glob("pyrosetta_v3_*/developability_v3_*.csv") if p.is_file()
        )
    seen: set[Path] = set()
    for path in paths:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        rows = read_csv(path)
        if not rows:
            continue
        n = 0
        for row in rows:
            status = (row.get("status") or "").strip().lower()
            if status and status not in {"ok", "success", "true"}:
                continue
            payload = {key: row.get(key, "") for key in DEV_KEEP if key in row}
            if not any(str(v).strip() for v in payload.values()):
                continue
            payload["source"] = path.name
            design_id = (row.get("design_id") or "").strip().split()[0]
            seq = "".join((row.get("sequence") or "").split()).upper()
            if design_id:
                by_id[design_id] = payload
            if seq:
                by_seq[seq] = payload
            n += 1
        if n:
            print(f"[developability] {path} rows={n}")
    return {"id": by_id, "seq": by_seq}


def _ortho_tier(source: str) -> int:
    if "orthogonal_master_v3" in source:
        return 3
    if "orthogonal_master_v2" in source:
        return 2
    return 1


def load_orthogonal() -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    by_seq: dict[str, dict] = {}
    runs = ROOT / "runs"
    paths: list[Path] = []
    if runs.is_dir():
        for pattern in ("*/orthogonal_summary.csv", "*/*orthogonal*.csv", "blind_42/*.csv", "*/*blind_scores.csv"):
            paths.extend(p for p in runs.glob(pattern) if p.is_file())
    # v2 first, then v3_top40 overlays it. Same-tier files stay in a stable path order.
    paths.sort(key=lambda path: (_ortho_tier(str(path)), str(path)))
    # The 02:56 v3 summary already contains the incremental rows. Apply it last
    # so an older orthogonal table cannot overwrite those scores.
    for extra in (
        ROOT / "runs" / "orthogonal_morning_stars" / "orthogonal_summary.csv",
        ROOT / "runs" / "orthogonal_pxdesign_b3" / "orthogonal_summary.csv",
        ROOT / "runs" / "orthogonal_wave4_expand" / "orthogonal_summary.csv",
    ):
        if extra.is_file():
            paths.append(extra)
    canonical_ortho = ROOT / "runs" / "orthogonal_master_v3_top40" / "orthogonal_summary.csv"
    if canonical_ortho.is_file():
        paths = [path for path in paths if path != canonical_ortho] + [canonical_ortho]
    seen: set[Path] = set()
    for path in paths:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in seen or path.stat().st_size == 0:
            continue
        seen.add(resolved)
        rows = read_csv(path)
        if not rows:
            continue
        header = rows[0].keys()
        if "protenix_ipsae_max" not in header and "boltz2_ipsae_max" not in header:
            continue
        n = 0
        for row in rows:
            p_ipsae = metric(row, "protenix_ipsae_max")
            b_ipsae = metric(row, "boltz2_ipsae_max")
            if p_ipsae is None and b_ipsae is None:
                continue
            rec = {
                "protenix_ipsae_max": p_ipsae,
                "protenix_iptm": metric(row, "protenix_iptm"),
                "boltz2_ipsae_max": b_ipsae,
                "boltz2_iptm": metric(row, "boltz2_iptm"),
                "source": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            }
            design_id = (row.get("design_id") or "").strip().split()[0]
            seq = "".join((row.get("sequence") or "").split()).upper()
            if design_id:
                by_id[design_id] = _prefer_ortho(by_id.get(design_id), rec)
            if seq:
                by_seq[seq] = _prefer_ortho(by_seq.get(seq), rec)
            n += 1
        print(f"[orthogonal] {path} rows={n}")
    return {"id": by_id, "seq": by_seq}


def load_chai1() -> dict[str, dict]:
    """Chai-1 iptm / ptm / aggregate_score. These columns do not enter physics_score."""
    by_id: dict[str, dict] = {}
    by_seq: dict[str, dict] = {}
    runs = ROOT / "runs"
    paths: list[Path] = []
    if runs.is_dir():
        paths.extend(path for path in sorted(runs.glob("chai1_*/chai1_summary.csv")) if path.is_file())
    paths.extend(path for path in sorted(runs.glob("orthogonal_*/chai1_summary.csv")) if path.is_file())
    for extra in (
        ROOT / "runs" / "orthogonal_morning_stars" / "chai1_summary.csv",
        ROOT / "runs" / "orthogonal_pxdesign_b3" / "chai1_summary.csv",
        ROOT / "runs" / "chai1_wave4_expand" / "chai1_summary.csv",
    ):
        if extra.is_file():
            paths.append(extra)
    canonical = ROOT / "runs" / "chai1_master_v3_top40" / "chai1_summary.csv"
    paths = [path for path in paths if path != canonical]
    if canonical.is_file():
        paths.append(canonical)
    seen: set[Path] = set()
    keys = ("chai1_iptm", "chai1_ptm", "chai1_aggregate_score")
    for path in paths:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in seen or path.stat().st_size == 0:
            continue
        seen.add(resolved)
        rows = read_csv(path)
        if not rows:
            continue
        header = rows[0].keys()
        if not any(key in header for key in keys):
            print(f"[skip] not a Chai-1 table: {path}")
            continue
        n = 0
        source = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        for row in rows:
            status = (row.get("status") or "").strip().lower()
            if status and status not in {"ok", "success", "true"}:
                continue
            rec = {
                "chai1_iptm": metric(row, "chai1_iptm"),
                "chai1_ptm": metric(row, "chai1_ptm"),
                "chai1_aggregate_score": metric(row, "chai1_aggregate_score"),
                "source": source,
            }
            if all(rec[key] is None for key in keys):
                continue
            design_id = (row.get("design_id") or "").strip().split()[0]
            seq = "".join((row.get("sequence") or "").split()).upper()
            if design_id:
                by_id[design_id] = rec
            if seq:
                by_seq[seq] = rec
            n += 1
        print(f"[chai1] {path} rows={n}")
    return {"id": by_id, "seq": by_seq}


def load_cloud_assays() -> dict[str, dict]:
    """NetSolP solubility and VenusG solubility/Tm. Neither enters physics_score."""
    by_id: dict[str, dict] = {}
    netsolp = ROOT / "runs" / "cloud_submissions_nov25" / "netsolp_top40.tsv"
    venusg = ROOT / "runs" / "cloud_submissions_nov25" / "venusg_top40.tsv"
    def read_tsv(path: Path) -> list[dict]:
        with path.open(newline="", encoding="utf-8", errors="replace") as handle:
            return list(csv.DictReader(handle, delimiter="\t"))

    if netsolp.is_file():
        n = 0
        for row in read_tsv(netsolp):
            design_id = (row.get("design_id") or "").strip().split()
            design_id = design_id[0] if design_id else ""
            sol = metric(row, "predicted_solubility", "netsolp_solubility")
            if not design_id or sol is None:
                continue
            rec = by_id.setdefault(design_id, {})
            rec["netsolp_solubility"] = sol
            n += 1
        print(f"[netsolp] {netsolp} rows={n}")
    else:
        print(f"[skip] netsolp absent: {netsolp}")
    if venusg.is_file():
        n = 0
        for row in read_tsv(venusg):
            design_id = (row.get("design_id") or "").strip().split()
            design_id = design_id[0] if design_id else ""
            if not design_id:
                continue
            rec = by_id.setdefault(design_id, {})
            rec["venusg_sol_class"] = (row.get("sol_class") or "").strip()
            rec["venusg_sol_conf"] = metric(row, "sol_conf")
            rec["venusg_tm_C"] = metric(row, "tm_C")
            rec["venusg_fasta_match"] = (row.get("fasta_match") or "").strip()
            if rec["venusg_sol_class"] or rec["venusg_sol_conf"] is not None or rec["venusg_tm_C"] is not None:
                n += 1
        print(f"[venusg] {venusg} rows={n}")
    else:
        print(f"[skip] venusg absent: {venusg}")
    return by_id


def _prefer_ortho(old: dict | None, new: dict) -> dict:
    """Merge Protenix/Boltz-2 scores. v3_top40 wins a conflict; a blank model score is kept."""
    if old is None:
        return new
    keys = ("protenix_ipsae_max", "protenix_iptm", "boltz2_ipsae_max", "boltz2_iptm")
    if _ortho_tier(new.get("source") or "") >= _ortho_tier(old.get("source") or ""):
        primary, secondary = new, old
    else:
        primary, secondary = old, new
    merged = dict(secondary)
    for key, value in primary.items():
        if key == "source" or value is not None:
            merged[key] = value
    for key in keys:
        if merged.get(key) is None and secondary.get(key) is not None:
            merged[key] = secondary[key]
    primary_source = primary.get("source") or ""
    secondary_source = secondary.get("source") or ""
    donated = any(primary.get(key) is None and secondary.get(key) is not None for key in keys)
    if donated and secondary_source and secondary_source not in primary_source:
        merged["source"] = f"{primary_source}|{secondary_source}"
    else:
        merged["source"] = primary_source
    return merged


def load_bindcraft_status() -> dict[str, str]:
    status: dict[str, str] = {}
    seen_files: set[Path] = set()
    for path, label in BINDCRAFT_TABLES:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in seen_files or not path.is_file() or path.stat().st_size == 0:
            continue
        seen_files.add(resolved)
        n = 0
        for row in read_csv(path):
            design_id = (row.get("Design") or row.get("design_id") or "").strip().split()[0]
            if not design_id:
                continue
            n += 1
            current = status.get(design_id)
            if label == "Accepted" or current is None:
                status[design_id] = label
        print(f"[bindcraft] {path.name} {label} rows={n}")
    return status


def load_novelty_cache() -> dict[str, tuple[float, float, str]]:
    cache: dict[str, tuple[float, float, str]] = {}
    for path in (
        ROOT / "runs" / "master_leaderboard" / "novelty_hotspot_merged.csv",
        ROOT / "runs" / "master_leaderboard" / "fastrelax_rest_selection.csv",
        ROOT / "runs" / "master_leaderboard" / "fastrelax_b2_selection.csv",
        ROOT / "runs" / "master_leaderboard" / "master_ranked_v2.csv",
    ):
        if not path.is_file():
            continue
        for row in read_csv(path):
            seq = "".join((row.get("sequence") or "").split()).upper()
            ident = fnum(row.get("max_known_identity_cov80"))
            if not seq or ident is None or seq in cache:
                continue
            cov = fnum(row.get("matched_cov"))
            closest = (row.get("closest_known") or "").strip()
            cache[seq] = (ident, -1.0 if cov is None else cov, closest)
    return cache


def attach_fastrelax(rec: dict, relax_by_id: dict[str, dict]) -> None:
    ids = [rec["design_id"], *rec["duplicate_ids"]]
    chosen = None
    for design_id in ids:
        hit = relax_by_id.get(design_id)
        if hit is not None:
            chosen = hit
            break
    rec["fastrelax"] = chosen


def quality_key(rec: dict) -> tuple:
    relax = rec.get("fastrelax") or {}
    sc = relax.get("sc")
    dg = relax.get("dG")
    physics = None
    if sc is not None and dg is not None and rec.get("ipsae") is not None and rec.get("iptm") is not None:
        physics = score_physics(rec["ipsae"], rec["iptm"], sc, dg)
    return (
        1 if physics is not None else 0,
        physics if physics is not None else -1.0,
        rec.get("ipsae") if rec.get("ipsae") is not None else -1.0,
        rec.get("iptm") if rec.get("iptm") is not None else -1.0,
    )


def merge_records(group: list[dict]) -> dict:
    group = sorted(group, key=quality_key, reverse=True)
    primary = dict(group[0])
    pools = set(primary["source_pools"])
    dup_ids: list[str] = []
    status = primary.get("bindcraft_status") or ""
    relax = primary.get("fastrelax")
    for other in group[1:]:
        pools |= set(other["source_pools"])
        if other["design_id"] != primary["design_id"] and other["design_id"] not in dup_ids:
            dup_ids.append(other["design_id"])
        dup_ids.extend(i for i in other["duplicate_ids"] if i not in dup_ids and i != primary["design_id"])
        if not status and other.get("bindcraft_status"):
            status = other["bindcraft_status"]
        if relax is None and other.get("fastrelax") is not None:
            relax = other["fastrelax"]
    primary["source_pools"] = pools
    primary["duplicate_ids"] = dup_ids
    primary["bindcraft_status"] = status
    primary["fastrelax"] = relax
    primary["n_duplicates"] = 1 + len(dup_ids)
    return primary


def score_physics(ipsae: float, iptm: float, sc: float, dg: float) -> float:
    neural = 0.70 * ipsae + 0.30 * iptm
    sc_term = 0.25 * sc
    dg_term = 0.15 * clip(-dg / 60.0, 0.0, 1.5)
    return neural + sc_term + dg_term


def novelty_against(
    seq: str,
    known: list[tuple[str, str]],
    aligner: Aligner,
    cache: dict[str, tuple[float, float, str]],
) -> tuple[float, float, str, bool]:
    cached = cache.get(seq)
    if cached is not None and cached[1] >= 0.0:
        ident, cov, closest = cached
        return ident, cov, closest, False
    if cached is not None and cached[0] <= 0.0 and cached[2] == "":
        return 0.0, 0.0, "", False
    best_id = 0.0
    best_cov = 0.0
    best_ref = ""
    ordered = sorted(known, key=lambda item: abs(len(item[1]) - len(seq)))
    for ref_id, ref_seq in ordered:
        upper = composition_ident_upper(seq, ref_seq)
        if upper <= best_id:
            continue
        ident, cov = aligner.stats(seq, ref_seq)
        if cov >= MIN_COVERAGE and ident > best_id:
            best_id, best_cov, best_ref = ident, cov, ref_id
    return best_id, best_cov, best_ref, True


def same_cluster(a: str, b: str, aligner: ClusterAligner) -> bool:
    if not a or not b:
        return False
    if composition_global_upper(a, b) < IDENTITY_CLUSTER:
        return False
    return aligner.global_identity(a, b) >= IDENTITY_CLUSTER


def assign_clusters(records: list[dict], aligner: ClusterAligner) -> None:
    ordered = sorted(records, key=lambda rec: quality_key(rec), reverse=True)
    reps: list[dict] = []
    for rec in ordered:
        seq = rec["sequence"]
        placed = None
        if seq:
            for rep in reps:
                if same_cluster(seq, rep["sequence"], aligner):
                    placed = rep
                    break
        if placed is None:
            rec["cluster_id"] = len(reps) + 1
            rec["cluster_leader_id"] = rec["design_id"]
            rec["cluster_rep_id"] = rec["design_id"]
            reps.append(rec)
        else:
            rec["cluster_id"] = placed["cluster_id"]
            rec["cluster_leader_id"] = placed["cluster_leader_id"]
            rec["cluster_rep_id"] = placed["cluster_rep_id"]


def eligible_top40(rec: dict) -> bool:
    return (
        rec.get("physics") is not None
        and rec.get("pass_length")
        and rec.get("pass_0cys")
        and rec.get("valid_aa")
        and rec.get("safety_pass")
        and bool(rec.get("sequence"))
    )


def attach_physics(rec: dict) -> None:
    relax = rec.get("fastrelax") or {}
    sc = relax.get("sc")
    dg = relax.get("dG")
    ipsae = rec.get("ipsae")
    iptm = rec.get("iptm")
    if sc is None or dg is None or ipsae is None or iptm is None:
        rec["physics"] = None
        return
    rec["physics"] = score_physics(ipsae, iptm, sc, dg)


def _dev_number(rec: dict, key: str) -> float | None:
    dev = rec.get("_dev") or {}
    raw = dev.get(key)
    if raw not in (None, ""):
        number = fnum(raw)
        if number is not None:
            return number
    if key == "max_hydro_run":
        return fnum(rec.get("local_hydro"))
    return None


def is_clean_developable(rec: dict) -> bool:
    """High-score binder that is not an extreme hydrophobic or high-pI artifact."""
    if rec["hot"]["chem_hotspot_count"] != 0:
        return False
    hydro = _dev_number(rec, "max_hydro_run")
    if hydro is None or hydro > CLEAN_HYDRO_MAX:
        return False
    sap = _dev_number(rec, "monomer_sap_per_res")
    if sap is not None and sap > CLEAN_SAP_MAX:
        return False
    pi = _dev_number(rec, "pI")
    if pi is not None and pi > CLEAN_PI_MAX:
        return False
    return True


def _physics_key(rec: dict) -> tuple:
    return (
        -(rec["physics"] if rec["physics"] is not None else -1.0),
        -(rec["ipsae"] if rec["ipsae"] is not None else -1.0),
        rec["design_id"],
    )


def submission_representative(members: list[dict]) -> dict | None:
    eligible = [rec for rec in members if eligible_top40(rec)]
    if not eligible:
        return None
    best_physics = max(rec["physics"] for rec in eligible)
    clean = [
        rec for rec in eligible
        if is_clean_developable(rec) and best_physics - rec["physics"] <= CLEAN_PHYSICS_MARGIN
    ]
    pool = clean if clean else eligible
    pool.sort(key=_physics_key)
    return pool[0]


def promote_healthy_representatives(records: list[dict]) -> int:
    groups: dict[int, list[dict]] = {}
    for rec in records:
        cid = rec.get("cluster_id")
        if cid:
            groups.setdefault(cid, []).append(rec)
    overrides = 0
    for members in groups.values():
        chosen = submission_representative(members)
        if chosen is None:
            continue
        if chosen["design_id"] != members[0].get("cluster_leader_id"):
            overrides += 1
        for rec in members:
            rec["cluster_rep_id"] = chosen["design_id"]
    return overrides


def _too_close(rec: dict, selected: list[dict], aligner: ClusterAligner) -> bool:
    seq = rec["sequence"]
    return any(same_cluster(seq, prev["sequence"], aligner) for prev in selected)


def max_pairwise_global_identity(records: list[dict], aligner: ClusterAligner) -> tuple[float, str, str]:
    best = -1.0
    pair = ("", "")
    seqs = [(rec["design_id"], rec["sequence"]) for rec in records if rec.get("sequence")]
    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            upper = composition_global_upper(seqs[i][1], seqs[j][1])
            if upper <= best:
                continue
            ident = aligner.global_identity(seqs[i][1], seqs[j][1])
            if ident > best:
                best = ident
                pair = (seqs[i][0], seqs[j][0])
    return (0.0 if best < 0 else best), pair[0], pair[1]


def select_top40(records: list[dict], aligner: ClusterAligner) -> list[dict]:
    """32 clean cluster champions, then 8 clean same-cluster ipSAE runners."""
    groups: dict[int, list[dict]] = {}
    for rec in records:
        cid = rec.get("cluster_id")
        if cid and rec.get("sequence"):
            groups.setdefault(cid, []).append(rec)
    ranked_reps: list[dict] = []
    for members in groups.values():
        rep_id = members[0].get("cluster_rep_id")
        rep = next((rec for rec in members if rec["design_id"] == rep_id and eligible_top40(rec)), None)
        if rep is None:
            rep = submission_representative(members)
        if rep is not None:
            ranked_reps.append(rep)
    ranked_reps.sort(key=_physics_key)
    primary: list[dict] = []
    for rep in ranked_reps:
        if not is_clean_developable(rep):
            continue
        if _too_close(rep, primary, aligner):
            continue
        primary.append(rep)
        if len(primary) >= TOP_CLUSTER_REPS:
            break
    primary = primary[:TOP_CLUSTER_REPS]
    taken = {rec["design_id"] for rec in primary}
    runners: list[dict] = []
    for rep in primary:
        pool = [
            rec for rec in groups[rep["cluster_id"]]
            if is_clean_developable(rec) and rec["design_id"] not in taken
        ]
        if not pool:
            continue
        pool.sort(key=lambda rec: (
            -(rec["ipsae"] if rec["ipsae"] is not None else -1.0),
            -(rec["physics"] if rec["physics"] is not None else -1.0),
            rec["design_id"],
        ))
        runners.append(pool[0])
    runners.sort(key=_physics_key)
    runners = runners[:TOP_RUNNERS]
    for rec in primary:
        rec["_top_role"] = "champion"
    for rec in runners:
        rec["_top_role"] = "runner"
    return primary + runners


def select_need_fastrelax(records: list[dict]) -> list[dict]:
    picked = []
    for rec in records:
        if rec.get("sequence_missing") or not rec.get("sequence"):
            continue
        if not rec.get("pass_length") or not rec.get("valid_aa"):
            continue
        if rec.get("physics") is not None or rec.get("fastrelax"):
            continue
        if rec.get("ipsae") is None or rec["ipsae"] < FASTRELAX_IPSAE:
            continue
        if not (set(rec["source_pools"]) - V2_POOL_KEYS):
            continue
        picked.append(rec)
    picked.sort(key=lambda rec: (
        0 if rec["pass_0cys"] else 1,
        -(rec["ipsae"] or -1),
        rec["design_id"],
    ))
    return picked


def materialize(rec: dict, known_n: int, dev: dict | None, ortho: dict | None, chai: dict | None = None, cloud: dict | None = None) -> dict:
    hot = rec["hot"]
    relax = rec.get("fastrelax") or {}
    ipsae = rec["ipsae"]
    iptm = rec["iptm"]
    neural = 0.70 * ipsae + 0.30 * iptm
    sc = relax.get("sc")
    dg = relax.get("dG")
    sc_term = None if sc is None else 0.25 * sc
    dg_term = None if dg is None else 0.15 * clip(-dg / 60.0, 0.0, 1.5)
    physics = None
    if sc_term is not None and dg_term is not None:
        physics = neural + sc_term + dg_term
    dev = dev or {}
    ortho = ortho or {}
    chai = chai or {}
    cloud = cloud or {}
    pools = sorted(rec["source_pools"])
    row = {
        "design_id": rec["design_id"],
        "route": rec["route"],
        "pool": rec["pool"],
        "source_pools": "|".join(pools),
        "source_csv": rec["source_csv"],
        "duplicate_ids": "|".join(rec.get("duplicate_ids") or []),
        "n_duplicates": rec.get("n_duplicates") or 1,
        "length": rec["length"],
        "sequence": rec["sequence"],
        "esmfold2_ipsae": fmt(ipsae),
        "esmfold2_iptm": fmt(iptm),
        "esmfold2_ptm": fmt(rec.get("ptm")),
        "esmfold2_plddt_binder": fmt(rec.get("plddt_binder"), 2),
        "esmfold2_pae_inter": fmt(rec.get("pae_inter"), 3),
        "n_il7_epitope_contacts": fmt(None if rec.get("n_epitope") is None else int(round(rec["n_epitope"])), 0),
        "min_glycan_ca_dist": fmt(rec.get("min_glycan"), 2),
        "n_glycan_clashes_8A": fmt(None if rec.get("n_glycan_clashes") is None else int(round(rec["n_glycan_clashes"])), 0),
        "cys_count": hot["cys_count"],
        "n_NG": hot["n_NG"],
        "n_NS": hot["n_NS"],
        "n_DG": hot["n_DG"],
        "n_NXS": hot["n_NXS"],
        "n_NXT": hot["n_NXT"],
        "n_nxst": hot["n_nxst"],
        "chem_hotspot_count": hot["chem_hotspot_count"],
        "pass_length_40_100": fmt(rec["pass_length"]),
        "pass_0cys": fmt(rec["pass_0cys"]),
        "valid_aa": fmt(rec["valid_aa"]),
        "max_known_identity_cov80": fmt(rec["max_ident"]),
        "matched_cov": fmt(rec["matched_cov"]) if rec["matched_cov"] >= 0 else "",
        "closest_known": rec["closest_known"],
        "safety_pass": fmt(rec["safety_pass"]),
        "official_pass": fmt(rec["official_pass"]),
        "known_db_size": known_n,
        "esmf_pre_score": fmt(neural),
        "has_fastrelax": fmt(physics is not None),
        "fastrelax_source": relax.get("source", ""),
        "pyr_sc_value": fmt(sc),
        "pyr_dG": fmt(dg),
        "pyr_unsat_hbonds": fmt(relax.get("unsat")),
        "pyr_dSASA": fmt(relax.get("dSASA")),
        "pyr_hbonds_int": fmt(None if relax.get("hbonds") is None else int(round(relax["hbonds"])), 0),
        "neural_term": fmt(neural),
        "sc_term": fmt(sc_term),
        "dg_term": fmt(dg_term),
        "physics_score": fmt(physics),
        "cluster_id": rec.get("cluster_id") or "",
        "cluster_rep_id": rec.get("cluster_rep_id") or "",
        "bindcraft_status": rec.get("bindcraft_status") or "",
        "protenix_ipsae_max": fmt(ortho.get("protenix_ipsae_max")),
        "protenix_iptm": fmt(ortho.get("protenix_iptm")),
        "boltz2_ipsae_max": fmt(ortho.get("boltz2_ipsae_max")),
        "boltz2_iptm": fmt(ortho.get("boltz2_iptm")),
        "orthogonal_source": ortho.get("source", ""),
        "chai1_iptm": fmt(chai.get("chai1_iptm")),
        "chai1_ptm": fmt(chai.get("chai1_ptm")),
        "chai1_aggregate_score": fmt(chai.get("chai1_aggregate_score")),
        "dev_net_charge_pH74": fmt(fnum(dev.get("net_charge_pH74")) if dev.get("net_charge_pH74") not in (None, "") else rec.get("local_charge"), 2),
        "dev_pI": fmt(fnum(dev.get("pI")), 2),
        "dev_gravy": fmt(fnum(dev.get("gravy")) if dev.get("gravy") not in (None, "") else rec.get("local_gravy"), 3),
        "dev_instability_index": fmt(fnum(dev.get("instability_index")), 2),
        "dev_max_hydro_run": fmt(fnum(dev.get("max_hydro_run")) if dev.get("max_hydro_run") not in (None, "") else rec.get("local_hydro"), 0),
        "dev_monomer_ref2015_per_res": fmt(fnum(dev.get("monomer_ref2015_per_res")), 3),
        "dev_monomer_sap_per_res": fmt(fnum(dev.get("monomer_sap_per_res")), 3),
        "dev_monomer_buried_unsat": fmt(fnum(dev.get("monomer_buried_unsat")), 2),
        "dev_surface_hydrophobic_frac": fmt(fnum(dev.get("surface_hydrophobic_frac")), 3),
        "dev_source": dev.get("source", ""),
        "netsolp_solubility": fmt(cloud.get("netsolp_solubility")),
        "venusg_sol_class": cloud.get("venusg_sol_class") or "",
        "venusg_sol_conf": fmt(cloud.get("venusg_sol_conf")),
        "venusg_tm_C": fmt(cloud.get("venusg_tm_C"), 2),
        "venusg_fasta_match": cloud.get("venusg_fasta_match") or "",
    }
    rec["physics"] = physics
    rec["esmf_pre_score"] = neural
    return row


def annotate(rec: dict, known, aligner, nov_cache, known_n: int, dev_tables, ortho_tables, bindcraft, chai_tables, cloud_by_id) -> None:
    seq = rec["sequence"]
    hot = chem_hotspots(seq) if seq else {
        "n_NG": 0, "n_NS": 0, "n_DG": 0, "n_NXS": 0, "n_NXT": 0, "n_nxst": 0,
        "chem_hotspot_count": 0, "cys_count": 0,
    }
    length = len(seq)
    valid_aa = bool(seq) and set(seq).issubset(STANDARD_AAS)
    pass_length = valid_aa and MIN_LEN <= length <= MAX_LEN
    pass_0cys = valid_aa and hot["cys_count"] == 0
    if seq:
        ident, cov, closest, computed = novelty_against(seq, known, aligner, nov_cache)
        if computed:
            nov_cache[seq] = (ident, cov, closest)
    else:
        ident, cov, closest = 0.0, 0.0, ""
    official_violation = cov >= MIN_COVERAGE and ident > OFFICIAL_IDENTITY
    safety_violation = cov >= MIN_COVERAGE and ident > SAFETY_IDENTITY
    official_pass = pass_length and valid_aa and not official_violation
    safety_pass = official_pass and not safety_violation
    if not rec.get("bindcraft_status"):
        rec["bindcraft_status"] = bindcraft.get(rec["design_id"]) or bindcraft.get(rec["design_id"].lower(), "")
    dev = dev_tables["id"].get(rec["design_id"]) or dev_tables["seq"].get(seq) or {}
    ortho = ortho_tables["id"].get(rec["design_id"]) or ortho_tables["seq"].get(seq) or {}
    chai = chai_tables["id"].get(rec["design_id"]) or chai_tables["seq"].get(seq) or {}
    cloud = dict(cloud_by_id.get(rec["design_id"]) or {})
    for alt in rec.get("duplicate_ids") or []:
        if not dev:
            dev = dev_tables["id"].get(alt) or {}
        if not ortho:
            ortho = ortho_tables["id"].get(alt) or {}
        if not chai:
            chai = chai_tables["id"].get(alt) or {}
        if alt in cloud_by_id:
            for key, value in cloud_by_id[alt].items():
                if cloud.get(key) in (None, "") and value not in (None, ""):
                    cloud[key] = value
        if not rec.get("bindcraft_status"):
            rec["bindcraft_status"] = bindcraft.get(alt, "")
    local = compute_sequence_developability(seq) if seq else {}
    rec.update({
        "hot": hot,
        "length": length,
        "valid_aa": valid_aa,
        "pass_length": pass_length,
        "pass_0cys": pass_0cys,
        "max_ident": ident,
        "matched_cov": cov,
        "closest_known": closest,
        "official_pass": official_pass,
        "safety_pass": safety_pass,
        "local_charge": local.get("net_charge_pH74"),
        "local_gravy": local.get("gravy"),
        "local_hydro": local.get("max_hydro_run"),
        "_dev": dev,
        "_ortho": ortho,
        "_chai": chai,
        "_cloud": cloud,
        "_known_n": known_n,
    })


def main() -> None:
    t0 = time.perf_counter()
    print("[master-v3] CPU-only build. CUDA_VISIBLE_DEVICES is empty in this process.")
    sequences = load_sequence_index()
    print(f"[sequences] indexed design ids={len(sequences)}")
    raw: list[dict] = []
    pool_counts: list[tuple[str, int]] = []
    for key, path, route, _is_new in discover_pools():
        rows = read_csv(path)
        n_in = 0
        for row in rows:
            rec = parse_esm_row(row, key, route, path, sequences)
            if rec is None:
                continue
            if rec["sequence"]:
                sequences.setdefault(rec["design_id"], rec["sequence"])
            n_in += 1
            raw.append(rec)
        pool_counts.append((key, n_in))
        print(f"[pool] {key} rows={n_in} file={path.name}")

    relax_by_id = load_fastrelax()
    for rec in raw:
        attach_fastrelax(rec, relax_by_id)

    grouped: dict[str, list[dict]] = {}
    missing_seq = 0
    no_seq_rows: list[dict] = []
    for rec in raw:
        if not rec["sequence"]:
            missing_seq += 1
            no_seq_rows.append(rec)
            continue
        grouped.setdefault(rec["sequence"], []).append(rec)
    merged = [merge_records(group) for group in grouped.values()]
    for rec in no_seq_rows:
        rec["n_duplicates"] = 1
        rec["duplicate_ids"] = []
        merged.append(rec)
    print(f"[dedup] raw={len(raw)} unique_sequences={len(grouped)} missing_sequence={missing_seq}")

    known = load_known()
    print(f"[novelty] known binders={len(known)}")
    aligner = Aligner()
    nov_cache = load_novelty_cache()
    dev_tables = load_developability()
    ortho_tables = load_orthogonal()
    chai_tables = load_chai1()
    cloud_by_id = load_cloud_assays()
    bindcraft = load_bindcraft_status()
    computed = 0
    for i, rec in enumerate(merged, 1):
        before = len(aligner.cache)
        annotate(rec, known, aligner, nov_cache, len(known), dev_tables, ortho_tables, bindcraft, chai_tables, cloud_by_id)
        if len(aligner.cache) > before:
            computed += 1
        if i % 200 == 0:
            print(f"[novelty] annotated {i}/{len(merged)} new_align_seqs={computed}", flush=True)
    print(f"[novelty] sequences requiring new alignment={computed}")

    for rec in merged:
        attach_physics(rec)
    clusterable = [rec for rec in merged if rec.get("sequence")]
    cluster_aligner = ClusterAligner()
    assign_clusters(clusterable, cluster_aligner)
    n_healthy_override = promote_healthy_representatives(clusterable)
    by_id = {rec["design_id"]: rec for rec in clusterable}
    split_ids = []
    for design_id in MUST_SPLIT_IDS:
        rec = by_id.get(design_id)
        if rec is None:
            print(f"[cluster] MISSING required design {design_id}")
            split_ids.append(None)
        else:
            split_ids.append(rec.get("cluster_id"))
            print(
                f"[cluster] {design_id} cluster={rec.get('cluster_id')} "
                f"rep={rec.get('cluster_rep_id')} L={rec.get('length')} physics={rec.get('physics')}"
            )
    n_reps = len({rec.get("cluster_id") for rec in clusterable})
    print(
        f"[cluster] reps={n_reps} threshold={IDENTITY_CLUSTER} "
        f"metric=exact_matches/max(len) healthy_rep_overrides={n_healthy_override}"
    )
    if any(cid is None for cid in split_ids) or len(set(split_ids)) != len(MUST_SPLIT_IDS):
        print(f"[cluster] FAIL must-split ids are not independent: {list(zip(MUST_SPLIT_IDS, split_ids))}")
        raise SystemExit(3)
    leaders = [rec for rec in clusterable if rec["design_id"] == rec.get("cluster_leader_id")]
    lead_max, lead_a, lead_b = max_pairwise_global_identity(leaders, cluster_aligner)
    print(
        f"[cluster] leader_max_global_identity={lead_max:.4f} "
        f"pair={lead_a} vs {lead_b} n_leaders={len(leaders)}"
    )

    rows = []
    for rec in merged:
        rows.append(materialize(rec, len(known), rec.get("_dev"), rec.get("_ortho"), rec.get("_chai"), rec.get("_cloud")))
    rows.sort(key=lambda row: (
        -(fnum(row["physics_score"]) if fnum(row["physics_score"]) is not None else -1.0),
        -(fnum(row["esmf_pre_score"]) or -1.0),
        row["design_id"],
    ))

    ranked_recs = [rec for rec in merged if rec.get("physics") is not None and rec.get("sequence")]
    ranked_recs.sort(key=lambda rec: (-(rec["physics"] or -1), -(rec["ipsae"] or -1), rec["design_id"]))
    ranked_rows = []
    for rank, rec in enumerate(ranked_recs, 1):
        row = materialize(rec, len(known), rec.get("_dev"), rec.get("_ortho"), rec.get("_chai"), rec.get("_cloud"))
        row["rank"] = rank
        ranked_rows.append(row)

    top = select_top40(merged, cluster_aligner)
    top_fasta = []
    for i, rec in enumerate(top, 1):
        header = (
            f"{rec['design_id']} rank={i} role={rec.get('_top_role')} cluster={rec.get('cluster_id')} "
            f"physics={rec['physics']:.4f} ipsae={rec['ipsae']:.4f} iptm={rec['iptm']:.4f} "
            f"hotspots={rec['hot']['chem_hotspot_count']} cys=0 "
            f"identity={rec['max_ident']:.4f} route={rec['route'].replace(' ', '_')}"
        )
        top_fasta.append((header, rec["sequence"]))
    champions = [rec for rec in top if rec.get("_top_role") == "champion"]
    if len(champions) >= 2:
        max_pair, pair_a, pair_b = max_pairwise_global_identity(champions, cluster_aligner)
        print(
            f"[top32] pairwise max global_identity={max_pair:.4f} "
            f"pair={pair_a} vs {pair_b} n={len(champions)}"
        )
    seqs = [rec["sequence"] for rec in top]
    print(f"[top40] n={len(top)} unique_sequences={len(set(seqs))} champions={len(champions)} runners={len(top) - len(champions)}")

    need = select_need_fastrelax(merged)
    need_fasta = []
    for rec in need:
        header = (
            f"{rec['design_id']} pool={rec['pool']} ipsae={rec['ipsae']:.4f} "
            f"iptm={rec['iptm']:.4f} esmf_pre_score={rec['esmf_pre_score']:.4f} "
            f"cys={rec['hot']['cys_count']} hotspots={rec['hot']['chem_hotspot_count']}"
        )
        need_fasta.append((header, rec["sequence"]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_path = OUT_DIR / "master_all_esmfold2_v3.csv"
    ranked_path = OUT_DIR / "master_ranked_v3.csv"
    top_path = OUT_DIR / "master_v3_top40_diverse.fasta"
    need_path = OUT_DIR / "master_v3_need_fastrelax.fasta"
    write_csv(all_path, ALL_FIELDS, rows)
    write_csv(ranked_path, RANK_FIELDS, ranked_rows)
    write_fasta(top_path, top_fasta)
    write_fasta(need_path, need_fasta)

    # Sanity: v2 physics reproduced when the same FastRelax numbers are still attached.
    v2_path = ROOT / "runs" / "master_leaderboard" / "master_ranked_v2.csv"
    n_cmp = n_close = n_exact = 0
    max_abs = 0.0
    if v2_path.is_file():
        v2 = {row["design_id"]: row for row in read_csv(v2_path)}
        for row in ranked_rows:
            old = v2.get(row["design_id"])
            if not old:
                continue
            if "".join(old.get("sequence", "").split()).upper() != row["sequence"]:
                continue
            new_s = fnum(row["physics_score"])
            old_s = fnum(old.get("physics_score"))
            if new_s is None or old_s is None:
                continue
            n_cmp += 1
            diff = abs(new_s - old_s)
            if diff > max_abs:
                max_abs = diff
            if fmt(new_s) == str(old.get("physics_score") or "").strip():
                n_exact += 1
            if diff <= 0.002:
                n_close += 1
    n_safe = sum(1 for rec in merged if rec.get("safety_pass"))
    n_zero_hot = sum(1 for rec in top if rec["hot"]["chem_hotspot_count"] == 0)
    elapsed = time.perf_counter() - t0
    print("[master-v3] DONE")
    print(f"  pools={pool_counts}")
    print(f"  raw_rows={len(raw)} unique={len(grouped)} missing_sequence={missing_seq}")
    print(f"  fastrelax_joined={sum(1 for rec in merged if rec.get('physics') is not None)}")
    print(f"  ranked={len(ranked_rows)} top40={len(top)} zero_hotspot_in_top40={n_zero_hot} need_fastrelax={len(need)}")
    print(
        f"  safety_pass={n_safe} known_db={len(known)} "
        f"v2_physics_exact={n_exact}/{n_cmp} v2_physics_close={n_close}/{n_cmp} max_abs={max_abs:.8f}"
    )
    print(f"  all={all_path}")
    print(f"  ranked={ranked_path}")
    print(f"  top40={top_path}")
    print(f"  need_fastrelax={need_path}")
    print(f"  elapsed_sec={elapsed:.2f}")
    if not rows:
        raise SystemExit(2)
    if n_cmp != 227 or n_exact != 227 or max_abs != 0.0:
        print(
            f"[master-v3] FAIL v2 physics drift: exact={n_exact}/{n_cmp} max_abs={max_abs:.8f} "
            "(expected 227/227 and max_abs=0)"
        )
        raise SystemExit(4)


if __name__ == "__main__":
    main()
