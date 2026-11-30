#!/usr/bin/env python3
"""Read-only 193-aa core binder Cα RMSD audit across ESMFold2 / Protenix / Boltz-2 / Chai-1.

Scans existing structure files only. Writes
runs/master_leaderboard_v3/consensus_rmsd193_audit.csv.
Does not modify model outputs or scores.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/changjiang")
sys.path.insert(0, str(ROOT / "scripts"))

from ipsae_utils import kabsch_target_aligned_binder_rmsd  # noqa: E402
from importlib.machinery import SourceFileLoader

chai_mod = SourceFileLoader(
    "score_chai1_local", str(ROOT / "scripts" / "15_score_chai1_local.py")
).load_module()

TARGET_LEN = 219
CORE = slice(16, 209)
OUT_CSV = ROOT / "runs" / "master_leaderboard_v3" / "consensus_rmsd193_audit.csv"

# Higher rank wins when the same design was written more than once.
RUN_RANK = {
    "orthogonal_wave4_expand": 50,
    "chai1_wave4_expand": 50,
    "orthogonal_pxdesign_b3": 40,
    "orthogonal_morning_stars": 30,
    "orthogonal_master_v3_top40": 20,
    "chai1_master_v3_top40": 20,
    "orthogonal_master_v2_top50": 10,
}


def fnum(value):
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "null"}:
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if number != number:
        return None
    return number


def run_rank(path: Path) -> int:
    for part in path.parts:
        if part in RUN_RANK:
            return RUN_RANK[part]
    return 0


def read_csv(path: Path) -> list[dict]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def prefer(store: dict, key: str, value, source: Path) -> None:
    if value is None or not key:
        return
    rank = run_rank(source)
    old = store.get(key)
    if old is None or rank >= old[0]:
        store[key] = (rank, value, str(source))


def load_npz_ca(path: Path) -> tuple[np.ndarray, np.ndarray] | None:
    try:
        with np.load(path) as data:
            target = np.asarray(data["target_ca"], dtype=np.float64)
            binder = np.asarray(data["binder_ca"], dtype=np.float64)
    except (OSError, ValueError, KeyError):
        return None
    if target.ndim != 2 or binder.ndim != 2 or target.shape[1] != 3 or binder.shape[1] != 3:
        return None
    if not np.isfinite(target).all() or not np.isfinite(binder).all():
        return None
    return target, binder


def chai_ca(path: Path, binder_len: int) -> tuple[np.ndarray, np.ndarray] | None:
    chains = chai_mod._cif_ca_stdlib(path)
    if len(chains) < 2:
        return None
    target = None
    binder = None
    for atoms in chains.values():
        coords = np.asarray([[x, y, z] for _i, x, y, z, _b in atoms], dtype=np.float64)
        if coords.shape[0] == TARGET_LEN and target is None:
            target = coords
        elif coords.shape[0] == binder_len and binder is None:
            binder = coords
    if target is None or binder is None:
        return None
    if not np.isfinite(target).all() or not np.isfinite(binder).all():
        return None
    return target, binder


def rmsd193(ref_t, ref_b, other_t, other_b) -> float | None:
    if ref_t.shape[0] != TARGET_LEN or other_t.shape[0] != TARGET_LEN:
        return None
    if ref_b.shape[0] != other_b.shape[0] or ref_b.shape[0] < 1:
        return None
    core_ref = ref_t[CORE]
    core_other = other_t[CORE]
    if core_ref.shape[0] != 193 or core_other.shape[0] != 193:
        return None
    return float(kabsch_target_aligned_binder_rmsd(core_ref, ref_b, core_other, other_b))


def main() -> None:
    runs = ROOT / "runs"
    esm_score: dict[str, tuple] = {}
    ptx_score: dict[str, tuple] = {}
    btz_score: dict[str, tuple] = {}
    chai_score: dict[str, tuple] = {}
    sequences: dict[str, str] = {}

    for path in runs.glob("esmfold2_*/esmfold2_summary.csv"):
        for row in read_csv(path):
            did = (row.get("design_id") or "").strip().split()
            if not did:
                continue
            did = did[0]
            prefer(esm_score, did, fnum(row.get("esmfold2_ipsae_max") or row.get("esmfold2_ipsae")), path)
            seq = "".join((row.get("sequence") or "").split()).upper()
            if seq:
                sequences.setdefault(did, seq)

    for path in list(runs.glob("*/orthogonal_summary.csv")) + list(runs.glob("*/*orthogonal*.csv")):
        for row in read_csv(path):
            did = (row.get("design_id") or "").strip().split()
            if not did:
                continue
            did = did[0]
            prefer(ptx_score, did, fnum(row.get("protenix_ipsae_max")), path)
            prefer(btz_score, did, fnum(row.get("boltz2_ipsae_max")), path)
            seq = "".join((row.get("sequence") or "").split()).upper()
            if seq:
                sequences.setdefault(did, seq)

    chai_tables = list(runs.glob("chai1_*/chai1_summary.csv"))
    chai_tables += list(runs.glob("orthogonal_*/chai1_summary.csv"))
    for path in chai_tables:
        for row in read_csv(path):
            status = (row.get("status") or "").strip().lower()
            if status and status not in {"ok", "success", "true"}:
                continue
            did = (row.get("design_id") or "").strip().split()
            if not did:
                continue
            did = did[0]
            prefer(chai_score, did, fnum(row.get("chai1_iptm")), path)
            seq = "".join((row.get("sequence") or "").split()).upper()
            if seq:
                sequences.setdefault(did, seq)

    def index_files(pattern: str) -> dict[str, Path]:
        found: dict[str, tuple[int, Path]] = {}
        for path in runs.glob(pattern):
            if not path.is_file() or path.stat().st_size == 0:
                continue
            did = path.stem
            rank = run_rank(path)
            old = found.get(did)
            if old is None or rank >= old[0]:
                found[did] = (rank, path)
        return {did: path for did, (_rank, path) in found.items()}

    esm_npz = index_files("esmfold2_*/esmfold2/ca_coords/*.npz")
    ptx_npz = index_files("orthogonal_*/protenix/ca_coords/*.npz")
    btz_npz = index_files("orthogonal_*/boltz2/ca_coords/*.npz")
    # also blind / other protenix layouts
    for pattern in (
        "*/protenix/ca_coords/*.npz",
        "*/boltz2/ca_coords/*.npz",
    ):
        extra = index_files(pattern)
        if "protenix" in pattern:
            for did, path in extra.items():
                ptx_npz.setdefault(did, path)
        else:
            for did, path in extra.items():
                btz_npz.setdefault(did, path)

    chai_cif: dict[str, Path] = {}
    for path in runs.glob("**/best_model.cif"):
        if "chai1_" not in str(path) and "orthogonal_" not in str(path):
            continue
        did = path.parent.name
        rank = run_rank(path)
        old = chai_cif.get(did)
        if old is None or rank >= run_rank(old):
            chai_cif[did] = path

    ids = sorted(set(esm_npz) & set(ptx_npz) & set(btz_npz) & set(chai_cif))
    rows = []
    n_skip = 0
    for did in ids:
        esm = load_npz_ca(esm_npz[did])
        ptx = load_npz_ca(ptx_npz[did])
        btz = load_npz_ca(btz_npz[did])
        if esm is None or ptx is None or btz is None:
            n_skip += 1
            continue
        binder_len = int(esm[1].shape[0])
        chai = chai_ca(chai_cif[did], binder_len)
        if chai is None:
            n_skip += 1
            continue
        r_ptx = rmsd193(esm[0], esm[1], ptx[0], ptx[1])
        r_btz = rmsd193(esm[0], esm[1], btz[0], btz[1])
        r_chai = rmsd193(esm[0], esm[1], chai[0], chai[1])
        if None in (r_ptx, r_btz, r_chai):
            n_skip += 1
            continue
        esm_s = esm_score.get(did, (0, None, ""))[1]
        ptx_s = ptx_score.get(did, (0, None, ""))[1]
        btz_s = btz_score.get(did, (0, None, ""))[1]
        chai_s = chai_score.get(did, (0, None, ""))[1]
        scores = [esm_s, ptx_s, btz_s, chai_s]
        worst = min(scores) if all(v is not None for v in scores) else None
        mean3 = float(np.mean([esm_s, ptx_s, btz_s])) if all(v is not None for v in (esm_s, ptx_s, btz_s)) else None
        n_lt = sum(v < 2.2 for v in (r_ptx, r_btz, r_chai))
        seq = sequences.get(did, "")
        rows.append({
            "design_id": did,
            "length": binder_len if not seq else len(seq),
            "sequence": seq,
            "esmfold2_ipsae": "" if esm_s is None else f"{esm_s:.4f}",
            "protenix_ipsae": "" if ptx_s is None else f"{ptx_s:.4f}",
            "boltz2_ipsae": "" if btz_s is None else f"{btz_s:.4f}",
            "chai1_iptm": "" if chai_s is None else f"{chai_s:.4f}",
            "worst4_score": "" if worst is None else f"{worst:.4f}",
            "mean3_ipsae": "" if mean3 is None else f"{mean3:.4f}",
            "rmsd193_ptx": f"{r_ptx:.3f}",
            "rmsd193_btz": f"{r_btz:.3f}",
            "rmsd193_chai": f"{r_chai:.3f}",
            "n_rmsd193_lt22": n_lt,
            "max_rmsd193": f"{max(r_ptx, r_btz, r_chai):.3f}",
            "esm_npz": str(esm_npz[did].relative_to(ROOT)),
            "ptx_npz": str(ptx_npz[did].relative_to(ROOT)),
            "btz_npz": str(btz_npz[did].relative_to(ROOT)),
            "chai_cif": str(chai_cif[did].relative_to(ROOT)),
        })

    rows.sort(key=lambda row: (
        -(fnum(row["worst4_score"]) if fnum(row["worst4_score"]) is not None else -1),
        -(fnum(row["mean3_ipsae"]) if fnum(row["mean3_ipsae"]) is not None else -1),
        row["design_id"],
    ))
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else [
        "design_id", "length", "sequence", "esmfold2_ipsae", "protenix_ipsae", "boltz2_ipsae",
        "chai1_iptm", "worst4_score", "mean3_ipsae", "rmsd193_ptx", "rmsd193_btz", "rmsd193_chai",
        "n_rmsd193_lt22", "max_rmsd193", "esm_npz", "ptx_npz", "btz_npz", "chai_cif",
    ]
    with OUT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[audit] structures_all4={len(ids)} written={len(rows)} skipped={n_skip} -> {OUT_CSV}")
    hit = [row for row in rows if row["design_id"] == "boltz2_core_L96_b011_r0__mpnn_surf_6"]
    if hit:
        row = hit[0]
        print(
            f"[audit] mpnn_surf_6 rmsd193 ptx/btz/chai="
            f"{row['rmsd193_ptx']}/{row['rmsd193_btz']}/{row['rmsd193_chai']}"
        )


if __name__ == "__main__":
    main()
