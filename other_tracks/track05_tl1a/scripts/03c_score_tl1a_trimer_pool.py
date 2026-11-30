#!/usr/bin/env python3
"""Score the Wave-1 TL1A pool with the official full-trimer ESMFold2 ipSAE protocol.

Imports score_panel, JSON_DIR, STRUCT_DIR and read_dimer_table from
03b_score_tl1a_trimer_esmfold2.py so structures and metrics reuse
runs/02_esmfold2_official/trimer/. Protocol stays A+B+C WT plus target.a3m,
binder with no MSA, seed 0, 1 sample, chunk_size 64, bf16.

Fold order is PXDesign, then RFdiffusion3 176122, then mosaic_boltz2,
then any other passing sequences that do not already have a metrics JSON.
Cached designs are copied into the Wave-1 CSV and are not folded again.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
OUT_DIR = TRACK / "runs" / "02_esmfold2_official"
POOL_CSV = OUT_DIR / "master_pool_wave1.csv"
WAVE_CSV = OUT_DIR / "esmfold2_trimer_wave1.csv"

_spec = importlib.util.spec_from_file_location(
    "tl1a_esmfold2_trimer",
    TRACK / "scripts" / "03b_score_tl1a_trimer_esmfold2.py",
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

score_panel = _mod.score_panel
JSON_DIR = _mod.JSON_DIR
STRUCT_DIR = _mod.STRUCT_DIR
read_dimer_table = _mod.read_dimer_table
dimer_fields = _mod.dimer_fields

GROUP_ORDER = {
    "pxdesign_web": 0,
    "rfd3_176122": 1,
    "mosaic_boltz2": 2,
    "bindcraft_trimer": 3,
    "bindcraft": 4,
}


def load_pool(path: Path) -> list[dict]:
    if not path.is_file():
        raise SystemExit(f"missing wave-1 pool: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("pass_hard", "1") in {"1", "True", "true"}]
    rows.sort(key=lambda row: (GROUP_ORDER.get(row.get("origin", ""), 9), int(row.get("group_index") or 0), row["design_id"]))
    return rows


def main() -> None:
    rows = load_pool(POOL_CSV)
    dimer_table = read_dimer_table(OUT_DIR / "esmfold2_official_scores.csv")
    panel = []
    n_cached = 0
    by_origin: dict[str, int] = {}
    todo_origin: dict[str, int] = {}
    for row in rows:
        design_id = row["design_id"].strip()
        origin = row.get("origin") or ""
        by_origin[origin] = by_origin.get(origin, 0) + 1
        cached = (JSON_DIR / f"{design_id}.json").is_file()
        if cached:
            n_cached += 1
        else:
            todo_origin[origin] = todo_origin.get(origin, 0) + 1
        panel.append({
            "design_id": design_id,
            "sequence": "".join(row["sequence"].split()).upper(),
            "origin": origin,
            "dimer": dimer_fields(dimer_table.get(design_id)),
        })
    if not panel:
        raise SystemExit("wave-1 pool is empty")
    print(
        f"[wave1] pool={len(panel)} cached_json={n_cached} to_fold={len(panel) - n_cached}",
        flush=True,
    )
    print(
        "[wave1] pool_origins " + " ".join(f"{key}={value}" for key, value in sorted(by_origin.items())),
        flush=True,
    )
    print(
        "[wave1] to_fold_origins " + " ".join(f"{key}={value}" for key, value in sorted(todo_origin.items())),
        flush=True,
    )
    print(f"[wave1] json_dir={JSON_DIR}", flush=True)
    print(f"[wave1] struct_dir={STRUCT_DIR}", flush=True)
    print(f"[wave1] csv={WAVE_CSV}", flush=True)
    sys.exit(score_panel(panel, WAVE_CSV, probe_gate=False))


if __name__ == "__main__":
    main()
