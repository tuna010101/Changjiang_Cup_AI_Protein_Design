#!/usr/bin/env python3
"""Multi-seed Official Full-Trimer ESMFold2 runner (reuses 03b protocol with explicit --seeds)."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"

_spec = importlib.util.spec_from_file_location(
    "tl1a_esmfold2_trimer",
    TRACK / "scripts" / "03b_score_tl1a_trimer_esmfold2.py",
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def read_fasta(path: Path) -> list[tuple[str, str]]:
    items, cur, buf = [], None, []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith(">"):
            if cur is not None:
                items.append((cur, "".join(buf).upper()))
            cur = s[1:].split()[0]
            buf = []
        else:
            buf.append(s)
    if cur is not None:
        items.append((cur, "".join(buf).upper()))
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seeds", required=True, help="Comma-separated seeds, e.g. 1,2")
    args = ap.parse_args()

    items = read_fasta(Path(args.fasta))
    dimer_table = mod.read_dimer_table(TRACK / "runs/02_esmfold2_official/esmfold2_official_scores.csv")
    base_out = Path(args.out_dir)

    for s_str in args.seeds.split(","):
        s_str = s_str.strip()
        if not s_str:
            continue
        seed = int(s_str)
        out = base_out / f"seed_{seed}"
        out.mkdir(parents=True, exist_ok=True)
        mod.SEED = seed
        mod.OUT_ROOT = out
        mod.STRUCT_DIR = out / "structures"
        mod.JSON_DIR = out / "metrics"
        mod.PROBE_JSON = out / "esmfold2_trimer_probe.json"
        panel = [
            {
                "design_id": did,
                "sequence": seq,
                "origin": f"seed_{seed}",
                "dimer": mod.dimer_fields(dimer_table.get(did)),
            }
            for did, seq in items
        ]
        csv_path = out / f"esmfold2_trimer_seed_{seed}.csv"
        print(f"[5seed] START seed={seed} n={len(panel)} csv={csv_path}", flush=True)
        rc = mod.score_panel(panel, csv_path, probe_gate=False)
        if rc != 0:
            raise SystemExit(rc)


if __name__ == "__main__":
    main()
