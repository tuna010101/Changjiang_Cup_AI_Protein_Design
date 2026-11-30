#!/usr/bin/env python3
"""Remote full-trimer ESMFold2 ipSAE for a prepared FASTA.

Protocol is scripts/03b_score_tl1a_trimer_esmfold2.py unchanged:
A+B+C WT with target.a3m, binder with no MSA, seed 0, 1 sample,
chunk_size 64, esmc bf16. Outputs go to an explicit directory
(remote_wave1) so they do not share the local trimer/ cache.
"""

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


def read_batch(path: Path) -> list[tuple[str, str, str]]:
    items: list[tuple[str, str, str]] = []
    header = None
    buf: list[str] = []

    def flush() -> None:
        if header is None:
            return
        token = header.split()[0]
        origin = ""
        for part in header.split()[1:]:
            if part.startswith("origin="):
                origin = part.split("=", 1)[1]
        items.append((token, "".join(buf).upper(), origin))

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            flush()
            header = line[1:]
            buf = []
        else:
            buf.append("".join(line.split()))
    flush()
    return items


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument(
        "--dimer_csv",
        default=str(TRACK / "runs/02_esmfold2_official/esmfold2_official_scores.csv"),
    )
    ap.add_argument(
        "--csv_name",
        default="esmfold2_trimer_remote_wave1.csv",
        help="CSV filename written inside --out_dir. Folding protocol is unchanged.",
    )
    args = ap.parse_args()
    fasta = Path(args.fasta)
    out = Path(args.out_dir)
    if not fasta.is_file():
        raise SystemExit(f"missing fasta: {fasta}")
    out.mkdir(parents=True, exist_ok=True)
    mod.OUT_ROOT = out
    mod.STRUCT_DIR = out / "structures"
    mod.JSON_DIR = out / "metrics"
    mod.PROBE_JSON = out / "esmfold2_trimer_probe.json"
    dimer_table = mod.read_dimer_table(Path(args.dimer_csv))
    panel = []
    seen = set()
    for design_id, seq, origin in read_batch(fasta):
        if design_id in seen:
            continue
        if any(aa not in "ARNDCQEGHILKMFPSTWYV" for aa in seq):
            raise SystemExit(f"nonstandard residue in {design_id}")
        seen.add(design_id)
        panel.append({
            "design_id": design_id,
            "sequence": seq,
            "origin": origin,
            "dimer": mod.dimer_fields(dimer_table.get(design_id)),
        })
    if not panel:
        raise SystemExit(f"no sequences in {fasta}")
    csv_name = Path(args.csv_name).name
    if csv_name != args.csv_name or not csv_name.endswith(".csv"):
        raise SystemExit(f"csv_name must be a .csv basename, got {args.csv_name}")
    csv_path = out / csv_name
    print(
        f"[remote-esmfold2] n={len(panel)} first={panel[0]['design_id']} "
        f"last={panel[-1]['design_id']} csv={csv_path}",
        flush=True,
    )
    sys.exit(mod.score_panel(panel, csv_path, probe_gate=False))


if __name__ == "__main__":
    main()
