#!/usr/bin/env python3
"""Prepare Adaptyv 42-design blind test set (sequences separated from ground truth)
and initial IL-7Ra known minibinder novelty database.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
REPO = ROOT / "data" / "benchmark" / "rfdiff_il7ra"
BENCH_DIR = ROOT / "data" / "benchmark"
NOVELTY_DIR = ROOT / "data" / "novelty_db"


def read_fasta(path: Path) -> dict[str, str]:
    seqs = {}
    name = None
    buf = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                seqs[name] = "".join(buf)
            name = line[1:].split()[0]
            buf = []
        else:
            buf.append(line)
    if name is not None:
        seqs[name] = "".join(buf)
    return seqs


def main():
    # 1. Read original 95 sequences & screening table
    raw_seqs = read_fasta(REPO / "original_data" / "IL7Ra_binders_sequences.fasta")
    screening = {}
    with open(REPO / "original_data" / "IL7Ra_binders_screening_results.csv") as f:
        for row in csv.DictReader(f):
            design_id = row["RFdiffusion_output"].strip()
            af2_id = row["AF2_prediction"].strip()
            screening[design_id] = {
                "design_id": design_id,
                "af2_id": af2_id,
                "seq": raw_seqs[af2_id],
                "orig_monomeric": row["Monomeric"].strip(),
                "orig_binder": row["Binder"].strip(),
            }

    # 2. Read original BLI kinetics if available
    orig_bli = {}
    bli_path = REPO / "original_data" / "bli_binding_data.csv"
    if bli_path.exists():
        with open(bli_path) as f:
            reader = csv.DictReader(f)
            print("Original BLI columns:", reader.fieldnames)
            for row in reader:
                orig_bli[list(row.values())[0].strip()] = row

    # 3. Read Adaptyv 42-design retest kinetic summary
    adaptyv_rows = []
    with open(REPO / "affinity_characterization" / "kinetic_measurement_summary.csv") as f:
        for row in csv.DictReader(f):
            name = row["Name"].strip()
            if name.startswith("Blank"):
                continue
            assert name in screening, f"Missing sequence for {name}"
            info = screening[name]
            kd_str = row["KD (M)"].strip()
            kd_nm = None
            if kd_str and not kd_str.startswith(">"):
                try:
                    kd_nm = float(kd_str) * 1e9
                except ValueError:
                    pass
            adaptyv_rows.append({
                "design_id": name,
                "length": len(info["seq"]),
                "sequence": info["seq"],
                "orig_binder": info["orig_binder"],
                "adaptyv_binder": row["Binder"].strip(),
                "adaptyv_kd_str": kd_str,
                "adaptyv_kd_nM": f"{kd_nm:.2f}" if kd_nm is not None else "",
                "adaptyv_loading": row["Loading"].strip(),
                "adaptyv_kon": row["Kon (1/Ms)"].strip(),
                "adaptyv_koff": row["Koff (1/s)"].strip(),
            })

    # Sort deterministically by design_id so order does NOT leak KD!
    adaptyv_rows.sort(key=lambda r: int(r["design_id"].split("_")[-1]))

    # Write BLIND fasta (ONLY id + sequence, strictly no labels)
    blind_fasta = BENCH_DIR / "blind_42_sequences.fasta"
    with open(blind_fasta, "w") as f:
        for r in adaptyv_rows:
            f.write(f">{r['design_id']}\n{r['sequence']}\n")

    # Write separate ground-truth table (ONLY to be read AFTER blind ranking!)
    gt_csv = BENCH_DIR / "blind_42_ground_truth.csv"
    with open(gt_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(adaptyv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(adaptyv_rows)

    # Write novelty DB (all 32 orig positives + any Adaptyv confirmed positives -> all 95 RFdiffusion designs for maximum safety)
    novelty_fasta = NOVELTY_DIR / "known_il7ra_rfdiffusion95.fasta"
    with open(novelty_fasta, "w") as f:
        for did, info in sorted(screening.items(), key=lambda kv: int(kv[0].split("_")[-1])):
            f.write(f">{did}|orig_binder={info['orig_binder']}\n{info['seq']}\n")

    # Summary stats
    n_total = len(adaptyv_rows)
    n_orig_pos = sum(1 for r in adaptyv_rows if r["orig_binder"] == "True")
    n_adap_pos = sum(1 for r in adaptyv_rows if r["adaptyv_binder"] in ("strong", "weak"))
    n_adap_strong = sum(1 for r in adaptyv_rows if r["adaptyv_binder"] == "strong")
    n_in_len = sum(1 for r in adaptyv_rows if 40 <= r["length"] <= 100)
    kds = sorted(float(r["adaptyv_kd_nM"]) for r in adaptyv_rows if r["adaptyv_kd_nM"])
    print(f"Prepared blind_42 set: n={n_total}, len in [40,100]={n_in_len}")
    print(f"  orig_pos={n_orig_pos}, adaptyv_any_binder={n_adap_pos} (strong={n_adap_strong})")
    print(f"  fitted KDs (n={len(kds)}): best={kds[0]:.2f} nM, top5={kds[:5]}")
    print(f"  length range: {min(r['length'] for r in adaptyv_rows)}..{max(r['length'] for r in adaptyv_rows)} aa")


if __name__ == "__main__":
    main()
