#!/usr/bin/env python3
"""C3-invariant trimer geometry by all 6 chain permutations.

Predicted chains A, B and C are the same TL1A sequence, so the crystal
mapping is the permutation in itertools.permutations(('A','B','C')) with
the lowest Cα RMSD onto 2RE9 chains A, B and C. Chain-C distance, glycan
distance and hotspot contacts are reported in that frame.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from itertools import permutations
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
OUT = TRACK / "runs" / "02_esmfold2_official" / "local_wave2"
WAVE1_CSV = TRACK / "runs" / "02_esmfold2_official" / "esmfold2_trimer_wave1.csv"
LOCAL_CSV = OUT / "esmfold2_trimer_local_wave2.csv"

_spec = importlib.util.spec_from_file_location(
    "tl1a_esmfold2_trimer",
    TRACK / "scripts" / "03b_score_tl1a_trimer_esmfold2.py",
)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)

CRYSTAL_ORDER = ("A", "B", "C")
FIELDS = [
    "design_id", "origin", "source_csv", "trimer_ipsae_max", "trimer_iptm",
    "trimer_plddt_binder", "length",
    "c3_perm", "c3_rmsd", "c3_rmsd_second", "c3_n_perms",
    "c3_chainC_xtal_A", "c3_chainC_clash_2p2", "c3_chainC_pred_A",
    "c3_glycan_xtal_A", "c3_glycan_model_A",
    "c3_hotspot_ca_10A", "c3_floor_ca_10A", "c3_rim_ca_10A",
    "identity_rmsd_ABC", "scorer_align_rmsd_ABC",
]


def common_ca(rec, crystal_chain):
    pred_pts = []
    xtal_pts = []
    for uniprot, xyz in rec["ca_u"].items():
        if uniprot in crystal_chain["ca_u"]:
            pred_pts.append(xyz)
            xtal_pts.append(crystal_chain["ca_u"][uniprot])
    return np.asarray(pred_pts, dtype=np.float64), np.asarray(xtal_pts, dtype=np.float64)


def site_contacts(parsed, binder_ca, perm, table) -> int:
    total = 0
    for pred_name, xtal_name in zip(perm, CRYSTAL_ORDER):
        sites = table.get(xtal_name)
        if not sites:
            continue
        total += mod.dimer.contacts_10a(parsed[pred_name]["ca_u"], binder_ca, sites)
    return total


def glycan_model(pred_st, binder_heavy) -> float | None:
    vals = []
    for name in CRYSTAL_ORDER:
        chain = pred_st[0][name]
        residues = mod.dimer.polymer_residues(chain)
        for block in mod.glycan_heavy(chain, residues):
            vals.append(mod.dimer.min_dist(binder_heavy, block))
    finite = [v for v in vals if np.isfinite(v)]
    if not finite:
        return None
    return float(min(finite))


def c3_frame(cif_path: Path, crystal, wt: str) -> dict:
    import gemmi

    pred_st = gemmi.read_structure(str(cif_path))
    parsed = mod.parse_prediction(pred_st, wt)
    for name in CRYSTAL_ORDER:
        rec = parsed.get(name)
        if rec is None or rec["seq"] != wt:
            raise RuntimeError(f"{cif_path.name} missing WT chain {name}")
    binder = parsed.get(mod.BINDER_CHAIN)
    if binder is None or binder["seq"] == wt:
        others = [(name, rec) for name, rec in parsed.items() if rec["seq"] != wt]
        if len(others) != 1:
            raise RuntimeError(f"{cif_path.name} binder parse failed")
        binder = others[0][1]
    trials = []
    for perm in permutations(CRYSTAL_ORDER):
        mobile_parts = []
        target_parts = []
        for pred_name, xtal_name in zip(perm, CRYSTAL_ORDER):
            pred_pts, xtal_pts = common_ca(parsed[pred_name], crystal[xtal_name])
            if pred_pts.shape[0] < 50:
                raise RuntimeError(
                    f"{cif_path.name} perm {perm} chain {pred_name}->{xtal_name} "
                    f"common CA {pred_pts.shape[0]}"
                )
            mobile_parts.append(pred_pts)
            target_parts.append(xtal_pts)
        mobile = np.concatenate(mobile_parts, axis=0)
        target = np.concatenate(target_parts, axis=0)
        apply = mod.dimer.kabsch_apply(mobile, target)
        aligned = apply(mobile)
        rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=-1))))
        binder_h = apply(binder["heavy"])
        xtal_c = mod.dimer.min_dist(binder_h, crystal["C"]["heavy"])
        pred_c = mod.dimer.min_dist(binder["heavy"], parsed[perm[2]]["heavy"])
        gly_vals = []
        for xtal_name in CRYSTAL_ORDER:
            for gly in mod.dimer.GLYCANS:
                atoms = crystal[xtal_name]["heavy_u"].get(gly)
                if atoms is not None and len(atoms):
                    gly_vals.append(mod.dimer.min_dist(binder_h, atoms))
        gly_xtal = float(min(gly_vals)) if gly_vals else float("nan")
        trials.append({
            "perm": "".join(perm),
            "rmsd": rmsd,
            "hotspot": site_contacts(parsed, binder["ca"], perm, mod.HOTSPOT),
            "floor": site_contacts(parsed, binder["ca"], perm, mod.dimer.FLOOR),
            "rim": site_contacts(parsed, binder["ca"], perm, mod.dimer.RIM),
            "xtal_c": xtal_c,
            "pred_c": pred_c,
            "clash": mod.dimer.n_close(binder_h, crystal["C"]["heavy"], 2.2),
            "gly_xtal": gly_xtal,
        })
    trials.sort(key=lambda row: (row["rmsd"], -row["hotspot"], -(row["xtal_c"] if np.isfinite(row["xtal_c"]) else -1e9)))
    best = trials[0]
    second = trials[1]["rmsd"] if len(trials) > 1 else float("nan")
    identity = next(row for row in trials if row["perm"] == "ABC")
    model_gly = glycan_model(pred_st, binder["heavy"])
    return {
        "c3_perm": best["perm"],
        "c3_rmsd": round(best["rmsd"], 3),
        "c3_rmsd_second": round(second, 3),
        "c3_n_perms": len(trials),
        "c3_chainC_xtal_A": None if not np.isfinite(best["xtal_c"]) else round(best["xtal_c"], 2),
        "c3_chainC_clash_2p2": best["clash"],
        "c3_chainC_pred_A": None if not np.isfinite(best["pred_c"]) else round(best["pred_c"], 2),
        "c3_glycan_xtal_A": None if not np.isfinite(best["gly_xtal"]) else round(best["gly_xtal"], 2),
        "c3_glycan_model_A": None if model_gly is None else round(model_gly, 2),
        "c3_hotspot_ca_10A": best["hotspot"],
        "c3_floor_ca_10A": best["floor"],
        "c3_rim_ca_10A": best["rim"],
        "identity_rmsd_ABC": round(identity["rmsd"], 3),
    }


def load_rows(path: Path, source: str) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row.get("status") not in {None, "", "ok"}:
                continue
            if row.get("trimer_ipsae_max", "") == "":
                continue
            row["source_csv"] = source
            rows.append(row)
    return rows


def main() -> None:
    wt = mod.dimer.read_wt()
    mod.assert_hotspots(wt)
    _path, crystal = mod.dimer.load_crystal()
    jobs = [("wave1", WAVE1_CSV), ("local_wave2", LOCAL_CSV)]
    scored = []
    for source, path in jobs:
        scored.extend(load_rows(path, source))
    if not scored:
        raise SystemExit("no scored rows")
    out_rows = []
    n_checked = 0
    for row in scored:
        design_id = row["design_id"]
        cif = mod.STRUCT_DIR / f"{design_id}.cif"
        if not cif.is_file():
            continue
        frame = c3_frame(cif, crystal, wt)
        scorer_rmsd = row.get("align_rmsd_ABC", "")
        if scorer_rmsd != "" and abs(float(scorer_rmsd) - frame["identity_rmsd_ABC"]) > 0.02:
            raise SystemExit(
                f"{design_id} identity RMSD {frame['identity_rmsd_ABC']} "
                f"!= scorer align_rmsd_ABC {scorer_rmsd}"
            )
        n_checked += 1
        out_rows.append({
            "design_id": design_id,
            "origin": row.get("origin", ""),
            "source_csv": row["source_csv"],
            "trimer_ipsae_max": row.get("trimer_ipsae_max", ""),
            "trimer_iptm": row.get("trimer_iptm", ""),
            "trimer_plddt_binder": row.get("trimer_plddt_binder", ""),
            "length": row.get("length", ""),
            "scorer_align_rmsd_ABC": scorer_rmsd,
            **frame,
        })
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "c3_geometry_wave1_local.csv"
    with dest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)
    local = [row for row in out_rows if row["source_csv"] == "local_wave2"]
    wave1 = [row for row in out_rows if row["source_csv"] == "wave1"]
    print(f"[c3] structures={len(out_rows)} identity_rmsd_matches={n_checked} csv={dest}", flush=True)
    print(f"[c3] wave1={len(wave1)} local_wave2={len(local)}", flush=True)

    def summarize(label: str, rows: list[dict]) -> None:
        if not rows:
            print(f"[c3] {label}: empty", flush=True)
            return
        ipsae = [float(row["trimer_ipsae_max"]) for row in rows]
        rmsd = [float(row["c3_rmsd"]) for row in rows]
        hot = [int(row["c3_hotspot_ca_10A"]) for row in rows]
        cc = [float(row["c3_chainC_xtal_A"]) for row in rows if row["c3_chainC_xtal_A"] not in ("", None)]
        gly = [float(row["c3_glycan_xtal_A"]) for row in rows if row["c3_glycan_xtal_A"] not in ("", None)]
        compat = sum(
            float(row["c3_chainC_xtal_A"]) >= 3.0 and float(row["c3_glycan_xtal_A"]) >= 3.0
            for row in rows
            if row["c3_chainC_xtal_A"] not in ("", None) and row["c3_glycan_xtal_A"] not in ("", None)
        )
        print(
            f"[c3] {label} n={len(rows)} ipSAE_max={max(ipsae):.4f} "
            f"ipSAE>=0.50={sum(v >= 0.50 for v in ipsae)} "
            f"c3_rmsd_med={sorted(rmsd)[len(rmsd)//2]:.3f} "
            f"hotspot_max={max(hot)} chainC>=3_and_glycan>=3={compat} "
            f"chainC_med={sorted(cc)[len(cc)//2]:.2f} glycan_med={sorted(gly)[len(gly)//2]:.2f}",
            flush=True,
        )

    summarize("wave1", wave1)
    summarize("local_wave2", local)
    summarize("merged", out_rows)
    ranked = sorted(local, key=lambda row: float(row["trimer_ipsae_max"]), reverse=True)
    print(
        "[top] rank design_id origin ipSAE ipTM pLDDT c3_perm c3_rmsd chainC_xtal chainC_pred glycan_xtal glycan_model hotspot floor rim clash",
        flush=True,
    )
    for i, row in enumerate(ranked[:15], start=1):
        print(
            f"[top] {i} {row['design_id']} {row['origin']} "
            f"ipSAE={row['trimer_ipsae_max']} ipTM={row['trimer_iptm']} "
            f"pLDDT={row['trimer_plddt_binder']} perm={row['c3_perm']} "
            f"rmsd={row['c3_rmsd']} chainC_xtal={row['c3_chainC_xtal_A']} "
            f"chainC_pred={row['c3_chainC_pred_A']} glycan_xtal={row['c3_glycan_xtal_A']} "
            f"glycan_model={row['c3_glycan_model_A']} hotspot={row['c3_hotspot_ca_10A']} "
            f"floor={row['c3_floor_ca_10A']} rim={row['c3_rim_ca_10A']} "
            f"clash={row['c3_chainC_clash_2p2']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
