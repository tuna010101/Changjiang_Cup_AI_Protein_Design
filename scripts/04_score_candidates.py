#!/usr/bin/env python3
"""Unified, resumable Changjiang Cup 2026 IL-7Ra minibinder scoring pipeline.

Supports:
  - esmfold2 : Official Changjiang Cup gate -> ESMFold2Full (biohub/ESMFold2),
               target MSA ONLY, binder single-sequence, no template, 1 seed, 1 sample.
  - protenix : Orthogonal AF3-grade validator -> Protenix2025 (target MSA + no template).
  - boltz2   : Orthogonal full-atom validator -> Boltz2 (target MSA + no template).

Saves per-model JSON caches and mmCIF structures under --out_dir so any interrupted run
resumes cleanly with zero lost GPU time. Outputs merged CSV with cross-model binder CA RMSD,
glycan clash distance, IL-7 epitope contacts, C-term His-tag distance, and developability.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

# Point ALL caches to /root/autodl-tmp/changjiang/cache before importing mosaic/hf/jax
ROOT = Path("/root/autodl-tmp/changjiang")
CACHE_ROOT = ROOT / "cache" / "mosaic"
os.environ.setdefault("MOSAIC_CACHE_DIR", str(CACHE_ROOT))
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "huggingface"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / "cache" / "jax_cache"))
(ROOT / "cache" / "jax_cache").mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
from ipsae_utils import (
    compute_interface_geometry,
    compute_ipsae_from_pae,
    compute_iptm_from_pae_logits,
    compute_sequence_developability,
    kabsch_target_aligned_binder_rmsd,
)


def read_fasta(path: Path) -> list[tuple[str, str]]:
    items = []
    name = None
    buf = []
    for line in path.read_text().splitlines():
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


def seed_mosaic_msa_cache(target_seq: str, local_a3m: Path) -> None:
    """Pre-populate mosaic's MSA cache with our downloaded IL7Ra_21_239_combined.a3m."""
    if not local_a3m.exists():
        return
    msa_dir = CACHE_ROOT / "msa"
    msa_dir.mkdir(parents=True, exist_ok=True)
    seq_hash = hashlib.sha256(target_seq.encode("utf-8")).hexdigest()[:16]
    dst = msa_dir / f"{seq_hash}.a3m"
    if not dst.exists():
        dst.write_text(local_a3m.read_text())
        print(f"[MSA] Seeded mosaic MSA cache: {dst}")


def extract_ca_from_backbone(backbone_coords: np.ndarray, target_len: int, binder_len: int):
    """backbone_coords shape (L_total, 4, 3) where index 1 is CA."""
    ca = np.asarray(backbone_coords[:, 1, :], dtype=np.float64)
    assert ca.shape[0] == target_len + binder_len, f"CA len {ca.shape[0]} != {target_len}+{binder_len}"
    return ca[:target_len], ca[target_len:]


def run_single_model(
    model_name: str,
    target_seq: str,
    candidates: list[tuple[str, str]],
    out_dir: Path,
    seed: int = 0,
    use_upstream_sampler: bool = True,
) -> dict[str, dict]:
    import jax
    from mosaic.structure_prediction import TargetChain

    model_dir = out_dir / model_name
    struct_dir = model_dir / "structures"
    ca_dir = model_dir / "ca_coords"
    json_dir = model_dir / "metrics"
    for d in (struct_dir, ca_dir, json_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Check which candidates still need scoring
    results: dict[str, dict] = {}
    todo: list[tuple[str, str]] = []
    for cid, seq in candidates:
        jf = json_dir / f"{cid}.json"
        if jf.exists():
            results[cid] = json.loads(jf.read_text())
        else:
            todo.append((cid, seq))

    print(f"\n[{model_name}] {len(results)} cached, {len(todo)} to run (seed={seed}).")
    if not todo:
        return results

    # Sort todo by binder length to maximize JAX JIT cache hits
    todo.sort(key=lambda x: len(x[1]))

    t0 = time.time()
    if model_name == "esmfold2":
        from mosaic.models.esmfold2 import ESMFold2Full
        print("[esmfold2] Loading ESMFold2Full (biohub/ESMFold2 + ESMC-6B)...")
        model = ESMFold2Full()
    elif model_name == "protenix":
        from mosaic.models.protenix import Protenix2025
        print("[protenix] Loading Protenix2025...")
        model = Protenix2025()
    elif model_name == "boltz2":
        from mosaic.models.boltz2 import Boltz2
        print("[boltz2] Loading Boltz2...")
        model = Boltz2()
    else:
        raise ValueError(f"Unknown model: {model_name}")
    print(f"[{model_name}] Model loaded in {time.time() - t0:.1f}s.")

    sampler = model.upstream_sampler() if use_upstream_sampler else model.sampler(16)
    recycles = None if (use_upstream_sampler or model_name == "esmfold2") else 4
    key = jax.random.key(seed)
    t_len = len(target_seq)

    for idx, (cid, bseq) in enumerate(todo, 1):
        ts = time.time()
        b_len = len(bseq)
        chains = [
            TargetChain(sequence=target_seq, use_msa=True),
            TargetChain(sequence=bseq, use_msa=False),
        ]
        features, writer = model.target_only_features(chains)
        pred = model.predict(
            features=features,
            writer=writer,
            recycling_steps=recycles,
            sampler=sampler,
            key=key,
        )

        pae = np.asarray(pred.pae, dtype=np.float64)
        plddt = np.asarray(pred.plddt, dtype=np.float64)
        # Normalize pLDDT scale to 0..100 if in 0..1
        if plddt.max() <= 1.5:
            plddt = plddt * 100.0
        # Compute exact ipTM directly from pae_logits (mosaic's pred.iptm is 0.0 when PSSM=None)
        if getattr(pred.model_output, "pae_logits", None) is not None:
            iptm = compute_iptm_from_pae_logits(
                np.asarray(pred.model_output.pae_logits),
                np.asarray(pred.model_output.pae_bins),
                target_len=t_len,
                binder_len=b_len,
                target_first=True,
            )
        else:
            iptm = float(np.asarray(pred.iptm))

        ipsae = compute_ipsae_from_pae(pae, target_len=t_len, binder_len=b_len, target_first=True)
        t_ca, b_ca = extract_ca_from_backbone(
            np.asarray(pred.model_output.backbone_coordinates), t_len, b_len
        )
        geom = compute_interface_geometry(t_ca, b_ca)

        # Save mmCIF and CA numpy array
        cif_path = struct_dir / f"{cid}.cif"
        pred.st.make_mmcif_document().write_file(str(cif_path))
        np.savez_compressed(ca_dir / f"{cid}.npz", target_ca=t_ca, binder_ca=b_ca)

        rec = {
            "design_id": cid,
            "model": model_name,
            "elapsed_sec": round(time.time() - ts, 2),
            "iptm": round(iptm, 4),
            "ipsae_max": round(ipsae["ipsae_max"], 4),
            "ipsae_b2t": round(ipsae["ipsae_binder_to_target"], 4),
            "ipsae_t2b": round(ipsae["ipsae_target_to_binder"], 4),
            "ipsae_d0chn_max": round(ipsae["ipsae_d0chn_max"], 4),
            "pae_inter": round(ipsae["pae_interaction"], 3),
            "pae_top50": round(ipsae["pae_interface_top50"], 3),
            "plddt_target": round(float(plddt[:t_len].mean()), 2),
            "plddt_binder": round(float(plddt[t_len:].mean()), 2),
            **geom,
        }
        (json_dir / f"{cid}.json").write_text(json.dumps(rec, indent=2))
        results[cid] = rec
        print(
            f"[{model_name}] ({idx}/{len(todo)}) {cid} (L={b_len}) | "
            f"ipSAE={rec['ipsae_max']:.3f} (b2t={rec['ipsae_b2t']:.3f}) | "
            f"ipTM={rec['iptm']:.3f} | pLDDT_b={rec['plddt_binder']:.1f} | "
            f"ep={rec['n_il7_epitope_contacts']} gly={rec['min_glycan_ca_dist']:.1f}A | "
            f"{rec['elapsed_sec']:.1f}s",
            flush=True,
        )

    # Free GPU memory before loading next model
    del model
    jax.clear_caches()
    gc.collect()
    return results


# Post-unblinding neural core from the 42-design Adaptyv retest.
# This is NOT a pre-registered metric. consensus_score keeps the original
# RMSD-penalized blend so that unblinding table can still be reproduced.
CALIBRATED_TERMS = (
    ("esmfold2_ipsae_max", 0.40),
    ("esmfold2_iptm", 0.30),
    ("mean_ipsae_all", 0.30),
)
# Review flag only. A minimum cross-model RMSD still above this value means
# every available model pair puts the binder on a different site. It is
# recorded and is not subtracted from calibrated_score.
RMSD_EXTREME_WARNING_A = 8.0


def _finite_or_none(value):
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(out):
        return None
    return out


def calibrated_neural_score(terms: dict) -> float | None:
    """Neural confidence without an RMSD penalty.

    ``0.40 * esmfold2_ipsae_max + 0.30 * esmfold2_iptm + 0.30 * mean_ipsae_all``.
    Missing terms are dropped and the remaining weights are renormalized to 1.
    Returns None when none of the three terms are present.
    """
    acc = 0.0
    weight = 0.0
    for key, term_weight in CALIBRATED_TERMS:
        value = _finite_or_none(terms.get(key))
        if value is None:
            continue
        acc += term_weight * value
        weight += term_weight
    if weight <= 0.0:
        return None
    return acc / weight


def merge_and_save(
    candidates: list[tuple[str, str]],
    model_names: list[str],
    all_results: dict[str, dict[str, dict]],
    out_dir: Path,
    out_csv: Path,
) -> None:
    rows = []
    for cid, seq in candidates:
        dev = compute_sequence_developability(seq)
        row = {"design_id": cid, "sequence": seq, **dev}
        for m in model_names:
            rec = all_results.get(m, {}).get(cid)
            if rec:
                for k in (
                    "ipsae_max", "ipsae_b2t", "ipsae_t2b", "ipsae_d0chn_max",
                    "iptm", "pae_inter", "pae_top50", "plddt_binder", "plddt_target",
                    "n_target_ca_contacts_10A", "n_binder_ca_contacts_10A",
                    "n_il7_epitope_contacts", "n_core_hotspot_contacts",
                    "min_glycan_ca_dist", "n_glycan_clashes_8A", "min_cterm_ca_dist",
                ):
                    row[f"{m}_{k}"] = rec.get(k, "")

        # Cross-model Kabsch target-aligned binder CA RMSDs
        ca_cache = {}
        for m in model_names:
            p = out_dir / m / "ca_coords" / f"{cid}.npz"
            if p.exists():
                d = np.load(p)
                ca_cache[m] = (d["target_ca"], d["binder_ca"])

        for m1, m2, col in (
            ("esmfold2", "protenix", "rmsd_esm_ptx"),
            ("esmfold2", "boltz2", "rmsd_esm_btz"),
            ("protenix", "boltz2", "rmsd_ptx_btz"),
        ):
            if m1 in ca_cache and m2 in ca_cache:
                t1, b1 = ca_cache[m1]
                t2, b2 = ca_cache[m2]
                row[col] = round(kabsch_target_aligned_binder_rmsd(t1, b1, t2, b2), 3)
            else:
                row[col] = ""

        # Retrospective pre-registered blend. consensus_score is an alias of
        # composite_score (they are identical on the 42-design table) and keeps
        # the Gaussian RMSD agreement term so the original unblinding can be
        # reproduced. calibrated_score does not use that penalty: on this cohort
        # the mean-RMSD term drove design_68 (53.2 nM; ESM–Boltz RMSD 1.44 Å)
        # down to 0.0647.
        e_ipsae = _finite_or_none(row.get("esmfold2_ipsae_max", ""))
        e_iptm = _finite_or_none(row.get("esmfold2_iptm", ""))
        p_ipsae = _finite_or_none(row.get("protenix_ipsae_max", ""))
        p_iptm = _finite_or_none(row.get("protenix_iptm", ""))
        b_ipsae = _finite_or_none(row.get("boltz2_ipsae_max", ""))
        b_iptm = _finite_or_none(row.get("boltz2_iptm", ""))

        comps_ipsae = [v for v in (e_ipsae, p_ipsae, b_ipsae) if v is not None]
        comps_iptm = [v for v in (e_iptm, p_iptm, b_iptm) if v is not None]
        if comps_ipsae:
            row["mean_ipsae_all"] = round(float(np.mean(comps_ipsae)), 4)
            row["min_ipsae_all"] = round(float(np.min(comps_ipsae)), 4)
        if comps_iptm:
            row["mean_iptm_all"] = round(float(np.mean(comps_iptm)), 4)

        rmsds = [
            float(row[c]) for c in ("rmsd_esm_ptx", "rmsd_esm_btz", "rmsd_ptx_btz")
            if row.get(c, "") != ""
        ]
        row["composite_score"] = ""
        row["consensus_score"] = ""
        if comps_ipsae and comps_iptm:
            conf = 0.65 * float(np.mean(comps_ipsae)) + 0.35 * float(np.mean(comps_iptm))
            if rmsds:
                agree = float(np.exp(-0.5 * (float(np.mean(rmsds)) / 3.0) ** 2))
                historical = round((conf ** 0.85) * (agree ** 0.15), 4)
            else:
                historical = round(conf, 4)
            row["composite_score"] = historical
            row["consensus_score"] = historical

        if rmsds:
            min_rmsd = float(np.min(rmsds))
            row["min_cross_model_rmsd"] = round(min_rmsd, 3)
            row["rmsd_extreme_warning"] = int(min_rmsd > RMSD_EXTREME_WARNING_A)
        else:
            row["min_cross_model_rmsd"] = ""
            row["rmsd_extreme_warning"] = ""

        calibrated = calibrated_neural_score({
            "esmfold2_ipsae_max": e_ipsae,
            "esmfold2_iptm": e_iptm,
            "mean_ipsae_all": row.get("mean_ipsae_all", ""),
        })
        row["calibrated_score"] = "" if calibrated is None else round(calibrated, 4)

        rows.append(row)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\n[DONE] Saved merged scores ({len(rows)} rows) -> {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True, help="Input binder FASTA")
    ap.add_argument("--target_fasta", default=str(ROOT / "data/target/IL7Ra_21_239.fasta"))
    ap.add_argument("--target_a3m", default=str(ROOT / "data/target/msa/IL7Ra_21_239_combined.a3m"))
    ap.add_argument("--models", default="esmfold2,protenix,boltz2")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_csv", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="Optional limit for smoke testing")
    ap.add_argument("--fast_sampler", action="store_true", help="Use mosaic fast 8-step sampler instead of upstream")
    args = ap.parse_args()

    _, target_seq = read_fasta(Path(args.target_fasta))[0]
    seed_mosaic_msa_cache(target_seq, Path(args.target_a3m))

    candidates = read_fasta(Path(args.fasta))
    if args.limit > 0:
        candidates = candidates[: args.limit]

    out_dir = Path(args.out_dir)
    out_csv = Path(args.out_csv) if args.out_csv else out_dir / "blind_scores.csv"
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]

    all_results = {}
    for m in model_names:
        all_results[m] = run_single_model(
            model_name=m,
            target_seq=target_seq,
            candidates=candidates,
            out_dir=out_dir,
            seed=args.seed,
            use_upstream_sampler=not args.fast_sampler,
        )

    merge_and_save(candidates, model_names, all_results, out_dir, out_csv)


if __name__ == "__main__":
    main()
