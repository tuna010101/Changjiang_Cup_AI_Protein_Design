#!/usr/bin/env python3
"""Official Full-Trimer ESMFold2 scorer for Track 2 (TNF-alpha, Val77-Leu233 x 3 + VHH 100-150 aa).

Interpreter: /root/autodl-tmp/changjiang/envs/esmfold2_uv/bin/python
Protocol: seed=0 (configurable), 1 sample, no template, target_msa=target.a3m, binder_msa=none, bf16.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track02_tnfa"
HF_CACHE = ROOT / "cache" / "mosaic" / "huggingface"
os.environ.setdefault("HF_HOME", str(HF_CACHE))

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(TRACK / "scripts"))

import numpy as np
import torch

from check_novelty import global_alignment_stats, read_fasta
from ipsae_utils import compute_ipsae_from_pae
from tnfa_trimer_geometry import CHAIN_LEN, load_crystal, pose_vs_crystal, seq_liabilities


def load_wt_monomer() -> str:
    items = read_fasta(TRACK / "data" / "pdbs" / "tnfa_official_wt.fasta")
    wt = items[0][1]
    assert len(wt) == CHAIN_LEN, len(wt)
    return wt


def read_fa(path: Path) -> list[tuple[str, str]]:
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


def max_known_identity(seq: str, known: list[tuple[str, str]]) -> tuple[float, str]:
    best_id, best_name = 0.0, ""
    for kname, ks in known:
        idn, cov = global_alignment_stats(seq, ks)
        if cov >= 0.80 and idn > best_id:
            best_id, best_name = idn, kname
    return round(100.0 * best_id, 2), best_name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--origin", default="local")
    args = ap.parse_args()

    from esm.models.esmfold2 import ESMFold2InputBuilder, EsmFold2Model
    from esm.utils.msa.msa import MSA
    from esm.utils.structure.input_builder import ProteinInput, StructurePredictionInput

    out_dir = Path(args.out_dir)
    struct_dir = out_dir / "structures"
    json_dir = out_dir / "metrics"
    struct_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    wt = load_wt_monomer()
    xtal = load_crystal()
    known = read_fasta(TRACK / "literature" / "known_binders_novelty_db.fasta")
    target_msa = MSA.from_a3m(str(TRACK / "data" / "pdbs" / "target.a3m"))

    items = read_fa(Path(args.fasta))
    ccd_dir = sorted((HF_CACHE / "models--biohub--ESMFold2" / "snapshots").glob("*/"))[0]

    print(f"[tnfa-esmfold2] Device={torch.cuda.get_device_name(0)} seed={args.seed} panel={len(items)} target=3x{len(wt)}", flush=True)
    t_load = time.time()
    model = EsmFold2Model.from_pretrained(
        "biohub/ESMFold2",
        cache_dir=str(HF_CACHE),
        device="cuda",
        esmc_precision="bf16",
        local_files_only=True,
    ).eval()
    try:
        model.set_kernel_backend("fused")
        backend = "fused"
    except Exception:
        model.set_kernel_backend(None)
        backend = "reference"
    builder = ESMFold2InputBuilder(ccd_cache=ccd_dir)
    print(f"[tnfa-esmfold2] Loaded in {time.time() - t_load:.1f}s backend={backend}", flush=True)

    cached = {}
    if out_csv.is_file():
        for r in csv.DictReader(out_csv.open(encoding="utf-8")):
            if r.get("status") == "ok":
                cached[r["design_id"]] = r

    rows = []
    for idx, (did, seq) in enumerate(items, 1):
        if did in cached:
            rows.append(cached[did])
            continue
        t0 = time.time()
        try:
            inp = StructurePredictionInput(
                sequences=[
                    ProteinInput(id="A", sequence=wt, msa=target_msa),
                    ProteinInput(id="B", sequence=wt, msa=target_msa),
                    ProteinInput(id="C", sequence=wt, msa=target_msa),
                    ProteinInput(id="D", sequence=seq, msa=None),
                ]
            )
            with torch.inference_mode():
                res = builder.fold(
                    model,
                    inp,
                    num_loops=20,
                    num_sampling_steps=200,
                    num_diffusion_samples=1,
                    seed=args.seed,
                    msa_max_depth=1024,
                    complex_id=did,
                )
            cif_path = struct_dir / f"{did}.cif"
            cif_path.write_text(res.complex.to_mmcif(), encoding="utf-8")

            pae_np = res.pae.detach().float().cpu().numpy()
            if pae_np.ndim == 3:
                pae_np = pae_np[0]
            plddt_np = res.plddt.detach().float().cpu().numpy()
            if plddt_np.ndim == 2:
                plddt_np = plddt_np[0]
            target_len = 3 * CHAIN_LEN
            ips = compute_ipsae_from_pae(pae_np, target_len=target_len, binder_len=len(seq), pae_cutoff=10.0, target_first=True)
            b_plddt = float(np.mean(plddt_np[target_len:]))
            if b_plddt <= 1.5:
                b_plddt *= 100.0
            iptm_val = float(res.iptm.detach().float().cpu().item()) if hasattr(res.iptm, "item") else float(res.iptm)
            ptm_val = float(res.ptm.detach().float().cpu().item()) if hasattr(res.ptm, "item") else float(res.ptm)

            geom = pose_vs_crystal(cif_path, xtal=xtal, binder_chain="D")
            liab = seq_liabilities(seq)
            chem = liab["n_NG"] + liab["n_DG"] + liab["n_DS"] + liab["n_NS"] + liab["n_NxST"]
            nov_pct, nov_hit = max_known_identity(seq, known)

            rec = {
                "design_id": did,
                "origin": args.origin,
                "status": "ok",
                "error": "",
                "length": len(seq),
                "n_cys": liab["n_cys"],
                "chem_liabilities": chem,
                "n_NG": liab["n_NG"],
                "n_DG": liab["n_DG"],
                "n_DS": liab["n_DS"],
                "n_NS": liab["n_NS"],
                "n_NxST": liab["n_NxST"],
                "trimer_ipsae_max": round(float(ips.get("ipsae_max", 0.0)), 4),
                "trimer_ipsae_b2t": round(float(ips.get("ipsae_b2t", 0.0)), 4),
                "trimer_ipsae_t2b": round(float(ips.get("ipsae_t2b", 0.0)), 4),
                "iptm": round(iptm_val, 4),
                "ptm": round(ptm_val, 4),
                "binder_plddt": round(b_plddt, 2),
                "c3_perm": geom["c3_perm"],
                "c3_trimer_rmsd_A": geom["c3_trimer_rmsd_A"],
                "c3_pred_chainC_min_A": geom["c3_pred_chainC_min_A"],
                "c3_xtal_chainC_min_A": geom["c3_xtal_chainC_min_A"],
                "c3_xtal_chainC_clash_2p5": geom["c3_xtal_chainC_clash_2p5"],
                "n_contacted_protomers": geom["n_contacted_protomers"],
                "tnfr_hot10_n": geom["tnfr_hot10_n"],
                "tnfr_hot5_n": geom["tnfr_hot5_n"],
                "rim5_n": geom["rim5_n"],
                "epitope_tag": geom["epitope_tag"],
                "max_known_id_pct": nov_pct,
                "max_known_hit": nov_hit,
                "elapsed_sec": round(time.time() - t0, 1),
                "structure_path": str(cif_path.resolve().relative_to(TRACK.resolve())),
                "sequence": seq,
            }
            (json_dir / f"{did}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
            print(
                f"[{idx}/{len(items)}] {did} L={len(seq)} cys={liab['n_cys']} chem={chem} "
                f"| ipSAE={rec['trimer_ipsae_max']:.4f} ipTM={rec['iptm']:.4f} pLDDT={rec['binder_plddt']:.1f} "
                f"| rmsd={rec['c3_trimer_rmsd_A']} hot5={rec['tnfr_hot5_n']} epi={rec['epitope_tag']} nov={nov_pct}% ({rec['elapsed_sec']}s)",
                flush=True,
            )
            rows.append(rec)
        except Exception as exc:
            print(f"[{idx}/{len(items)}] ERR {did}: {exc}", flush=True)
            rows.append({
                "design_id": did, "origin": args.origin, "status": "error", "error": str(exc),
                "length": len(seq), "sequence": seq,
            })
            torch.cuda.empty_cache()
            gc.collect()

        if rows:
            keys = list(rows[0].keys())
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
                w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
