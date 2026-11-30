#!/usr/bin/env python3
"""Official Changjiang Cup 2026 open-team screening gate scorer using native Biohub PyTorch ESMFold2.

Exact official settings:
  - Model: biohub/ESMFold2 (loaded from local cache /root/autodl-tmp/changjiang/cache/mosaic/huggingface)
  - Target: IL-7Ra (P16871-1 Glu21-Asp239, 219 aa) WITH cached MMseqs2 MSA
  - Binder: single-sequence (NO MSA), NO template
  - Inference: 1 seed (default 0), 1 diffusion sample, num_loops=20, num_sampling_steps=200
  - Bit-exact Triton fused kernels, zero XLA recompilation across binder lengths (~3-8s/design).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
HF_CACHE = ROOT / "cache" / "mosaic" / "huggingface"
os.environ.setdefault("HF_HOME", str(HF_CACHE))
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import torch
from esm.models.esmfold2 import (
    ESMFold2InputBuilder,
    EsmFold2Model,
    ProteinInput,
    StructurePredictionInput,
)
from esm.utils.msa import MSA

from ipsae_utils import (
    compute_interface_geometry,
    compute_ipsae_from_pae,
    compute_sequence_developability,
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


def extract_ca_from_complex(mc, target_len: int, binder_len: int):
    """Extract CA coordinates from esm MolecularComplex."""
    ca_coords = []
    for tok_start, tok_end in mc.token_to_atoms:
        names = mc.atom_names[tok_start:tok_end]
        pos = mc.atom_positions[tok_start:tok_end]
        ca_idx = None
        for idx, nm in enumerate(names):
            if str(nm).strip() == "CA":
                ca_idx = idx
                break
        if ca_idx is None:
            ca_idx = 0
        ca_coords.append(pos[ca_idx])
    ca = np.asarray(ca_coords, dtype=np.float64)
    assert ca.shape[0] == target_len + binder_len, f"CA len {ca.shape[0]} != {target_len}+{binder_len}"
    return ca[:target_len], ca[target_len:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--target_fasta", default=str(ROOT / "data/target/IL7Ra_21_239.fasta"))
    ap.add_argument("--target_a3m", default=str(ROOT / "data/target/msa/IL7Ra_21_239_combined.a3m"))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_csv", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--esmc_precision", default="bf16", choices=["fp8", "bf16", "fp32"])
    ap.add_argument("--kernel_backend", default="fused", choices=["fused", "fast", "none"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA not available in esmfold2_uv!"
    print(f"[esmfold2-official] Device: {torch.cuda.get_device_name(0)} | torch {torch.__version__}", flush=True)

    _, target_seq = read_fasta(Path(args.target_fasta))[0]
    t_len = len(target_seq)
    target_msa = MSA.from_a3m(path=str(args.target_a3m), remove_insertions=True, max_sequences=8192)
    print(f"[esmfold2-official] Loaded target MSA ({len(target_msa.sequences)} seqs) for IL7Ra (L={t_len}).", flush=True)

    candidates = read_fasta(Path(args.fasta))
    if args.limit > 0:
        candidates = candidates[: args.limit]

    out_dir = Path(args.out_dir) / "esmfold2"
    struct_dir = out_dir / "structures"
    ca_dir = out_dir / "ca_coords"
    json_dir = out_dir / "metrics"
    for d in (struct_dir, ca_dir, json_dir):
        d.mkdir(parents=True, exist_ok=True)

    results = {}
    todo = []
    for cid, seq in candidates:
        jf = json_dir / f"{cid}.json"
        if jf.exists():
            results[cid] = json.loads(jf.read_text())
        else:
            todo.append((cid, seq))

    print(f"[esmfold2-official] {len(results)} cached, {len(todo)} to run (seed={args.seed}, esmc={args.esmc_precision}).", flush=True)

    if todo:
        t0 = time.time()
        model = EsmFold2Model.from_pretrained(
            "biohub/ESMFold2",
            cache_dir=str(HF_CACHE),
            device="cuda",
            esmc_precision=args.esmc_precision,
            local_files_only=True,
        ).eval()
        backend = None if args.kernel_backend == "none" else args.kernel_backend
        try:
            model.set_kernel_backend(backend)
            print(f"[esmfold2-official] Kernel backend set to: {backend}", flush=True)
        except Exception as e:
            print(f"[esmfold2-official] Falling back to reference backend ({e})", flush=True)
            model.set_kernel_backend(None)

        print(
            f"[esmfold2-official] Loaded in {time.time() - t0:.1f}s | "
            f"VRAM allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB",
            flush=True,
        )
        ccd_candidates = sorted((HF_CACHE / "models--biohub--ESMFold2" / "snapshots").glob("*/ccd.pkl"))
        ccd_dir = ccd_candidates[0].parent if ccd_candidates else None
        builder = ESMFold2InputBuilder(ccd_cache=ccd_dir)

        for idx, (cid, bseq) in enumerate(todo, 1):
            ts = time.time()
            b_len = len(bseq)
            spi = StructurePredictionInput(
                sequences=[
                    ProteinInput(id="A", sequence=target_seq, msa=target_msa),
                    ProteinInput(id="B", sequence=bseq, msa=None),
                ]
            )
            res = builder.fold(
                model,
                spi,
                num_loops=20,
                num_sampling_steps=200,
                num_diffusion_samples=1,
                seed=args.seed,
                complex_id=cid,
            )

            pae = res.pae.detach().cpu().float().numpy()
            if pae.ndim == 3:
                pae = pae[0]
            plddt = res.plddt.detach().cpu().float().numpy()
            if plddt.ndim == 2:
                plddt = plddt[0]
            if plddt.max() <= 1.5:
                plddt = plddt * 100.0
            iptm = float(res.iptm) if res.iptm is not None else 0.0
            ptm = float(res.ptm) if res.ptm is not None else 0.0

            ipsae = compute_ipsae_from_pae(pae, target_len=t_len, binder_len=b_len, target_first=True)
            t_ca, b_ca = extract_ca_from_complex(res.complex, t_len, b_len)
            geom = compute_interface_geometry(t_ca, b_ca)

            # Save mmCIF + CA arrays
            cif_path = struct_dir / f"{cid}.cif"
            try:
                cif_str = res.complex.to_mmcif_string() if hasattr(res.complex, "to_mmcif_string") else res.complex.to_mmcif()
                cif_path.write_text(cif_str)
            except Exception:
                if hasattr(res.complex, "to_pdb_string"):
                    (struct_dir / f"{cid}.pdb").write_text(res.complex.to_pdb_string())
            np.savez_compressed(ca_dir / f"{cid}.npz", target_ca=t_ca, binder_ca=b_ca)

            rec = {
                "design_id": cid,
                "model": "esmfold2",
                "elapsed_sec": round(time.time() - ts, 2),
                "iptm": round(iptm, 4),
                "ptm": round(ptm, 4),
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
                f"[esmfold2] ({idx}/{len(todo)}) {cid} (L={b_len}) | "
                f"ipSAE={rec['ipsae_max']:.3f} (b2t={rec['ipsae_b2t']:.3f}) | "
                f"ipTM={rec['iptm']:.3f} | pLDDT_b={rec['plddt_binder']:.1f} | "
                f"ep={rec['n_il7_epitope_contacts']} gly={rec['min_glycan_ca_dist']:.1f}A | "
                f"{rec['elapsed_sec']:.1f}s",
                flush=True,
            )

    if args.out_csv:
        rows = []
        for cid, seq in candidates:
            dev = compute_sequence_developability(seq)
            rec = results[cid]
            row = {"design_id": cid, "sequence": seq, **dev}
            for k, v in rec.items():
                if k not in ("design_id", "model"):
                    row[f"esmfold2_{k}"] = v
            rows.append(row)
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[DONE] Saved official ESMFold2 scores ({len(rows)} rows) -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
