#!/usr/bin/env python3
"""Score arbitrary-length experimentally validated PDB controls with official ESMFold2."""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
from importlib import import_module
from pathlib import Path

import numpy as np

RECEPTOR_PREP = Path(__file__).resolve().parent
sys.path.insert(0, str(RECEPTOR_PREP))
from sources import dump, save  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--track", required=True, type=Path)
    ap.add_argument("--fasta", required=True, type=Path)
    ap.add_argument("--out_dir", required=True, type=Path)
    ap.add_argument("--out_csv", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--origin", default="literature_ctrl")
    args = ap.parse_args()

    track = args.track.resolve()
    root = track.parents[1]
    cache = root / "cache/mosaic/huggingface"
    os.environ.setdefault("HF_HOME", str(cache))
    sys.path.insert(0, str(track / "scripts"))
    sys.path.insert(0, str(root / "scripts"))

    import torch
    from check_novelty import global_alignment_stats, read_fasta
    from esm.models.esmfold2 import ESMFold2InputBuilder, EsmFold2Model
    from esm.utils.msa.msa import MSA
    from esm.utils.structure.input_builder import ProteinInput, StructurePredictionInput
    from ipsae_utils import compute_ipsae_from_pae

    name = track.name.split("_")[-1]
    geometry = import_module(name + "_geometry")
    spec = json.loads((track / "data" / (name + "_target_spec.json")).read_text())
    sequence = spec["target_chains_full"][0]["sequence"]
    target_len = len(sequence)
    data = track / "data/pdbs"
    msa = MSA.from_a3m(str(data / "target.a3m"), remove_insertions=True)
    if (
        msa.sequences[0] != sequence
        or read_fasta(data / (name + "_official_wt.fasta"))[0][1] != sequence
    ):
        raise ValueError("Scoring target, MSA query and locked FASTA must match")
    known = read_fasta(track / "literature/known_binders_novelty_db.fasta")
    items = read_fasta(args.fasta)
    if not items or len({i for i, _ in items}) != len(items):
        raise ValueError("Expected nonempty FASTA with unique IDs")
    for idx, (design, binder) in enumerate(items, 1):
        if not re.fullmatch("[A-Za-z0-9_.-]+", design) or not re.fullmatch(
            "[ACDEFGHIKLMNPQRSTVWY]{20,1000}", binder
        ):
            raise ValueError(f"Invalid FASTA ID or sequence at record {idx}: {design} len={len(binder)}")

    cache_dirs = sorted((cache / "models--biohub--ESMFold2/snapshots").glob("*/"))
    if not cache_dirs:
        raise FileNotFoundError("Missing local ESMFold2 CCD snapshot")
    builder = ESMFold2InputBuilder(ccd_cache=cache_dirs[-1])
    model = EsmFold2Model.from_pretrained(
        "biohub/ESMFold2",
        cache_dir=str(cache),
        device="cuda",
        esmc_precision="bf16",
        local_files_only=True,
    ).eval()
    try:
        model.set_kernel_backend("fused")
    except (RuntimeError, ValueError, ImportError):
        model.set_kernel_backend(None)

    structures = args.out_dir / "structures"
    metrics = args.out_dir / "metrics"
    for folder in (structures, metrics, args.out_csv.parent):
        folder.mkdir(parents=True, exist_ok=True)

    rows = []
    fieldnames = None
    for idx, (design, binder) in enumerate(items, 1):
        inp = StructurePredictionInput(
            sequences=[
                ProteinInput(id="A", sequence=sequence, msa=msa),
                ProteinInput(id="B", sequence=binder, msa=None),
            ]
        )
        try:
            with torch.inference_mode():
                res = builder.fold(
                    model,
                    inp,
                    num_loops=20,
                    num_sampling_steps=200,
                    num_diffusion_samples=1,
                    seed=args.seed,
                    msa_max_depth=1024,
                    complex_id=design,
                )
            cif = structures / (design + ".cif")
            save(cif, res.complex.to_mmcif().encode())
            pae = res.pae.detach().float().cpu().numpy().squeeze()
            confidence = res.plddt.detach().float().cpu().numpy().reshape(-1)
            if confidence.size != target_len + len(binder):
                raise ValueError("Unexpected pLDDT dimension")
            if confidence.max() <= 1.5:
                confidence = confidence * 100
            ipsae = compute_ipsae_from_pae(pae, target_len, len(binder))
            hits = ((global_alignment_stats(binder, s), h) for h, s in known)
            identity, hit = max(
                ((i, h) for (i, c), h in hits if c >= 0.8), default=(0.0, "")
            )
            result = dict(
                design_id=design,
                origin=args.origin,
                status="ok",
                length=len(binder),
                sequence=binder,
                seed=args.seed,
                iptm=float(res.iptm),
                ptm=float(res.ptm),
                binder_plddt=float(np.mean(confidence[target_len:])),
                **ipsae,
                max_known_id_pct=round(identity * 100, 2),
                max_known_hit=hit,
                structure_path=str(cif.resolve()),
                **geometry.pose_metrics(cif, spec),
            )
        except Exception as exc:
            if "out of memory" not in str(exc).lower():
                raise
            torch.cuda.empty_cache()
            result = {
                "design_id": design,
                "origin": args.origin,
                "status": f"oom:{str(exc).splitlines()[-1][:120]}",
                "length": len(binder),
                "sequence": binder,
                "seed": args.seed,
                "iptm": "",
                "ptm": "",
                "binder_plddt": "",
                "ipsae_max": "",
            }
            print(f"{name} {idx}/{len(items)} {design} L={len(binder)} OOM", flush=True)
        else:
            print(
                f"{name} {idx}/{len(items)} {design} L={len(binder)} ipTM={result['iptm']:.4f} ipSAE={result['ipsae_max']:.4f}",
                flush=True,
            )
        dump(metrics / (design + ".json"), result)
        rows.append(result)
        if fieldnames is None:
            fieldnames = list(result)
        else:
            for k in result:
                if k not in fieldnames:
                    fieldnames.append(k)
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        save(args.out_csv, output.getvalue().encode())


if __name__ == "__main__":
    main()
