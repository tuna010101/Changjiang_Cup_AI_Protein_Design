#!/usr/bin/env python3
"""Surface-only SolubleMPNN for the five strict-gate parents that never entered directed evolution.

No FastDesign, no full-binder MPNN, no GPU. Interface residues stay fixed.
Children must be 0 Cys and 0 chemical hotspots, same rule as scripts/11.
"""

from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["JAX_PLATFORMS"] = "cpu"

ROOT = Path("/root/autodl-tmp/changjiang")
sys.path.insert(0, str(ROOT / "scripts"))

import importlib.util

_spec = importlib.util.spec_from_file_location(
    "evo11", ROOT / "scripts" / "11_local_directed_evolution.py"
)
evo11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evo11)

OUT = ROOT / "runs" / "directed_evo_front5"
PARENTS = [
    {
        "short": "l75s120",
        "design_id": "run_0_il7ra_core_L75_chunk0_sample_120_seq0_seq0_sample_0",
        "struct": ROOT / "runs/esmfold2_pxdesign_b1_rest360/esmfold2/structures/run_0_il7ra_core_L75_chunk0_sample_120_seq0_seq0_sample_0.cif",
        "rank": 120,
    },
    {
        "short": "b3l96s41",
        "design_id": "run_0_il7ra_b3_wide_L96_chunk0_sample_41_seq0_seq0_sample_0",
        "struct": ROOT / "runs/esmfold2_pxdesign_b3/esmfold2/structures/run_0_il7ra_b3_wide_L96_chunk0_sample_41_seq0_seq0_sample_0.cif",
        "rank": 41,
    },
    {
        "short": "b3l68s29",
        "design_id": "run_0_il7ra_b3_core_L68_chunk3_sample_29_seq0_seq0_sample_0",
        "struct": ROOT / "runs/esmfold2_pxdesign_b3/esmfold2/structures/run_0_il7ra_b3_core_L68_chunk3_sample_29_seq0_seq0_sample_0.cif",
        "rank": 29,
    },
    {
        "short": "l84mpnn2",
        "design_id": "il7ra_wide_l84_s303553_mpnn2",
        "struct": ROOT / "runs/esmfold2_bindcraft_wide_batch3/esmfold2/structures/il7ra_wide_l84_s303553_mpnn2.cif",
        "rank": 84,
    },
    {
        "short": "b3l68s26",
        "design_id": "run_0_il7ra_b3_core_L68_chunk0_sample_26_seq0_seq0_sample_0",
        "struct": ROOT / "runs/esmfold2_pxdesign_b3/esmfold2/structures/run_0_il7ra_b3_core_L68_chunk0_sample_26_seq0_seq0_sample_0.cif",
        "rank": 26,
    },
]


def main() -> None:
    import jax
    from colabdesign.mpnn import mk_mpnn_model
    from colabdesign.af.alphafold.common import residue_constants

    devices = [str(device) for device in jax.devices()]
    if any("gpu" in device.lower() or "cuda" in device.lower() for device in devices):
        raise SystemExit(f"SolubleMPNN 看到了 GPU: {devices}")
    print(f"MPNN devices={devices}", flush=True)

    evo11._worker_init(str(evo11.DALPHABALL))
    import pyrosetta

    OUT.mkdir(parents=True, exist_ok=True)
    pdb_dir = OUT / "parent_pdb"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    model = mk_mpnn_model(model_name="v_48_020", backbone_noise=0.0, weights="soluble", seed=1111111)
    aa_order = residue_constants.restype_order
    rows = []
    for parent in PARENTS:
        if not parent["struct"].is_file():
            raise SystemExit(f"缺少结构 {parent['struct']}")
        pose = pyrosetta.pose_from_file(str(parent["struct"]))
        target_idx, binder_idx, target_chain, binder_chain = evo11._chain_indices(pose)
        if len(target_idx) != 219:
            raise SystemExit(f"{parent['short']} 靶点长度 {len(target_idx)} != 219")
        seq = evo11._sequence(pose, binder_idx)
        if not evo11.chemistry_clean(seq):
            raise SystemExit(f"{parent['short']} 亲本不是 0 Cys / 0 化学热点")
        interface = evo11._contacting(pose, binder_idx, target_idx, evo11.CONTACT_A)
        if len(interface) < 5:
            raise SystemExit(f"{parent['short']} 界面接触只有 {len(interface)}")
        exposed = evo11._exposed_binder(pose, binder_idx, set(interface))
        exposed_pdb = [evo11._pdb_token(pose, i) for i in exposed]
        pdb_path = pdb_dir / f"{parent['short']}.pdb"
        pose.dump_pdb(str(pdb_path))
        print(
            f"PARENT {parent['short']} L={len(seq)} iface={len(interface)} "
            f"exposed={len(exposed)} chains={target_chain}/{binder_chain}",
            flush=True,
        )
        sampled = evo11._sample_mpnn(
            model,
            aa_order,
            str(pdb_path),
            exposed_pdb=exposed_pdb,
            temperature=0.10,
            hydrophilic=True,
            parent=seq,
            taken={seq},
            n_keep=evo11.N_SURFACE,
            seed=1111111 + parent["rank"] * 17,
            engine="solublempnn_surface",
        )
        print(f"SURFACE {parent['short']} n={len(sampled)}", flush=True)
        for index, cand in enumerate(sampled, start=1):
            design_id = f"{parent['short']}__mpnn_surf_{index}"
            rows.append(
                {
                    "design_id": design_id,
                    "parent_id": parent["design_id"],
                    "parent_short": parent["short"],
                    "n_mutations": len(cand["mutations"]),
                    "mutations": ",".join(cand["mutations"]),
                    "sequence": cand["sequence"],
                }
            )
    fasta = OUT / "surface.fasta"
    with fasta.open("w") as handle:
        for row in rows:
            handle.write(f">{row['design_id']}\n{row['sequence']}\n")
    with (OUT / "surface_map.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else ["design_id"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"WROTE {len(rows)} -> {fasta}", flush=True)


if __name__ == "__main__":
    main()
