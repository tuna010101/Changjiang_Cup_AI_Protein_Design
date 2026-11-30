#!/usr/bin/env python3
"""Surface-only SolubleMPNN for a parent table.

No FastDesign, no full-binder MPNN, no GPU. Interface residues stay fixed.
Each parent yields up to 8 sequences. A parent that fails the chemistry or
interface check is skipped. Completed parents are not repeated.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["JAX_PLATFORMS"] = "cpu"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parents_tsv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dalphaball", required=True)
    parser.add_argument("--evo_script", required=True)
    args = parser.parse_args()

    import importlib.util

    spec = importlib.util.spec_from_file_location("evo11", args.evo_script)
    evo11 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evo11)

    import jax
    from colabdesign.mpnn import mk_mpnn_model
    from colabdesign.af.alphafold.common import residue_constants

    devices = [str(device) for device in jax.devices()]
    if any("gpu" in device.lower() or "cuda" in device.lower() for device in devices):
        raise SystemExit(f"SolubleMPNN 看到了 GPU: {devices}")
    print(f"MPNN devices={devices}", flush=True)
    evo11._worker_init(args.dalphaball)
    import pyrosetta

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pdb_dir = out / "parent_pdb"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = out / "surface.fasta"
    map_path = out / "surface_map.csv"
    done = set()
    if map_path.is_file():
        with map_path.open() as handle:
            for row in csv.DictReader(handle):
                done.add(row["parent_short"])
    parents = list(csv.DictReader(open(args.parents_tsv), delimiter="\t"))
    model = mk_mpnn_model(model_name="v_48_020", backbone_noise=0.0, weights="soluble", seed=20261126)
    aa_order = residue_constants.restype_order
    fields = ["design_id", "parent_id", "parent_short", "n_mutations", "mutations"]
    new_file = not map_path.is_file()
    with fasta_path.open("a") as fasta, map_path.open("a", newline="") as mapping:
        writer = csv.DictWriter(mapping, fieldnames=fields)
        if new_file:
            writer.writeheader()
        for parent in parents:
            short = parent["short"]
            if short in done:
                print(f"SKIP {short} already written", flush=True)
                continue
            cif = Path(parent["cif"])
            if not cif.is_absolute():
                cif = Path(args.parents_tsv).resolve().parent / cif
            if not cif.is_file():
                print(f"SKIP {short} missing structure", flush=True)
                continue
            pose = pyrosetta.pose_from_file(str(cif))
            target_idx, binder_idx, target_chain, binder_chain = evo11._chain_indices(pose)
            if len(target_idx) != 219:
                print(f"SKIP {short} target_len={len(target_idx)}", flush=True)
                continue
            seq = evo11._sequence(pose, binder_idx)
            if not evo11.chemistry_clean(seq):
                print(f"SKIP {short} chemistry", flush=True)
                continue
            interface = evo11._contacting(pose, binder_idx, target_idx, evo11.CONTACT_A)
            if len(interface) < 5:
                print(f"SKIP {short} interface={len(interface)}", flush=True)
                continue
            exposed = evo11._exposed_binder(pose, binder_idx, set(interface))
            exposed_pdb = [evo11._pdb_token(pose, i) for i in exposed]
            pdb_path = pdb_dir / f"{short}.pdb"
            pose.dump_pdb(str(pdb_path))
            print(
                f"PARENT {short} L={len(seq)} iface={len(interface)} exposed={len(exposed)}",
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
                seed=20261126 + int(parent["cluster_id"]) * 17,
                engine="solublempnn_surface",
            )
            print(f"SURFACE {short} n={len(sampled)}", flush=True)
            for index, cand in enumerate(sampled, start=1):
                design_id = f"{short}__mpnn_surf_{index}"
                fasta.write(f">{design_id}\n{cand['sequence']}\n")
                writer.writerow(
                    {
                        "design_id": design_id,
                        "parent_id": parent["design_id"],
                        "parent_short": short,
                        "n_mutations": len(cand["mutations"]),
                        "mutations": ",".join(cand["mutations"]),
                    }
                )
            fasta.flush()
            mapping.flush()
            done.add(short)
    (out / "DONE").write_text(f"parents_done {len(done)}\n")
    print(f"BATCH_DONE {len(done)}", flush=True)


if __name__ == "__main__":
    main()
