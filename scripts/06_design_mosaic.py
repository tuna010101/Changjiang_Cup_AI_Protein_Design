#!/usr/bin/env python3
"""High-throughput de novo IL-7Ra minibinder generator using Mosaic (Protenix2025 or Boltz2 + SolubleMPNN + NoCys).

Deliberately DOES NOT optimize against ESMFold2 so that the official Changjiang Cup 2026
ESMFold2/ipSAE screening gate remains a genuinely independent, leak-free evaluator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
CACHE_ROOT = ROOT / "cache" / "mosaic"
os.environ.setdefault("MOSAIC_CACHE_DIR", str(CACHE_ROOT))
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "huggingface"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.92")

sys.path.insert(0, str(ROOT / "scripts"))

import gemmi
import jax
import jax.numpy as jnp
import numpy as np

from ipsae_utils import (
    compute_ipsae_from_pae,
    compute_sequence_developability,
)

# 3DI3 chain B author resseq is contiguous 17..209 (193 aa, no gaps, no insertion codes).
# Mosaic `BinderTargetContact.epitope_idx` indexes that crop at 0:
#   idx = pdb_resseq - 17
# Using pdb_resseq - 1 instead is a 16-residue shift (B58 would land on B74).
# Core identity lock: B58=V = UniProt V78, B80=L = L100, B139=Y = Y159, B46=I = I66.
PDB_B_FIRST = 17
PDB_B_LAST = 209
CORE_HOTSPOTS = (
    (58, "V", 78),
    (80, "L", 100),
    (139, "Y", 159),
)


def pdb_to_idx(pdb_res: int) -> int:
    return int(pdb_res) - PDB_B_FIRST


EPITOPE_PRESETS = {
    "core": [pdb_to_idx(x) for x in (58, 80, 139, 79, 81, 138, 192, 193)],
    "wide": [pdb_to_idx(x) for x in (57, 58, 59, 77, 78, 79, 80, 81, 82, 138, 139, 192, 193)],
    "free": None,
}


def load_wt_crop_target():
    """Load WT IL-7Ra B17..B209 (193 aa) structure and the matching WT sequence (I66)."""
    wt_pdb = ROOT / "data" / "target" / "3DI3_B_WT_I66.pdb"
    if not wt_pdb.exists():
        raise FileNotFoundError(f"Required WT target PDB is missing: {wt_pdb}")
    st = gemmi.read_structure(str(wt_pdb))
    st.remove_ligands_and_waters()
    chain = next((c for c in st[0] if c.name == "B"), None)
    if chain is None:
        raise RuntimeError(f"{wt_pdb.name} has no chain B")

    seqids = [(res.seqid.num, res.seqid.icode.strip()) for res in chain]
    expected_ids = [(i, "") for i in range(PDB_B_FIRST, PDB_B_LAST + 1)]
    if seqids != expected_ids:
        raise RuntimeError(
            f"Chain B resseq is not contiguous {PDB_B_FIRST}..{PDB_B_LAST}: "
            f"n={len(seqids)} first={seqids[:3]} last={seqids[-3:]}"
        )

    # P16871-1 Glu21-Asp239. fasta[0] = UniProt 21; crop [16:209] = PDB B17..B209.
    full_lines = (ROOT / "data" / "target" / "IL7Ra_21_239.fasta").read_text().splitlines()
    full_seq = "".join(ln.strip() for ln in full_lines if not ln.startswith(">"))
    wt_crop_seq = full_seq[16:209]
    if len(wt_crop_seq) != 193:
        raise RuntimeError(f"Expected 193 aa crop, got {len(wt_crop_seq)}")
    pdb_seq = gemmi.one_letter_code([res.name for res in chain])
    if pdb_seq != wt_crop_seq:
        raise RuntimeError("Chain B sequence does not match IL7Ra_21_239[16:209]")

    # B46 is the restored WT isoleucine (UniProt I66). Do not accept the mutant.
    ile_idx = pdb_to_idx(46)
    if pdb_seq[ile_idx] != "I" or (21 + 16 + ile_idx) != 66:
        raise RuntimeError(f"B46 is {pdb_seq[ile_idx]}, expected WT Ile (UniProt I66)")

    for pdb_res, aa, uniprot in CORE_HOTSPOTS:
        idx = pdb_to_idx(pdb_res)
        shifted = pdb_res - 1  # the 16-residue mistake (assumes resseq starts at 1)
        if pdb_seq[idx] != aa or (21 + 16 + idx) != uniprot:
            raise RuntimeError(
                f"Hotspot B{pdb_res} idx {idx} is {pdb_seq[idx]}, expected {aa}{uniprot}"
            )
        if shifted == idx:
            raise RuntimeError(f"Hotspot index for B{pdb_res} collapsed onto the off-by-16 index")
    print(
        f"[Target] {wt_pdb.name} chain B {PDB_B_FIRST}..{PDB_B_LAST} "
        f"len={len(chain)} WT-matched. Hotspots "
        + ", ".join(f"B{r}{aa}->idx{pdb_to_idx(r)}=UniProt{u}" for r, aa, u in CORE_HOTSPOTS),
        flush=True,
    )
    return wt_crop_seq, chain


def sample_soluble_mpnn_variants(mpnn, pred, binder_len: int, n_variants: int = 4, temp: float = 0.15, seed: int = 0):
    """Inverse-fold the predicted complex with soluble ProteinMPNN. Optional; not on the default path.

    Installed API is `inverse_fold(mpnn, binder_length, output, temp, key, bias=None)`,
    where `output` is `StructureModelOutput` (`pred.model_output`), not `pred.st`.
    There is no `SolubleMPNN` class and no `temperature=` argument.
    """
    from mosaic.common import TOKENS
    from mosaic.losses.protein_mpnn import inverse_fold

    seqs = []
    try:
        key = jax.random.key(seed)
        cys_idx = TOKENS.index("C")
        bias = jnp.zeros((binder_len, 20)).at[:, cys_idx].set(-1e6)
        output = pred.model_output
        for i in range(n_variants):
            k_i = jax.random.fold_in(key, i)
            tok_seq = inverse_fold(
                mpnn,
                binder_length=binder_len,
                output=output,
                temp=temp,
                key=k_i,
                bias=bias,
            )
            s = "".join(TOKENS[int(t)] for t in np.asarray(tok_seq))
            if "C" not in s and len(s) == binder_len:
                seqs.append(s)
    except Exception as e:
        print(f"[MPNN-resample] Skipping optional resample ({e})", flush=True)
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["protenix", "boltz2"], default="protenix")
    ap.add_argument("--lengths", default="64,72,80,88,96", help="Comma-separated binder lengths (40..100)")
    ap.add_argument("--epitope_mode", choices=["core", "wide", "free"], default="core")
    ap.add_argument("--batches_per_len", type=int, default=4, help="Batches per length")
    ap.add_argument("--batch_size", type=int, default=4, help="Parallel designs per batch")
    ap.add_argument("--apgm_steps", type=int, default=75)
    ap.add_argument("--sharp_steps", type=int, default=25)
    ap.add_argument("--greedy_steps", type=int, default=40)
    ap.add_argument("--keep_top_per_batch", type=int, default=2, help="How many best PSSMs per batch to greedy-refine")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    import mosaic.losses.structure_prediction as sp
    from mosaic.common import TOKENS
    from mosaic.losses.protein_mpnn import InverseFoldingSequenceRecovery
    from mosaic.losses.transformations import NoCys
    from mosaic.optimizers import batch_greedy_descent, batched_eval, batched_simplex_APGM
    from mosaic.proteinmpnn.mpnn import load_mpnn_sol
    from mosaic.structure_prediction import TargetChain

    out_dir = Path(args.out_dir)
    cif_dir = out_dir / "structures"
    cif_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "designs.jsonl"
    fasta_path = out_dir / "designs.fasta"

    wt_crop_seq, template_chain = load_wt_crop_target()
    epitope_idx = EPITOPE_PRESETS[args.epitope_mode]
    if epitope_idx is not None:
        missing = [pdb_res for pdb_res, _, _ in CORE_HOTSPOTS if pdb_to_idx(pdb_res) not in epitope_idx]
        if missing:
            raise RuntimeError(f"Epitope preset {args.epitope_mode} dropped core hotspots {missing}")
        for pdb_res, aa, _uniprot in CORE_HOTSPOTS:
            idx = pdb_to_idx(pdb_res)
            if wt_crop_seq[idx] != aa:
                raise RuntimeError(f"epitope_idx {idx} for B{pdb_res} is {wt_crop_seq[idx]}, expected {aa}")

    t0 = time.time()
    if args.engine == "protenix":
        from mosaic.models.protenix import Protenix2025
        model = Protenix2025()
        design_sampler = model.sampler(16)
        val_recycles = 4
    else:
        from mosaic.models.boltz2 import Boltz2
        model = Boltz2()
        design_sampler = model.sampler(16)
        val_recycles = 3
    mpnn = load_mpnn_sol(0.05)
    print(f"[{args.engine}] Models loaded in {time.time() - t0:.1f}s.", flush=True)

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    # Per-(length, batch) seeds. A shared RNG that is not consumed on resume
    # would repeat batch 0's seeds for the next batch.

    # Track already generated IDs to support resume
    existing_ids = set()
    if jsonl_path.exists():
        for ln in jsonl_path.read_text().splitlines():
            if ln.strip():
                existing_ids.add(json.loads(ln)["design_id"])

    for binder_len in lengths:
        assert 40 <= binder_len <= 100, f"Length {binder_len} outside [40, 100]"
        print(f"\n=== [{args.engine}] Length={binder_len} aa | epitope={args.epitope_mode} ===", flush=True)

        features, writer = model.binder_features(
            binder_length=binder_len,
            chains=[
                TargetChain(
                    sequence=wt_crop_seq,
                    use_msa=True,
                    template_chain=template_chain,
                )
            ],
        )

        contact_loss = (
            sp.BinderTargetContact(epitope_idx=epitope_idx, contact_distance=16.0)
            if epitope_idx is not None
            else sp.BinderTargetContact(contact_distance=16.0)
        )
        structure_loss = (
            1.5 * contact_loss
            + 1.0 * sp.WithinBinderContact()
            + 0.05 * sp.TargetBinderPAE()
            + 0.05 * sp.BinderTargetPAE()
            + 0.04 * sp.IPTMLoss()
            + 0.4 * sp.WithinBinderPAE()
            + 0.025 * sp.pTMEnergy()
            + 0.1 * sp.PLDDTLoss()
            + 10.0 * InverseFoldingSequenceRecovery(mpnn, temp=jnp.array(0.001))
        )
        raw_loss = model.build_loss(
            loss=structure_loss,
            features=features,
            recycling_steps=1,
            sampler=design_sampler,
            num_samples=2,
        )
        loss_nocys = NoCys(raw_loss)

        for b_idx in range(args.batches_per_len):
            batch_tag = f"{args.engine}_{args.epitope_mode}_L{binder_len}_b{b_idx:03d}"
            batch_seed = (int(args.seed) + 10007 * int(binder_len) + 1000003 * int(b_idx)) % (2**31 - 1)
            seeds = np.random.default_rng(batch_seed).integers(0, 10_000_000, size=args.batch_size)
            if all(f"{batch_tag}_r{r}" in existing_ids for r in range(args.keep_top_per_batch)):
                print(f"  [skip] {batch_tag} already completed.", flush=True)
                continue

            tb = time.time()
            init_pssms = jnp.stack([
                jax.nn.softmax(
                    0.5 * jax.random.gumbel(key=jax.random.key(int(s)), shape=(binder_len, 19))
                )
                for s in seeds
            ])

            _, best_pssms = batched_simplex_APGM(
                loss_function=loss_nocys,
                x=init_pssms,
                n_steps=args.apgm_steps,
                stepsize=0.15 * np.sqrt(binder_len),
                momentum=0.2,
                scale=1.0,
                max_gradient_norm=1.0,
            )
            sharp_pssms, _ = batched_simplex_APGM(
                loss_function=loss_nocys,
                x=jnp.log(best_pssms + 1e-5),
                n_steps=args.sharp_steps,
                stepsize=0.5 * np.sqrt(binder_len),
                momentum=0.0,
                scale=1.3,
                logspace=True,
                max_gradient_norm=1.0,
            )

            eval_key = jax.random.key(int(seeds[0]))
            shared_keys = jnp.broadcast_to(eval_key, (sharp_pssms.shape[0], *eval_key.shape))
            vals, _, _ = batched_eval(loss_nocys, sharp_pssms, shared_keys)
            order = np.argsort(np.asarray(vals))

            # Map 19-token (NoCys) index to 20-token alphabet
            cys_idx = TOKENS.index("C")
            tokens_19 = TOKENS[:cys_idx] + TOKENS[cys_idx + 1 :]

            for rank_i, cand_i in enumerate(order[: args.keep_top_per_batch]):
                design_id = f"{batch_tag}_r{rank_i}"
                if design_id in existing_ids:
                    continue
                init_19 = jnp.argmax(sharp_pssms[int(cand_i)], axis=-1)
                # Map to 20-AA sequence and refine directly with raw_loss (still keeping NoCys)
                if args.greedy_steps > 0:
                    # NoCys expects the last axis to be 19. The optimizer default is 20.
                    best_19, best_val = batch_greedy_descent(
                        loss_nocys,
                        init_19,
                        batch_size=min(4, args.batch_size),
                        steps=args.greedy_steps,
                        alphabet_size=19,
                        key=jax.random.key(int(seeds[int(cand_i)])),
                    )
                    seq_str = "".join(tokens_19[int(t)] for t in np.asarray(best_19))
                    final_loss = float(best_val)
                else:
                    seq_str = "".join(tokens_19[int(t)] for t in np.asarray(init_19))
                    final_loss = float(vals[int(cand_i)])

                # Predict structure with generator model (4 recycles)
                tok20 = jnp.array([TOKENS.index(aa) for aa in seq_str])
                pred = model.predict(
                    PSSM=jax.nn.one_hot(tok20, 20),
                    features=features,
                    recycling_steps=val_recycles,
                    key=jax.random.key(0),
                    writer=writer,
                )
                pae = np.asarray(pred.pae, dtype=np.float64)
                plddt = np.asarray(pred.plddt, dtype=np.float64)
                if plddt.max() <= 1.5:
                    plddt = plddt * 100.0
                # Note: in binder_features, binder is chain 0 (target_first=False)!
                ipsae = compute_ipsae_from_pae(
                    pae, target_len=len(wt_crop_seq), binder_len=binder_len, target_first=False
                )
                iptm = float(np.asarray(pred.iptm))
                dev = compute_sequence_developability(seq_str)

                cif_path = cif_dir / f"{design_id}.cif"
                pred.st.make_mmcif_document().write_file(str(cif_path))

                rec = {
                    "design_id": design_id,
                    "engine": args.engine,
                    "epitope_mode": args.epitope_mode,
                    "sequence": seq_str,
                    "length": len(seq_str),
                    "final_loss": round(final_loss, 4),
                    "gen_iptm": round(iptm, 4),
                    "gen_ipsae_max": round(ipsae["ipsae_max"], 4),
                    "gen_ipsae_b2t": round(ipsae["ipsae_binder_to_target"], 4),
                    "gen_pae_inter": round(ipsae["pae_interaction"], 3),
                    "gen_plddt_binder": round(float(plddt[:binder_len].mean()), 2),
                    "elapsed_batch_sec": round(time.time() - tb, 1),
                    **dev,
                }
                with open(jsonl_path, "a") as jf:
                    jf.write(json.dumps(rec) + "\n")
                with open(fasta_path, "a") as ff:
                    ff.write(f">{design_id}\n{seq_str}\n")
                existing_ids.add(design_id)
                print(
                    f"  [+] {design_id} | ipSAE={rec['gen_ipsae_max']:.3f} ipTM={rec['gen_iptm']:.3f} "
                    f"pLDDT={rec['gen_plddt_binder']:.1f} q={rec['net_charge_pH74']:+.1f} "
                    f"GRAVY={rec['gravy']:.2f} ({rec['elapsed_batch_sec']}s)",
                    flush=True,
                )


if __name__ == "__main__":
    main()
