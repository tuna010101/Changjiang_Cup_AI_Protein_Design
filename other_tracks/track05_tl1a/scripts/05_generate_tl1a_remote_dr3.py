#!/usr/bin/env python3
"""Targeted Mosaic-Boltz2 generation for TL1A DR3 DE-loop and the C03V patch.

Runs on the dimer (chains A+B, Leu72–Leu251) with a 64-sequence monomer MSA.
Every parent pose and every SolubleMPNN refold is superimposed on the 2RE9
trimer. A design is kept only when binder heavy atoms sit at least 3.0 A from
crystal chain C and from Asn133/Asn229 on chains A, B and C, and the sequence
has no cysteine.

Epitope indices are 0-based into the concatenated target that follows the
binder: chain A = UniProt-72, chain B = 180+(UniProt-72).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
os.environ.setdefault("MOSAIC_CACHE_DIR", str(ROOT / "cache" / "mosaic"))
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "mosaic" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.85"

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(TRACK / "scripts"))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


design = _load("tl1a_design", TRACK / "scripts" / "02_design_tl1a_mosaic.py")
geometry = _load("tl1a_geom_gen", TRACK / "scripts" / "tl1a_trimer_geometry.py")

import subprocess

import jax
import jax.numpy as jnp
import numpy as np

from ipsae_utils import compute_sequence_developability

# (chain, uniprot, aa). Indices are checked against WT and the 2RE9 dimer before any optimization.
DR3_DE_CLEFT = (
    ("A", 207, "N"),
    ("A", 208, "W"),
    ("A", 209, "F"),
    ("A", 241, "E"),
    ("B", 187, "S"),
    ("B", 188, "Y"),
    ("B", 190, "E"),
    ("B", 192, "T"),
)
C03V = (
    ("A", 103, "R"),
    ("A", 156, "R"),
    ("A", 157, "G"),
    ("A", 158, "M"),
    ("A", 207, "N"),
    ("A", 208, "W"),
    ("A", 241, "E"),
)
EPITOPES = {"dr3_de_cleft": DR3_DE_CLEFT, "c03v": C03V}

_VRAM_PEAK = 0
_VRAM_STOP = threading.Event()


def _vram_loop() -> None:
    global _VRAM_PEAK
    while not _VRAM_STOP.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=10,
            )
            _VRAM_PEAK = max(_VRAM_PEAK, int(out.strip().splitlines()[0]))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        _VRAM_STOP.wait(5.0)


def lock_epitopes(wt: str, chains: dict) -> dict[str, list[int]]:
    presets = {}
    for name, sites in EPITOPES.items():
        idxs = []
        for chain_name, resseq, aa in sites:
            idx = design.epitope_index(chain_name, resseq)
            local = resseq - design.UNIPROT_START
            if wt[local] != aa:
                raise RuntimeError(f"WT {chain_name}{resseq} is {wt[local]}, expected {aa}")
            pdb_chain, pdb_seq = chains[chain_name]
            pdb_local = resseq - design.PDB_FIRST
            if pdb_seq[pdb_local] != aa or pdb_chain[pdb_local].seqid.num != resseq:
                raise RuntimeError(
                    f"PDB {chain_name}{resseq} is {pdb_seq[pdb_local]} resseq={pdb_chain[pdb_local].seqid.num}"
                )
            idxs.append(idx)
            print(
                f"[index] {name} {chain_name}{resseq}{aa} -> target_idx {idx} "
                f"(WT {wt[local]}, PDB crop {pdb_local}={pdb_seq[pdb_local]})",
                flush=True,
            )
        if len(idxs) != len(set(idxs)):
            raise RuntimeError(f"duplicate indices in {name}")
        presets[name] = idxs
    return presets


def assert_new_sites(features, binder_len: int, wt: str, presets: dict[str, list[int]]) -> None:
    seq = design.decode_boltz_sequence(features)
    target = seq[binder_len:]
    if target[: design.CHAIN_LEN] != wt or target[design.CHAIN_LEN :] != wt:
        raise RuntimeError("Target token order is not chain A then chain B of Leu72–Leu251")
    for name, sites in EPITOPES.items():
        for chain_name, resseq, aa in sites:
            idx = design.epitope_index(chain_name, resseq)
            if target[idx] != aa or idx not in presets[name]:
                raise RuntimeError(f"{name} {chain_name}{resseq} target_idx {idx} is {target[idx]}, expected {aa}")
    print(f"[features] L={binder_len} tokens={len(seq)} new epitopes locked", flush=True)


def trimer_gate(structure, binder_len: int, crystal) -> dict:
    geo = geometry.pose_vs_crystal(structure, crystal, chain_c_cut=3.0, glycan_cut=3.0)
    geo["binder_len"] = binder_len
    return geo


def append_kept(jsonl: Path, fasta: Path, rec: dict, seen_seq: set[str]) -> bool:
    seq = rec["sequence"]
    if seq in seen_seq or "C" in seq or rec["design_id"] in seen_seq:
        return False
    with jsonl.open("a") as handle:
        handle.write(json.dumps(rec) + "\n")
    with fasta.open("a") as handle:
        handle.write(f">{rec['design_id']} epitope={rec['epitope_mode']} origin=mosaic_remote\n{seq}\n")
    seen_seq.add(seq)
    return True


def record_attempt(path: Path, rec: dict) -> None:
    with path.open("a") as handle:
        handle.write(json.dumps(rec) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="74,82,90")
    ap.add_argument("--apgm_steps", type=int, default=10)
    ap.add_argument("--sharp_steps", type=int, default=3)
    ap.add_argument("--greedy_steps", type=int, default=3)
    ap.add_argument("--sampler_steps", type=int, default=8)
    ap.add_argument("--mpnn_variants", type=int, default=4)
    ap.add_argument("--budget_min", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--msa_keep", type=int, default=64)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    import mosaic.losses.structure_prediction as sp
    import mosaic.models.boltz2 as boltz2_module
    from mosaic.common import TOKENS
    from mosaic.losses.protein_mpnn import InverseFoldingSequenceRecovery
    from mosaic.losses.transformations import NoCys
    from mosaic.models.boltz2 import Boltz2
    from mosaic.optimizers import batch_greedy_descent, batched_eval, batched_simplex_APGM
    from mosaic.proteinmpnn.mpnn import load_mpnn_sol

    out_dir = Path(args.out_dir)
    kept_dir = out_dir / "structures"
    rej_dir = out_dir / "structures_rejected"
    kept_dir.mkdir(parents=True, exist_ok=True)
    rej_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "designs.jsonl"
    fasta_path = out_dir / "designs.fasta"
    attempts_path = out_dir / "attempts.jsonl"

    wt = design.read_wt_sequence()
    _pdb_path, chains = design.load_dimer_chains()
    for name, (_chain, pdb_seq) in chains.items():
        design.assert_template_alignment(wt, pdb_seq)
    presets = lock_epitopes(wt, chains)
    crystal = geometry.load_crystal()
    (out_dir / "hotspot_index_check.json").write_text(
        json.dumps(
            {
                "dr3_de_cleft": presets["dr3_de_cleft"],
                "c03v": presets["c03v"],
                "sites": {name: [f"{c}{r}{a}" for c, r, a in sites] for name, sites in EPITOPES.items()},
                "msa_keep": args.msa_keep,
                "lengths": args.lengths,
                "filter": "crystal chain C >= 3.0 A and six Asn133/Asn229 sites >= 3.0 A; 0 Cys",
            },
            indent=2,
        )
        + "\n"
    )
    print("[index] DR3 DE-loop + C03V amino acids locked. Weights not loaded yet.", flush=True)

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    jobs = [(length, epitope) for length in lengths for epitope in ("dr3_de_cleft", "c03v")]
    seen_seq: set[str] = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if line.strip():
                seen_seq.add(json.loads(line)["sequence"])
    print(f"[resume] kept={len(seen_seq)}", flush=True)

    a3m = design.cap_monomer_a3m(
        TRACK / "data" / "pdbs" / "target.a3m",
        out_dir / "target_msa64.a3m",
        max_seqs=args.msa_keep,
    )
    threading.Thread(target=_vram_loop, daemon=True).start()
    t0 = time.time()
    feature_cache = {}
    first_len = lengths[0]
    features0, writer0 = design.load_binder_features(
        boltz2_module, first_len, wt, chains["A"][0], chains["B"][0], a3m
    )
    assert_new_sites(features0, first_len, wt, presets)
    design.assert_feature_order(features0, first_len, wt, design.assert_hotspot_indexing(wt, chains))
    feature_cache[first_len] = (features0, writer0)
    print(f"[features] token order checked in {time.time() - t0:.1f}s, before Boltz2 weight load.", flush=True)

    model = Boltz2()
    design_sampler = model.sampler(args.sampler_steps)
    mpnn = load_mpnn_sol(0.05)
    print(f"[boltz2] weights loaded in {time.time() - t0:.1f}s. peak_vram={_VRAM_PEAK} MiB", flush=True)

    cys_idx = TOKENS.index("C")
    tokens_19 = TOKENS[:cys_idx] + TOKENS[cys_idx + 1 :]
    target_len = 2 * design.CHAIN_LEN
    budget_s = args.budget_min * 60.0
    n_kept = len(seen_seq)
    n_hq = 0
    n_attempt = 0
    n_reject = 0

    def consider(design_id: str, seq: str, epitope: str, source: str, pred, ipsae, plddt_b, iptm, final_loss, parent_id: str | None) -> None:
        nonlocal n_kept, n_hq, n_attempt, n_reject
        n_attempt += 1
        geo = trimer_gate(pred.st, len(seq), crystal)
        dev = compute_sequence_developability(seq)
        ok = bool(geo["trimer_compatible"]) and dev["n_cys"] == 0 and "C" not in seq
        hq = ok and ipsae["ipsae_max"] >= 0.40 and plddt_b >= 70.0
        rec = {
            "design_id": design_id,
            "engine": "mosaic_boltz2",
            "source": source,
            "parent_id": parent_id,
            "epitope_mode": epitope,
            "epitope_idx": presets[epitope],
            "sequence": seq,
            "length": len(seq),
            "final_loss": None if final_loss is None else round(float(final_loss), 4),
            "gen_iptm": round(float(iptm), 4),
            "gen_ipsae_max": round(float(ipsae["ipsae_max"]), 4),
            "gen_ipsae_b2t": round(float(ipsae["ipsae_binder_to_target"]), 4),
            "gen_plddt_binder": round(float(plddt_b), 2),
            "trimer_compatible": ok,
            "high_quality": hq,
            "chain_C_min_dist": geo["chain_C_min_dist"],
            "glycan_min_dist": geo["glycan_min_dist"],
            "align_rmsd_AB": geo["align_rmsd_AB"],
            "geometry_note": geo["geometry_note"],
            **dev,
        }
        folder = kept_dir if ok else rej_dir
        design.save_structure(pred.st, folder / f"{design_id}.cif", folder / f"{design_id}.pdb")
        record_attempt(attempts_path, rec)
        if not ok:
            n_reject += 1
            print(
                f"  [reject] {design_id} chainC={geo['chain_C_min_dist']} glycan={geo['glycan_min_dist']} "
                f"ipSAE={rec['gen_ipsae_max']:.3f} pLDDT={rec['gen_plddt_binder']:.1f} {geo['geometry_note']}",
                flush=True,
            )
            return
        if append_kept(jsonl_path, fasta_path, rec, seen_seq):
            n_kept += 1
            n_hq += int(hq)
            print(
                f"  [keep] {design_id} chainC={geo['chain_C_min_dist']} glycan={geo['glycan_min_dist']} "
                f"ipSAE={rec['gen_ipsae_max']:.3f} ipTM={rec['gen_iptm']:.3f} "
                f"pLDDT={rec['gen_plddt_binder']:.1f} hq={hq} kept={n_kept}",
                flush=True,
            )

    for job_i, (length, epitope) in enumerate(jobs):
        elapsed = time.time() - t0
        if elapsed > budget_s and job_i > 0:
            print(f"[stop] budget {args.budget_min:.0f} min reached before L={length} {epitope}.", flush=True)
            break
        if length not in feature_cache:
            tf = time.time()
            feature_cache[length] = design.load_binder_features(
                boltz2_module, length, wt, chains["A"][0], chains["B"][0], a3m
            )
            assert_new_sites(feature_cache[length][0], length, wt, presets)
            print(f"[features] L={length} ready in {time.time() - tf:.1f}s.", flush=True)
        features, writer = feature_cache[length]
        epitope_idx = presets[epitope]
        tag = f"remote_{epitope}_L{length}_b000"
        print(f"\n=== [boltz2] L={length} epitope={epitope} n={len(epitope_idx)} kept={n_kept} ===", flush=True)
        contact_loss = sp.BinderTargetContact(epitope_idx=epitope_idx, contact_distance=16.0)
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
            num_samples=1,
        )
        loss_nocys = NoCys(raw_loss)
        batch_seed = (int(args.seed) + 10007 * int(length) + (0 if epitope == "dr3_de_cleft" else 17)) % (2**31 - 1)
        seed = int(np.random.default_rng(batch_seed).integers(0, 10_000_000))
        tb = time.time()
        init = jax.nn.softmax(0.5 * jax.random.gumbel(key=jax.random.key(seed), shape=(length, 19)))[None, ...]
        _, best_pssms = batched_simplex_APGM(
            loss_function=loss_nocys,
            x=init,
            n_steps=args.apgm_steps,
            stepsize=0.15 * np.sqrt(length),
            momentum=0.2,
            scale=1.0,
            max_gradient_norm=1.0,
        )
        sharp_pssms, _ = batched_simplex_APGM(
            loss_function=loss_nocys,
            x=jnp.log(best_pssms + 1e-5),
            n_steps=args.sharp_steps,
            stepsize=0.5 * np.sqrt(length),
            momentum=0.0,
            scale=1.3,
            logspace=True,
            max_gradient_norm=1.0,
        )
        eval_key = jax.random.key(seed)
        shared = jnp.broadcast_to(eval_key, (sharp_pssms.shape[0], *eval_key.shape))
        _vals, _, _ = batched_eval(loss_nocys, sharp_pssms, shared)
        init_19 = jnp.argmax(sharp_pssms[0], axis=-1)
        if args.greedy_steps > 0:
            best_19, best_val = batch_greedy_descent(
                loss_nocys,
                init_19,
                batch_size=1,
                steps=args.greedy_steps,
                alphabet_size=19,
                key=jax.random.key(seed + 1),
            )
            seq_str = "".join(tokens_19[int(t)] for t in np.asarray(best_19))
            final_loss = float(best_val)
        else:
            seq_str = "".join(tokens_19[int(t)] for t in np.asarray(init_19))
            final_loss = None
        if "C" in seq_str or len(seq_str) != length:
            print(f"  [drop] {tag} failed NoCys/length", flush=True)
            continue
        pred, ipsae, plddt_b, iptm = design.score_sequence(
            model, features, writer, seq_str, target_len, recycles=1, sampler=design_sampler, key=jax.random.key(0)
        )
        consider(f"{tag}_r0", seq_str, epitope, "parent", pred, ipsae, plddt_b, iptm, final_loss, None)
        try:
            variants = design.sample_soluble_mpnn_variants(
                mpnn, pred, length, n_variants=args.mpnn_variants, temp=0.15, seed=seed + 3
            )
        except Exception as exc:
            print(f"  [MPNN] {tag} inverse-fold failed ({exc})", flush=True)
            variants = []
        for vi, var_seq in enumerate(variants):
            if time.time() - t0 > budget_s + 180:
                print("[stop] budget overrun during MPNN refold.", flush=True)
                break
            var_id = f"{tag}_r0_mpnn{vi}"
            try:
                vpred, vipsae, vplddt, viptm = design.score_sequence(
                    model, features, writer, var_seq, target_len, recycles=1, sampler=design_sampler,
                    key=jax.random.key(vi + 1),
                )
            except Exception as exc:
                print(f"  [MPNN] {var_id} refold failed ({exc})", flush=True)
                continue
            consider(var_id, var_seq, epitope, "soluble_mpnn_refold", vpred, vipsae, vplddt, viptm, None, f"{tag}_r0")
        print(
            f"[batch] {tag} {time.time() - tb:.1f}s wall={(time.time() - t0) / 60:.1f} min "
            f"kept={n_kept} reject={n_reject} vram={_VRAM_PEAK} MiB",
            flush=True,
        )

    _VRAM_STOP.set()
    summary = {
        "engine": "mosaic_boltz2",
        "epitopes": {name: [f"{c}{r}{a}" for c, r, a in sites] for name, sites in EPITOPES.items()},
        "lengths": lengths,
        "msa_keep": args.msa_keep,
        "apgm_steps": args.apgm_steps,
        "sharp_steps": args.sharp_steps,
        "greedy_steps": args.greedy_steps,
        "sampler_steps": args.sampler_steps,
        "mpnn_variants": args.mpnn_variants,
        "n_attempt": n_attempt,
        "n_kept_trimer_compatible": n_kept,
        "n_rejected": n_reject,
        "n_high_quality": n_hq,
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "peak_vram_mib": _VRAM_PEAK,
        "filter": "chain_C_min_dist>=3.0 and glycan_min_dist>=3.0 on 2RE9 A/B/C Asn133+Asn229; 0 Cys",
        "fasta": str(fasta_path),
        "jsonl": str(jsonl_path),
        "attempts": str(attempts_path),
    }
    (out_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
