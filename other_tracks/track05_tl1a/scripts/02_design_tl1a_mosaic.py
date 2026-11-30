#!/usr/bin/env python3
"""Lean Mosaic-Boltz2 minibinders for the TL1A A/B inter-protomer cleft.

Target input is two TargetChain objects (2RE9 chains A and B), each the official
O95150 Leu72–Leu251 sequence (180 aa). Crystal coordinates cover UniProt 88–251
and are passed as Boltz-2 templates. BinderTargetContact.epitope_idx is 0-based
into the concatenated target that follows the binder (binder is chain 0):

    chain A index = UniProt - 72
    chain B index = 180 + (UniProt - 72)

The residue before N207 is S206, not R206. An index of (resseq - 1) does not
land on N207. This script asserts that mapping before any JAX optimization.

Generation does not call ESMFold2. The official gate is a separate script.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
CACHE_ROOT = ROOT / "cache" / "mosaic"
os.environ.setdefault("MOSAIC_CACHE_DIR", str(CACHE_ROOT))
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "huggingface"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.88")

sys.path.insert(0, str(ROOT / "scripts"))

import gemmi
import jax
import jax.numpy as jnp
import numpy as np
from Bio.Align import PairwiseAligner

from ipsae_utils import compute_ipsae_from_pae, compute_sequence_developability

UNIPROT_START = 72
CHAIN_LEN = 180
PDB_FIRST = 88  # first observed residue on tl1a_2re9_dimerAB_clean.pdb
PDB_LAST = 251

# (chain, uniprot resseq, one-letter). PDB resseq == UniProt on the clean dimer.
FLOOR_SITES = (
    ("A", 207, "N"),
    ("A", 208, "W"),
    ("A", 209, "F"),
    ("A", 241, "E"),
    ("B", 175, "D"),
    ("B", 176, "S"),
    ("B", 192, "T"),
)
RIM_EXTRA = (
    ("A", 124, "G"),
    ("A", 156, "R"),
    ("A", 157, "G"),
    ("A", 158, "M"),
    ("A", 239, "T"),
    ("A", 240, "K"),
)
RIM_SITES = FLOOR_SITES + RIM_EXTRA
EPITOPES = {"floor": FLOOR_SITES, "rim": RIM_SITES}


def epitope_index(chain: str, resseq: int) -> int:
    """0-based index into concatenated target (chain A then chain B), not the binder."""
    if chain not in ("A", "B"):
        raise ValueError(chain)
    offset = 0 if chain == "A" else CHAIN_LEN
    return offset + (int(resseq) - UNIPROT_START)


def read_wt_sequence() -> str:
    fasta = TRACK / "data" / "pdbs" / "tl1a_official_wt.fasta"
    seq = "".join(ln.strip() for ln in fasta.read_text().splitlines() if ln.strip() and not ln.startswith(">"))
    if len(seq) != CHAIN_LEN or seq[0] != "L" or seq[-1] != "L":
        raise RuntimeError(f"Official WT is not Leu72–Leu251 (180 aa): len={len(seq)} {seq[:1]}..{seq[-1:]}")
    return seq


def load_dimer_chains():
    pdb = TRACK / "data" / "pdbs" / "tl1a_2re9_dimerAB_clean.pdb"
    st = gemmi.read_structure(str(pdb))
    st.remove_ligands_and_waters()
    chains = {}
    for name in ("A", "B"):
        chain = st[0][name]
        seq = gemmi.one_letter_code([res.name for res in chain])
        ids = [(res.seqid.num, res.seqid.icode.strip()) for res in chain]
        expected = [(i, "") for i in range(PDB_FIRST, PDB_LAST + 1)]
        if ids != expected:
            raise RuntimeError(
                f"Chain {name} resseq is not contiguous {PDB_FIRST}..{PDB_LAST}: "
                f"n={len(ids)} first={ids[:2]} last={ids[-2:]}"
            )
        chains[name] = (chain, seq)
    return pdb, chains


def assert_template_alignment(wt: str, pdb_seq: str) -> None:
    """Boltz-2 maps templates with an ungapped local alignment (gap open -1000)."""
    aligner = PairwiseAligner(scoring="blastp", mode="local")
    aligner.open_gap_score = -1000
    aligner.extend_gap_score = -1000
    hit = None
    for aln in aligner.align(wt, pdb_seq):
        q0, q1 = int(aln.coordinates[0][0]), int(aln.coordinates[0][1])
        t0, t1 = int(aln.coordinates[1][0]), int(aln.coordinates[1][1])
        if t0 == 0 and (t1 - t0) == len(pdb_seq) and (q1 - q0) == len(pdb_seq):
            hit = (q0, q1)
            break
    if hit is None:
        raise RuntimeError("Crystal sequence is not an ungapped substring of Leu72–Leu251")
    q0, q1 = hit
    if q0 != PDB_FIRST - UNIPROT_START:
        raise RuntimeError(
            f"Template alignment starts at WT index {q0}, expected {PDB_FIRST - UNIPROT_START} "
            f"(UniProt {PDB_FIRST})"
        )
    if wt[q0:q1] != pdb_seq:
        raise RuntimeError("Aligned WT slice does not equal the crystal chain sequence")


def assert_hotspot_indexing(wt: str, chains: dict) -> dict[str, list[int]]:
    """Print and lock hotspot indices before any JAX optimization."""
    if len(wt) != CHAIN_LEN:
        raise RuntimeError(len(wt))
    # The off-by-one guess in the brief. UniProt 206 is serine, not arginine.
    neighbor = wt[206 - UNIPROT_START]
    if neighbor == "R":
        raise RuntimeError("UniProt 206 decoded as R; refusing to continue until the FASTA is rechecked")
    if neighbor != "S" or wt[207 - UNIPROT_START] != "N":
        raise RuntimeError(
            f"Window around 207 is {wt[204 - UNIPROT_START:211 - UNIPROT_START]} "
            f"(expected S206, N207)"
        )
    print(
        "[index] UniProt 204–210 on Leu72–Leu251: "
        + " ".join(f"{u}{wt[u - UNIPROT_START]}" for u in range(204, 211)),
        flush=True,
    )
    print(
        "[index] Off-by-one trap: resseq-1 = 206 is not an index into this 180-aa chain "
        f"(len={CHAIN_LEN}). The residue before N207 is S206 at 0-based index "
        f"{206 - UNIPROT_START} = {neighbor}. It is not R206, and it is not a hotspot.",
        flush=True,
    )
    crop_idx = 207 - PDB_FIRST
    print(
        f"[index] Crystal-crop index of A207 is {crop_idx} (resseq {PDB_FIRST}..{PDB_LAST}). "
        f"That index is only valid for the 164-aa crop. On the 180-aa WT, index {crop_idx} "
        f"is {wt[crop_idx]}{UNIPROT_START + crop_idx}, not N207.",
        flush=True,
    )

    presets: dict[str, list[int]] = {}
    for name, sites in EPITOPES.items():
        idxs = []
        for chain_name, resseq, aa in sites:
            idx = epitope_index(chain_name, resseq)
            if not 0 <= idx < 2 * CHAIN_LEN:
                raise RuntimeError(f"{chain_name}{resseq} index {idx} outside concatenated target")
            chain_local = resseq - UNIPROT_START
            if wt[chain_local] != aa:
                raise RuntimeError(f"WT {chain_name}{resseq} idx {chain_local} is {wt[chain_local]}, expected {aa}")
            pdb_chain, pdb_seq = chains[chain_name]
            pdb_local = resseq - PDB_FIRST
            pdb_aa = pdb_seq[pdb_local]
            pdb_res = gemmi.one_letter_code([pdb_chain[pdb_local].name])
            if pdb_aa != aa or pdb_res != aa or pdb_chain[pdb_local].seqid.num != resseq:
                raise RuntimeError(
                    f"PDB {chain_name}{resseq} is {pdb_aa}/{pdb_res} resseq={pdb_chain[pdb_local].seqid.num}, expected {aa}"
                )
            wrong = resseq - 1
            if wrong == idx:
                raise RuntimeError(f"{chain_name}{resseq} collapsed onto resseq-1")
            idxs.append(idx)
            print(
                f"[index] {name} {chain_name}{resseq}{aa} -> target_idx {idx} "
                f"(chain-local {chain_local}, WT={wt[chain_local]}, "
                f"PDB crop idx {pdb_local}={pdb_aa})",
                flush=True,
            )
        if len(idxs) != len(set(idxs)):
            raise RuntimeError(f"Duplicate epitope indices in {name}")
        if name == "floor" and len(idxs) != 7:
            raise RuntimeError(len(idxs))
        if name == "rim" and len(idxs) != 13:
            raise RuntimeError(len(idxs))
        missing = [epitope_index(c, r) for c, r, _a in FLOOR_SITES if epitope_index(c, r) not in idxs]
        if missing:
            raise RuntimeError(f"{name} dropped floor sites {missing}")
        presets[name] = idxs
    return presets


def decode_boltz_sequence(features) -> str:
    import boltz.data.const as const

    rt = np.asarray(features["res_type"])
    while rt.ndim > 2:
        rt = rt[0]
    letters = []
    for row in rt:
        token = const.tokens[int(np.argmax(row))]
        letters.append(const.prot_token_to_letter.get(token, "?"))
    return "".join(letters)


def assert_feature_order(features, binder_len: int, wt: str, presets: dict[str, list[int]]) -> None:
    seq = decode_boltz_sequence(features)
    expect = binder_len + 2 * CHAIN_LEN
    if len(seq) != expect:
        raise RuntimeError(f"Boltz token sequence length {len(seq)} != binder+dimer {expect}: {seq[:20]}...")
    target = seq[binder_len:]
    if target[:CHAIN_LEN] != wt or target[CHAIN_LEN:] != wt:
        raise RuntimeError(
            "Target token order is not chain A (Leu72–Leu251) then chain B (same sequence). "
            f"A={target[:12]}... B={target[CHAIN_LEN:CHAIN_LEN + 12]}..."
        )
    binder_seq = seq[:binder_len]
    if any(aa != "X" for aa in binder_seq):
        raise RuntimeError(f"Binder placeholder is not poly-X: {binder_seq[:20]}")
    for name, sites in EPITOPES.items():
        for chain_name, resseq, aa in sites:
            idx = epitope_index(chain_name, resseq)
            got = target[idx]
            if got != aa:
                raise RuntimeError(
                    f"Feature {name} {chain_name}{resseq} target_idx {idx} is {got}, expected {aa}"
                )
            if idx not in presets[name]:
                raise RuntimeError(f"{name} missing locked index {idx}")
    print(
        f"[features] L={binder_len} tokens={len(seq)} binder=X*{binder_len} "
        f"target=A:{target[135]}207/B:{target[283]}175 "
        f"S206(A idx134)={target[134]} N207(A idx135)={target[135]}",
        flush=True,
    )


def cap_monomer_a3m(src: Path, dest: Path, max_seqs: int = 256) -> Path:
    """Keep the query plus the top ColabFold hits. Full depth (2203) OOMs the dimer trunk."""
    lines = [ln for ln in src.read_text().splitlines() if ln.strip()]
    out = []
    n = 0
    i = 0
    while i + 1 < len(lines) and n < max_seqs:
        if not lines[i].startswith(">"):
            raise RuntimeError(f"a3m out of register near {lines[i][:40]}")
        out.append(lines[i])
        out.append(lines[i + 1])
        n += 1
        i += 2
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(out) + "\n")
    print(f"[msa] capped {src.name} -> {dest.name} seqs={n}", flush=True)
    return dest


def load_binder_features(model_module, binder_len: int, wt: str, chain_a: gemmi.Chain, chain_b: gemmi.Chain, a3m: Path):
    """Binder (msa empty) + protomer A + protomer B, with the prefetched monomer a3m."""
    from mosaic.structure_prediction import TargetChain

    if not a3m.is_file() or a3m.stat().st_size < 1000:
        raise FileNotFoundError(a3m)
    query = a3m.read_text().splitlines()[1].strip()
    if query != wt:
        raise RuntimeError("target.a3m query is not Leu72–Leu251")

    # Clones: Boltz template writer renames chains and must not mutate the PDB.
    tmpl_a = chain_a.clone()
    tmpl_b = chain_b.clone()
    chains = [
        TargetChain(sequence="X" * binder_len, use_msa=False),
        TargetChain(sequence=wt, use_msa=True, template_chain=tmpl_a),
        TargetChain(sequence=wt, use_msa=True, template_chain=tmpl_b),
    ]
    tf, template_yaml = model_module.build_template_yaml("ABC", chains)
    if tf is None or not template_yaml:
        raise RuntimeError("Boltz template CIF was not built for chains A and B")
    yaml = "\n".join(
        [
            "version: 1",
            "sequences:",
            f"  - protein:\n      id: [A]\n      sequence: {'X' * binder_len}\n      msa: empty",
            f"  - protein:\n      id: [B]\n      sequence: {wt}\n      msa: {a3m}",
            f"  - protein:\n      id: [C]\n      sequence: {wt}\n      msa: {a3m}",
            template_yaml.rstrip(),
            "",
        ]
    )
    features, writer = model_module.load_features_and_structure_writer(yaml)
    writer._tl1a_template_handle = tf
    if float(np.asarray(features["template_mask"]).sum()) <= 0:
        raise RuntimeError("Boltz features have an empty template mask")
    return features, writer


def save_structure(st, cif_path: Path, pdb_path: Path) -> None:
    cif_path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(cif_path))
    st.write_pdb(str(pdb_path))


def sample_soluble_mpnn_variants(mpnn, pred, binder_len: int, n_variants: int, temp: float, seed: int) -> list[str]:
    """Same installed API as scripts/06_design_mosaic.py: inverse_fold(..., temp=, bias=)."""
    from mosaic.common import TOKENS
    from mosaic.losses.protein_mpnn import inverse_fold

    seqs = []
    seen = set()
    key = jax.random.key(seed)
    cys_idx = TOKENS.index("C")
    bias = jnp.zeros((binder_len, 20)).at[:, cys_idx].set(-1e6)
    output = pred.model_output
    for i in range(n_variants):
        tok_seq = inverse_fold(
            mpnn,
            binder_length=binder_len,
            output=output,
            temp=temp,
            key=jax.random.fold_in(key, i),
            bias=bias,
        )
        s = "".join(TOKENS[int(t)] for t in np.asarray(tok_seq))
        if "C" not in s and len(s) == binder_len and s not in seen:
            seen.add(s)
            seqs.append(s)
    return seqs


def append_design(jsonl_path: Path, fasta_path: Path, rec: dict, existing_ids: set[str], seen_seq: set[str]) -> bool:
    seq = rec["sequence"]
    if rec["design_id"] in existing_ids or seq in seen_seq or "C" in seq:
        return False
    if not 40 <= len(seq) <= 100:
        return False
    with jsonl_path.open("a") as handle:
        handle.write(json.dumps(rec) + "\n")
    with fasta_path.open("a") as handle:
        handle.write(f">{rec['design_id']}\n{seq}\n")
    existing_ids.add(rec["design_id"])
    seen_seq.add(seq)
    return True


def score_sequence(model, features, writer, seq: str, target_len: int, recycles: int, sampler, key):
    from mosaic.common import TOKENS

    binder_len = len(seq)
    tok20 = jnp.array([TOKENS.index(aa) for aa in seq])
    pred = model.predict(
        PSSM=jax.nn.one_hot(tok20, 20),
        features=features,
        recycling_steps=recycles,
        sampler=sampler,
        key=key,
        writer=writer,
    )
    pae = np.asarray(pred.pae, dtype=np.float64)
    if pae.ndim == 3:
        pae = pae[0]
    plddt = np.asarray(pred.plddt, dtype=np.float64).reshape(-1)
    if plddt.max() <= 1.5:
        plddt = plddt * 100.0
    ipsae = compute_ipsae_from_pae(pae, target_len=target_len, binder_len=binder_len, target_first=False)
    iptm = float(np.asarray(pred.iptm))
    return pred, ipsae, float(plddt[:binder_len].mean()), iptm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="68,76,84,92")
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--keep_top_per_batch", type=int, default=1)
    ap.add_argument("--apgm_steps", type=int, default=20)
    ap.add_argument("--sharp_steps", type=int, default=6)
    ap.add_argument("--greedy_steps", type=int, default=6)
    ap.add_argument("--sampler_steps", type=int, default=10)
    ap.add_argument("--mpnn_variants", type=int, default=10)
    ap.add_argument("--mpnn_keep_ipsae", type=float, default=0.08)
    ap.add_argument("--budget_min", type=float, default=36.0)
    ap.add_argument("--target_candidates", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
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
    struct_dir = out_dir / "structures"
    struct_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "designs.jsonl"
    fasta_path = out_dir / "designs.fasta"

    wt = read_wt_sequence()
    pdb_path, chains = load_dimer_chains()
    for name, (_chain, pdb_seq) in chains.items():
        if pdb_seq != wt[PDB_FIRST - UNIPROT_START :]:
            raise RuntimeError(f"Chain {name} sequence is not WT[{PDB_FIRST - UNIPROT_START}:]")
        assert_template_alignment(wt, pdb_seq)
    presets = assert_hotspot_indexing(wt, chains)
    (out_dir / "hotspot_index_check.json").write_text(
        json.dumps(
            {
                "uniprot_start": UNIPROT_START,
                "chain_len": CHAIN_LEN,
                "neighbor_of_N207": f"S206 index {206 - UNIPROT_START}",
                "not_R206": True,
                "floor_idx": presets["floor"],
                "rim_idx": presets["rim"],
                "pdb": str(pdb_path),
                "indexing": "target_idx = (0 if chain==A else 180) + (uniprot - 72); binder is chain 0 and is not in the index",
            },
            indent=2,
        )
        + "\n"
    )
    print("[index] Hotspot amino-acid assertion passed. JAX optimization has not started.", flush=True)

    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    for length in lengths:
        if not 40 <= length <= 100:
            raise RuntimeError(f"Length {length} outside 40..100")

    # Pass 0: two seeds at every length, floor and rim alternating, plus extra
    # seeds on epitopes whose length is already compiled. Completed design_ids
    # are skipped, so a resume spends its time on new seeds and missing lengths.
    # Pass 1: the other epitope, only if the wall clock still has room.
    jobs = []
    # Length 92 has not been optimized yet. Run it before extra seeds.
    jobs.append((92, "rim", 0, 0))
    jobs.append((92, "rim", 1, 0))
    jobs.append((84, "floor", 1, 0))
    for seed_i in (2, 3):
        jobs.append((68, "floor", seed_i, 0))
        jobs.append((76, "rim", seed_i, 0))
        jobs.append((84, "floor", seed_i, 0))
    for i, length in enumerate(lengths):
        epitope = "floor" if i % 2 == 0 else "rim"
        jobs.append((length, epitope, 0, 0))
        jobs.append((length, epitope, 1, 0))
    for i, length in enumerate(lengths):
        epitope = "rim" if i % 2 == 0 else "floor"
        jobs.append((length, epitope, 0, 1))

    existing_ids = set()
    seen_seq = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                existing_ids.add(rec["design_id"])
                seen_seq.add(rec["sequence"])
    print(f"[resume] existing designs={len(existing_ids)} distinct_seq={len(seen_seq)}", flush=True)

    # Featurize the shortest length and check token order BEFORE loading weights / optimizing.
    a3m = cap_monomer_a3m(TRACK / "data" / "pdbs" / "target.a3m", out_dir / "target_msa256.a3m", max_seqs=256)
    t_feat = time.time()
    features0, writer0 = load_binder_features(boltz2_module, lengths[0], wt, chains["A"][0], chains["B"][0], a3m)
    assert_feature_order(features0, lengths[0], wt, presets)
    print(f"[features] Token order checked in {time.time() - t_feat:.1f}s, before Boltz2 weight load.", flush=True)

    t0 = time.time()
    model = Boltz2()
    design_sampler = model.sampler(args.sampler_steps)
    mpnn = load_mpnn_sol(0.05)
    print(f"[boltz2] Weights loaded in {time.time() - t0:.1f}s.", flush=True)

    feature_cache = {lengths[0]: (features0, writer0)}
    target_len = 2 * CHAIN_LEN
    cys_idx = TOKENS.index("C")
    tokens_19 = TOKENS[:cys_idx] + TOKENS[cys_idx + 1 :]
    budget_s = args.budget_min * 60.0
    n_hq = 0

    def n_distinct() -> int:
        return len(seen_seq)

    for length, epitope, batch_i, pass_i in jobs:
        if n_distinct() >= args.target_candidates:
            print(f"[stop] distinct={n_distinct()} reached target {args.target_candidates}.", flush=True)
            break
        elapsed = time.time() - t0
        first_job = pass_i == 0 and batch_i == 0 and length == lengths[0]
        if elapsed > budget_s and n_distinct() > 0 and not first_job:
            print(
                f"[stop] budget {args.budget_min:.0f} min reached ({elapsed/60:.1f} min) "
                f"before L={length} {epitope} b{batch_i} pass={pass_i}; distinct={n_distinct()}.",
                flush=True,
            )
            break

        batch_tag = f"boltz2_{epitope}_L{length}_b{batch_i:03d}"
        parent_ids = [f"{batch_tag}_r{r}" for r in range(args.keep_top_per_batch)]
        if all(pid in existing_ids for pid in parent_ids):
            print(f"  [skip] {batch_tag} already completed.", flush=True)
            continue

        if length not in feature_cache:
            tf = time.time()
            feature_cache[length] = load_binder_features(
                boltz2_module, length, wt, chains["A"][0], chains["B"][0], a3m
            )
            assert_feature_order(feature_cache[length][0], length, wt, presets)
            print(f"[features] L={length} ready in {time.time() - tf:.1f}s.", flush=True)
        features, writer = feature_cache[length]
        epitope_idx = presets[epitope]

        print(
            f"\n=== [boltz2] L={length} epitope={epitope} ({len(epitope_idx)} sites) "
            f"batch={batch_i} distinct={n_distinct()} ===",
            flush=True,
        )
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

        batch_seed = (int(args.seed) + 10007 * int(length) + 1000003 * int(batch_i) + (0 if epitope == "floor" else 17)) % (2**31 - 1)
        seeds = np.random.default_rng(batch_seed).integers(0, 10_000_000, size=args.batch_size)
        tb = time.time()
        init_pssms = jnp.stack(
            [
                jax.nn.softmax(0.5 * jax.random.gumbel(key=jax.random.key(int(s)), shape=(length, 19)))
                for s in seeds
            ]
        )
        _, best_pssms = batched_simplex_APGM(
            loss_function=loss_nocys,
            x=init_pssms,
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
        eval_key = jax.random.key(int(seeds[0]))
        shared_keys = jnp.broadcast_to(eval_key, (sharp_pssms.shape[0], *eval_key.shape))
        vals, _, _ = batched_eval(loss_nocys, sharp_pssms, shared_keys)
        order = np.argsort(np.asarray(vals))

        for rank_i, cand_i in enumerate(order[: args.keep_top_per_batch]):
            design_id = f"{batch_tag}_r{rank_i}"
            if design_id in existing_ids:
                continue
            init_19 = jnp.argmax(sharp_pssms[int(cand_i)], axis=-1)
            if args.greedy_steps > 0:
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
            if "C" in seq_str or len(seq_str) != length:
                print(f"  [drop] {design_id} failed NoCys/length check", flush=True)
                continue

            pred, ipsae, plddt_b, iptm = score_sequence(
                model, features, writer, seq_str, target_len, recycles=1, sampler=design_sampler,
                key=jax.random.key(0),
            )
            dev = compute_sequence_developability(seq_str)
            hq = ipsae["ipsae_max"] >= 0.40 and plddt_b >= 70.0 and dev["n_cys"] == 0
            rec = {
                "design_id": design_id,
                "engine": "boltz2",
                "source": "parent",
                "epitope_mode": epitope,
                "epitope_idx": epitope_idx,
                "sequence": seq_str,
                "length": len(seq_str),
                "final_loss": round(final_loss, 4),
                "gen_iptm": round(iptm, 4),
                "gen_ipsae_max": round(ipsae["ipsae_max"], 4),
                "gen_ipsae_b2t": round(ipsae["ipsae_binder_to_target"], 4),
                "gen_pae_inter": round(ipsae["pae_interaction"], 3),
                "gen_plddt_binder": round(plddt_b, 2),
                "high_quality": hq,
                "elapsed_batch_sec": round(time.time() - tb, 1),
                **dev,
            }
            cif_path = struct_dir / f"{design_id}.cif"
            pdb_out = struct_dir / f"{design_id}.pdb"
            save_structure(pred.st, cif_path, pdb_out)
            if append_design(jsonl_path, fasta_path, rec, existing_ids, seen_seq):
                n_hq += int(hq)
                print(
                    f"  [+] {design_id} | ipSAE={rec['gen_ipsae_max']:.3f} ipTM={rec['gen_iptm']:.3f} "
                    f"pLDDT={rec['gen_plddt_binder']:.1f} hq={hq} distinct={n_distinct()}",
                    flush=True,
                )

            n_var = args.mpnn_variants
            if n_distinct() >= args.target_candidates:
                n_var = 0
            elif time.time() - t0 > budget_s:
                n_var = min(n_var, 3)
            try:
                variants = sample_soluble_mpnn_variants(
                    mpnn, pred, length, n_variants=n_var, temp=0.15, seed=int(seeds[int(cand_i)]) + rank_i + 1
                )
            except Exception as exc:
                print(f"  [MPNN] {design_id} inverse-fold failed ({exc})", flush=True)
                variants = []
            kept_var = 0
            for vi, var_seq in enumerate(variants):
                if var_seq in seen_seq or n_distinct() >= args.target_candidates:
                    continue
                var_id = f"{design_id}_mpnn{vi}"
                try:
                    vpred, vipsae, vplddt, viptm = score_sequence(
                        model, features, writer, var_seq, target_len, recycles=1, sampler=design_sampler,
                        key=jax.random.key(vi + 1),
                    )
                except Exception as exc:
                    print(f"  [MPNN] {var_id} refold failed ({exc})", flush=True)
                    continue
                if vipsae["ipsae_max"] < args.mpnn_keep_ipsae or vplddt < 50.0:
                    print(
                        f"  [MPNN-drop] {var_id} ipSAE={vipsae['ipsae_max']:.3f} pLDDT={vplddt:.1f}",
                        flush=True,
                    )
                    continue
                vdev = compute_sequence_developability(var_seq)
                vhq = vipsae["ipsae_max"] >= 0.40 and vplddt >= 70.0
                vrec = {
                    "design_id": var_id,
                    "engine": "boltz2",
                    "source": "soluble_mpnn_refold",
                    "parent_id": design_id,
                    "epitope_mode": epitope,
                    "sequence": var_seq,
                    "length": len(var_seq),
                    "final_loss": None,
                    "gen_iptm": round(viptm, 4),
                    "gen_ipsae_max": round(vipsae["ipsae_max"], 4),
                    "gen_ipsae_b2t": round(vipsae["ipsae_binder_to_target"], 4),
                    "gen_pae_inter": round(vipsae["pae_interaction"], 3),
                    "gen_plddt_binder": round(vplddt, 2),
                    "high_quality": vhq,
                    "elapsed_batch_sec": round(time.time() - tb, 1),
                    **vdev,
                }
                save_structure(vpred.st, struct_dir / f"{var_id}.cif", struct_dir / f"{var_id}.pdb")
                if append_design(jsonl_path, fasta_path, vrec, existing_ids, seen_seq):
                    kept_var += 1
                    n_hq += int(vhq)
                    print(
                        f"  [+mpnn] {var_id} | ipSAE={vrec['gen_ipsae_max']:.3f} "
                        f"pLDDT={vrec['gen_plddt_binder']:.1f} distinct={n_distinct()}",
                        flush=True,
                    )
            print(f"  [MPNN] {design_id} kept {kept_var}/{len(variants)} refolds", flush=True)

        print(
            f"[batch] {batch_tag} done in {time.time() - tb:.1f}s | distinct={n_distinct()} hq={n_hq} "
            f"wall={ (time.time() - t0) / 60:.1f} min",
            flush=True,
        )

    summary = {
        "distinct_sequences": n_distinct(),
        "high_quality_ipsae_ge_0.40_plddt_ge_70": n_hq,
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "lengths": lengths,
        "apgm_steps": args.apgm_steps,
        "sharp_steps": args.sharp_steps,
        "greedy_steps": args.greedy_steps,
        "sampler_steps": args.sampler_steps,
        "jsonl": str(jsonl_path),
        "fasta": str(fasta_path),
    }
    (out_dir / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[DONE] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
