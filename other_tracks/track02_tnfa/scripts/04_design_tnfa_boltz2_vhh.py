#!/usr/bin/env python3
"""Engine 2: Mosaic Boltz2 + AbMPNN VHH CDR optimizer against TNF-alpha A+B dimer."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track02_tnfa"
os.environ.setdefault("MOSAIC_CACHE_DIR", str(ROOT / "cache" / "mosaic"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.85")

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(TRACK / "scripts"))

import jax
import jax.numpy as jnp
import numpy as np

from check_novelty import global_alignment_stats, read_fasta  # noqa: E402
from ipsae_utils import compute_ipsae_from_pae  # noqa: E402
from tnfa_trimer_geometry import CHAIN_LEN, TNFR_PATCH_A, TNFR_PATCH_B, seq_liabilities  # noqa: E402

VHH3_A = (20, 21, 22, 23, 24, 25, 65, 66, 67, 68, 70)
VHH3_B = (104, 105, 107, 110, 111, 137, 138, 139, 140, 141, 142)


def cap_monomer_a3m(src: Path, dst: Path, max_seqs: int = 128) -> Path:
    if dst.is_file() and dst.stat().st_size > 100:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    lines = [ln for ln in src.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    out = []
    n = 0
    i = 0
    while i + 1 < len(lines):
        if lines[i].startswith(">"):
            out.append(lines[i])
            out.append(lines[i + 1])
            n += 1
            if n >= max_seqs:
                break
            i += 2
        else:
            i += 1
    dst.write_text("\n".join(out) + "\n", encoding="utf-8")
    return dst


def max_known_pct(seq: str, known: list[tuple[str, str]]) -> float:
    best = 0.0
    for _, ks in known:
        idn, cov = global_alignment_stats(seq, ks)
        if cov >= 0.80 and idn > best:
            best = idn
    return round(100.0 * best, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--target_candidates", type=int, default=30)
    ap.add_argument("--budget_min", type=float, default=35.0)
    ap.add_argument("--apgm_steps", type=int, default=20)
    ap.add_argument("--sharp_steps", type=int, default=6)
    ap.add_argument("--greedy_steps", type=int, default=0)
    ap.add_argument("--sampler_steps", type=int, default=10)
    ap.add_argument("--msa_keep", type=int, default=128)
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    import mosaic.losses.structure_prediction as sp
    import mosaic.models.boltz2 as boltz2_module
    from mosaic.common import TOKENS, LossTerm
    from mosaic.losses.protein_mpnn import InverseFoldingSequenceRecovery
    from mosaic.losses.transformations import SetPositions
    from mosaic.models.boltz2 import Boltz2
    from mosaic.optimizers import batch_greedy_descent, batched_simplex_APGM
    from mosaic.proteinmpnn.mpnn import load_abmpnn

    out_dir = Path(args.out_dir)
    struct_dir = out_dir / "structures"
    struct_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "designs.jsonl"
    fasta_path = out_dir / "designs.fasta"

    frameworks = json.loads((TRACK / "data" / "vhh_frameworks.json").read_text())
    wt = read_fasta(TRACK / "data" / "pdbs" / "tnfa_official_wt.fasta")[0][1]
    assert len(wt) == CHAIN_LEN
    a3m_cap = cap_monomer_a3m(TRACK / "data" / "pdbs" / "target.a3m", out_dir / f"target_msa{args.msa_keep}.a3m", max_seqs=args.msa_keep)
    known = read_fasta(TRACK / "literature" / "known_binders_novelty_db.fasta")

    cys_idx = TOKENS.index("C")
    tokens_19 = TOKENS[:cys_idx] + TOKENS[cys_idx + 1 :]

    class NoCys19(LossTerm):
        inner: LossTerm

        def __call__(self, seq19, key=None):
            s20 = jnp.insert(seq19, cys_idx, 0.0, axis=-1)
            return self.inner(s20, key=key)

    t0 = time.time()
    model = Boltz2()
    abmpnn = load_abmpnn()
    design_sampler = model.sampler(args.sampler_steps)
    print(f"[boltz2-vhh] Loaded Boltz2 + AbMPNN in {time.time()-t0:.1f}s", flush=True)

    seen_seq, existing_ids = set(), set()
    if jsonl_path.exists():
        for ln in jsonl_path.read_text().splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing_ids.add(r["design_id"])
                seen_seq.add(r["sequence"])

    jobs = []
    if args.smoke:
        jobs = [(frameworks[1], "tnfr_cleft", 0), (frameworks[3], "ada_vhh3_rim", 0)]
    else:
        for fi, fw in enumerate(frameworks):
            for rep in range(4):
                epi = "tnfr_cleft" if rep < 3 else "ada_vhh3_rim"
                jobs.append((fw, epi, rep))

    feat_cache = {}
    prev_len = None
    budget_s = args.budget_min * 60.0
    for fw, epi, rep in jobs:
        if len(seen_seq) >= args.target_candidates:
            break
        if len(seen_seq) > 0 and (time.time() - t0) > budget_s:
            print(f"[boltz2-vhh] Budget reached distinct={len(seen_seq)}", flush=True)
            break

        did = f"btz_{fw['name']}_{epi}_r{rep}"
        if did in existing_ids:
            continue

        fw_name = fw["name"]
        masked = fw["masked_sequence"]
        L = len(masked)
        if prev_len is not None and prev_len != L:
            jax.clear_caches()
            feat_cache.clear()
        prev_len = L
        cdr_idx = fw["cdr_indices"]
        n_cdr = len(cdr_idx)

        if fw_name not in feat_cache:
            tf = time.time()
            yaml = "\n".join([
                "version: 1",
                "sequences:",
                f"  - protein:\n      id: [A]\n      sequence: {masked.replace('X', 'A')}\n      msa: empty",
                f"  - protein:\n      id: [B]\n      sequence: {wt}\n      msa: {a3m_cap}",
                f"  - protein:\n      id: [C]\n      sequence: {wt}\n      msa: {a3m_cap}",
                "",
            ])
            feats, writer = boltz2_module.load_features_and_structure_writer(yaml)
            feat_cache[fw_name] = (feats, writer)
            print(f"[boltz2-vhh] Features {fw_name} (L={L}, n_cdr={n_cdr}) built in {time.time()-tf:.1f}s", flush=True)
        feats, writer = feat_cache[fw_name]

        if epi == "tnfr_cleft":
            ep_idx = np.asarray([L + (p - 1) for p in TNFR_PATCH_A] + [L + CHAIN_LEN + (p - 1) for p in TNFR_PATCH_B], dtype=np.int32)
        else:
            ep_idx = np.asarray([L + (p - 1) for p in VHH3_A] + [L + CHAIN_LEN + (p - 1) for p in VHH3_B], dtype=np.int32)
        par_idx = np.asarray(cdr_idx, dtype=np.int32)

        struct_loss = (
            1.5 * sp.BinderTargetContact(paratope_idx=par_idx, epitope_idx=ep_idx, contact_distance=16.0)
            + 0.05 * sp.TargetBinderPAE()
            + 0.05 * sp.BinderTargetPAE()
            + 0.04 * sp.IPTMLoss()
            + 0.4 * sp.WithinBinderPAE()
            + 0.025 * sp.pTMEnergy()
            + 0.1 * sp.PLDDTLoss()
            + 2.0 * InverseFoldingSequenceRecovery(abmpnn, temp=jnp.array(0.05))
        )
        m_loss = model.build_loss(
            loss=struct_loss,
            features=feats,
            recycling_steps=1,
            sampler=design_sampler,
            num_samples=1,
        )
        sp_loss = SetPositions.from_sequence(wildtype=masked, loss=m_loss)
        loss19 = NoCys19(inner=sp_loss)

        tb = time.time()
        s_val = (args.seed + 131 * rep + 17 * frameworks.index(fw) + (0 if epi == "tnfr_cleft" else 7)) % (2**31 - 1)
        init19 = jax.nn.softmax(0.5 * jax.random.gumbel(key=jax.random.key(s_val), shape=(1, n_cdr, 19)))
        _, best19 = batched_simplex_APGM(
            loss_function=loss19,
            x=init19,
            n_steps=args.apgm_steps,
            stepsize=0.20 * np.sqrt(n_cdr),
            momentum=0.2,
            scale=1.0,
            max_gradient_norm=1.0,
        )
        sharp19, _ = batched_simplex_APGM(
            loss_function=loss19,
            x=jnp.log(best19 + 1e-5),
            n_steps=args.sharp_steps,
            stepsize=0.5 * np.sqrt(n_cdr),
            momentum=0.0,
            scale=1.3,
            logspace=True,
            max_gradient_norm=1.0,
        )
        cand19 = jnp.argmax(sharp19[0], axis=-1)
        if args.greedy_steps > 0:
            cand19, best_v = batch_greedy_descent(
                loss19, cand19, batch_size=2, steps=args.greedy_steps, alphabet_size=19, key=jax.random.key(s_val + 1)
            )
            final_loss = float(best_v)
        else:
            final_loss = 0.0

        cdr_seq = "".join(tokens_19[int(i)] for i in np.asarray(cand19))
        s20_cdr = jax.nn.one_hot(jnp.array([TOKENS.index(a) for a in cdr_seq]), 20)
        full_pssm = sp_loss.sequence(s20_cdr)
        seq = "".join(TOKENS[int(i)] for i in np.asarray(full_pssm.argmax(-1)))

        liab = seq_liabilities(seq)
        chem = liab["n_NG"] + liab["n_DG"] + liab["n_DS"] + liab["n_NS"] + liab["n_NxST"]
        nov = max_known_pct(seq, known)

        pred = model.predict(
            PSSM=full_pssm,
            writer=writer,
            features=feats,
            recycling_steps=2,
            sampler=design_sampler,
            key=jax.random.key(0),
        )
        pae = np.asarray(pred.pae, dtype=np.float64)
        if pae.ndim == 3:
            pae = pae[0]
        plddt = np.asarray(pred.plddt, dtype=np.float64).reshape(-1)
        if plddt.max() <= 1.5:
            plddt *= 100.0
        ips = compute_ipsae_from_pae(pae, target_len=2 * CHAIN_LEN, binder_len=L, target_first=False)
        b_plddt = float(plddt[:L].mean())
        iptm = float(np.asarray(pred.iptm))

        cif_p = struct_dir / f"{did}.cif"
        pred.st.make_mmcif_document().write_file(str(cif_p))

        rec = {
            "design_id": did,
            "engine": "boltz2_vhh",
            "framework": fw_name,
            "epitope_mode": epi,
            "sequence": seq,
            "length": L,
            "n_cys": liab["n_cys"],
            "chem_liabilities": chem,
            "max_known_id_pct": nov,
            "gen_ipsae_max": round(float(ips["ipsae_max"]), 4),
            "gen_iptm": round(iptm, 4),
            "gen_plddt_binder": round(b_plddt, 2),
            "final_loss": round(final_loss, 4),
            "elapsed_sec": round(time.time() - tb, 1),
        }
        print(
            f"[+] {did} L={L} cys={liab['n_cys']} chem={chem} nov={nov}% "
            f"| ipSAE={rec['gen_ipsae_max']} ipTM={rec['gen_iptm']} pLDDT={rec['gen_plddt_binder']} ({rec['elapsed_sec']}s)",
            flush=True,
        )
        if liab["n_cys"] == 2 and nov <= 70.0 and seq not in seen_seq:
            with jsonl_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            with fasta_path.open("a") as fh:
                fh.write(f">{did}\n{seq}\n")
            if chem == 0:
                with (out_dir / "clean_designs.fasta").open("a") as fh:
                    fh.write(f">{did}\n{seq}\n")
            existing_ids.add(did)
            seen_seq.add(seq)
        else:
            print(f"  [filter-drop] {did}: cys={liab['n_cys']} chem={chem} nov={nov}%", flush=True)


if __name__ == "__main__":
    main()
