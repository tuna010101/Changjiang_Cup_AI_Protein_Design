#!/root/autodl-tmp/changjiang/envs/bindcraft/bin/python
"""CPU-only Strategy 1 R1 directed evolution for TL1A trimer consensus parents.

Interface-locked SolubleMPNN (v_48_020 soluble weights, 0 Cys, hydrophilic surface
bias, 1-4 surface mutations) plus targeted 1-pt chemical-liability repairs
(NG/DG/DS/NS/NxST -> clean exposed substitutions). Target chains A, B, C stay
completely fixed; any binder residue within 5.5 A heavy-atom distance of any TL1A
protomer or buried (SASA < 20 A^2) is locked. NEVER prints sequences.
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
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
DALPHABALL = ROOT / "tools" / "BindCraft" / "functions" / "DAlphaBall.gcc"

STANDARD_AAS = set("ACDEFGHIKLMNPQRSTVWY")
HYDROPHILIC_BIAS = {
    "K": 1.2, "R": 1.2, "E": 1.2, "D": 1.0, "N": 1.0, "Q": 1.0, "S": 0.8, "T": 0.8,
    "A": -0.4, "V": -0.8, "L": -0.8, "I": -0.8, "M": -0.6, "F": -1.0, "W": -1.0,
}


def chem_hotspots(seq: str) -> int:
    n_ng = seq.count("NG")
    n_ns = seq.count("NS")
    n_dg = seq.count("DG")
    n_ds = seq.count("DS")
    n_nxst = sum(1 for i in range(len(seq) - 2) if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in "ST")
    return n_ng + n_ns + n_dg + n_ds + n_nxst


def chemistry_clean(seq: str) -> bool:
    return bool(seq) and set(seq).issubset(STANDARD_AAS - {"C"}) and chem_hotspots(seq) == 0


def mutation_list(wt: str, mut: str) -> list[str]:
    return [f"{a}{i}{b}" for i, (a, b) in enumerate(zip(wt, mut), 1) if a != b]


def load_pose_and_dump_pdb(pyrosetta, cif_path: Path, out_pdb: Path):
    pose = pyrosetta.pose_from_file(str(cif_path))
    pose.dump_pdb(str(out_pdb))
    return pose


def _motif_options(seq: str) -> list[list[tuple[int, str]]]:
    """Return minimal 1-pt conservative substitution options for each liability motif."""
    motifs: list[tuple[int, str]] = []
    covered: set[int] = set()
    i = 0
    while i < len(seq):
        if i + 2 < len(seq) and seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in "ST":
            motifs.append((i, seq[i : i + 3]))
            covered.update((i, i + 1, i + 2))
            i += 3
            continue
        if i + 1 < len(seq) and seq[i : i + 2] in {"NG", "NS", "DG", "DS"} and i not in covered:
            motifs.append((i, seq[i : i + 2]))
            covered.update((i, i + 1))
            i += 2
            continue
        i += 1
    opts: list[list[tuple[int, str]]] = []
    for pos, m in motifs:
        if m.startswith("N") and len(m) == 3:  # N-X-S/T
            opts.append([(pos, "Q"), (pos + 2, "A"), (pos, "D")])
        elif m == "NG":
            opts.append([(pos, "Q"), (pos + 1, "A"), (pos, "D")])
        elif m == "NS":
            opts.append([(pos, "Q"), (pos + 1, "T"), (pos, "D")])
        elif m == "DG":
            opts.append([(pos, "E"), (pos + 1, "A"), (pos, "N")])
        elif m == "DS":
            opts.append([(pos, "E"), (pos + 1, "T"), (pos, "N")])
    return opts


def liability_repairs(seq: str, taken: set[str], max_keep: int = 4) -> list[dict]:
    """Generate minimal isosteric 0-liability rescues across all motif sites."""
    from itertools import product

    opts = _motif_options(seq)
    if not opts:
        return []
    reps = []
    for combo in product(*opts):
        if len(reps) >= max_keep:
            break
        trial = list(seq)
        for idx, aa in combo:
            trial[idx] = aa
        cand = "".join(trial)
        if cand in taken or not chemistry_clean(cand):
            continue
        muts = mutation_list(seq, cand)
        if 1 <= len(muts) <= 4:
            taken.add(cand)
            reps.append({"sequence": cand, "mutations": muts, "engine": f"liability_repair_{len(muts)}pt"})
    return reps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parents_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_per_parent", type=int, default=8)
    ap.add_argument("--max_mut", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=20261128)
    args = ap.parse_args()

    import jax
    import pyrosetta
    from colabdesign.af.alphafold.common import residue_constants
    from colabdesign.mpnn import mk_mpnn_model
    from pyrosetta.rosetta.core.scoring.sasa import SasaCalc

    if any("gpu" in str(d).lower() or "cuda" in str(d).lower() for d in jax.devices()):
        raise SystemExit(f"GPU visible in CPU-only script: {jax.devices()}")

    pyrosetta.init(
        f"-mute all -ignore_unrecognized_res true -load_PDB_components false -holes:dalphaball {DALPHABALL}",
        silent=True,
    )

    out_dir = Path(args.out_dir)
    pdb_dir = out_dir / "parent_pdbs"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdb_dir.mkdir(parents=True, exist_ok=True)

    parents = list(csv.DictReader(open(args.parents_csv, encoding="utf-8")))
    model = mk_mpnn_model(model_name="v_48_020", backbone_noise=0.0, weights="soluble", seed=args.seed)
    aa_order = residue_constants.restype_order

    fasta_path = out_dir / "r1_candidates.fasta"
    map_path = out_dir / "r1_manifest.csv"
    rows = []
    flines = []

    for pidx, parent in enumerate(parents):
        did = parent["design_id"]
        cif = TRACK / parent["structure_path"]
        pdb_path = pdb_dir / f"{did}.pdb"
        pose = load_pose_and_dump_pdb(pyrosetta, cif, pdb_path)
        info = pose.pdb_info()

        target_idx, binder_idx = [], []
        for i in range(1, pose.total_residue() + 1):
            if not pose.residue(i).is_protein():
                continue
            ch = str(info.chain(i)).strip()
            if ch in {"A", "B", "C"}:
                target_idx.append(i)
            elif ch == "D":
                binder_idx.append(i)

        parent_seq = "".join(pose.residue(i).name1() for i in binder_idx)
        cutoff2 = 5.5 * 5.5
        contact = set()
        for bi in binder_idx:
            rb = pose.residue(bi)
            hit = False
            for ti in target_idx:
                ra = pose.residue(ti)
                for ia in range(1, ra.nheavyatoms() + 1):
                    xyz = ra.xyz(ia)
                    for ib in range(1, rb.nheavyatoms() + 1):
                        if xyz.distance_squared(rb.xyz(ib)) <= cutoff2:
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    break
            if hit:
                contact.add(bi)

        calc = SasaCalc()
        calc.calculate(pose)
        sasa = calc.get_residue_sasa()
        exposed_tokens = []
        fixed_0idx = set()
        for local0, bi in enumerate(binder_idx):
            try:
                val = float(sasa[bi])
            except Exception:
                val = float(list(sasa)[bi - 1])
            if bi not in contact and val >= 20.0:
                exposed_tokens.append(f"D{int(info.number(bi))}")
            else:
                fixed_0idx.add(local0)

        print(
            f"[R1] {did} L={len(parent_seq)} contact={len(contact)} exposed_designable={len(exposed_tokens)} "
            f"liabilities={chem_hotspots(parent_seq)}",
            flush=True,
        )
        if not exposed_tokens:
            continue

        taken = {parent_seq}
        kept = liability_repairs(parent_seq, taken, max_keep=3 if chem_hotspots(parent_seq) > 0 else 0)
        repair_patch = [
            (int(m[1:-1]) - 1, m[-1]) for m in (kept[0]["mutations"] if kept else [])
        ]

        rng = np.random.default_rng(args.seed + pidx * 7919)
        model.prep_inputs(pdb_filename=str(pdb_path), chain="A,B,C,D", rm_aa="C", verbose=False)
        all_d_tokens = [f"D{int(resn)}" for resn, chn in zip(model.pdb["idx"]["residue"], model.pdb["idx"]["chain"]) if chn == "D"]
        budget_surf = max(0, args.n_per_parent - len(kept))
        for rnd in range(14):
            if len(kept) >= args.n_per_parent or budget_surf == 0:
                break
            k_sub = min(max(1, args.max_mut - len(repair_patch)), len(exposed_tokens))
            if k_sub <= 0:
                break
            sub_exp = set(rng.choice(exposed_tokens, size=k_sub, replace=False).tolist())
            fix_tokens = ["A", "B", "C"] + [tok for tok in all_d_tokens if tok not in sub_exp]
            fix_pos = ",".join(fix_tokens)
            model.prep_inputs(pdb_filename=str(pdb_path), chain="A,B,C,D", fix_pos=fix_pos, rm_aa="C", verbose=False)
            fixed_indices = set(int(i) for i in model._inputs.get("fix_pos", []))
            bias = model._inputs["bias"]
            for idx in range(bias.shape[0]):
                if idx in fixed_indices:
                    continue
                for aa, val in HYDROPHILIC_BIAS.items():
                    bias[idx, aa_order[aa]] += val
            model.set_seed(args.seed + pidx * 1009 + rnd * 37)
            sampled = model.sample(num=1, batch=8, temperature=max(args.temperature, 0.16))
            for s in sampled["seq"]:
                parts = str(s).split("/")
                if len(parts) != 4:
                    continue
                binder = parts[3]
                if len(binder) != len(parent_seq):
                    continue
                if repair_patch and not chemistry_clean(binder):
                    chars = list(binder)
                    for idx0, aa in repair_patch:
                        chars[idx0] = aa
                    binder = "".join(chars)
                if binder in taken or not chemistry_clean(binder):
                    continue
                muts = mutation_list(parent_seq, binder)
                if not (1 <= len(muts) <= args.max_mut):
                    continue
                taken.add(binder)
                kept.append({
                    "sequence": binder,
                    "mutations": muts,
                    "engine": "solublempnn_surface_r1" if not repair_patch else "repair+surface_r1",
                })
                if len(kept) >= args.n_per_parent:
                    break

        for k_i, cand in enumerate(kept, 1):
            child_id = f"{did}__r1_{k_i}"
            flines.append(f">{child_id} parent={did} engine={cand['engine']} nmut={len(cand['mutations'])}")
            flines.append(cand["sequence"])
            rows.append({
                "design_id": child_id,
                "parent_id": did,
                "engine": cand["engine"],
                "n_mutations": len(cand["mutations"]),
                "mutations": ";".join(cand["mutations"]),
                "length": len(cand["sequence"]),
                "n_cys": cand["sequence"].count("C"),
                "chem_liabilities": chem_hotspots(cand["sequence"]),
                "sequence": cand["sequence"],
            })

    fasta_path.write_text("\n".join(flines) + ("\n" if flines else ""), encoding="utf-8")
    with map_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["design_id", "parent_id", "engine", "n_mutations", "mutations", "length", "n_cys", "chem_liabilities", "sequence"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"[R1] DONE total_children={len(rows)} fasta={fasta_path}", flush=True)


if __name__ == "__main__":
    main()
