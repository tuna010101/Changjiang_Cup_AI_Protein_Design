#!/usr/bin/env python3
"""step3: small-step SolubleMPNN. Distinct from surface mpnn_surf / r2c.

Exposed and not in direct contact is only a candidate. Second-shell
residues that support the interface stay fixed. A candidate whose side
chain still packs internally and is not highly exposed also stays fixed.
Hydrophilic bias is applied only to free sites that are highly exposed
and make neither a packing contact nor a polar contact. Temperature stays
0.10. Each child changes at most 3 residues because each draw frees at
most 3 sites. No GPU.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
from itertools import combinations
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["JAX_PLATFORMS"] = "cpu"

STRATEGY = "step3"
MAX_MUTATIONS = 3
N_KEEP = 8
TEMPERATURE = 0.10
CONTACT_A = 6.0
SHELL_A = 6.0
MIN_SASA = 20.0
PACK_A = 4.5
POLAR_A = 3.5
REL_EXPOSED = 0.50
SEQ_SEP = 2
MAX_SUBSETS = 24
BACKBONE = {"N", "CA", "C", "O", "OXT"}
# Tien et al. 2013 theoretical maximum residue SASA, square angstroms.
MAX_SASA = {
    "A": 129.0, "R": 274.0, "N": 195.0, "D": 193.0, "C": 167.0,
    "Q": 225.0, "E": 223.0, "G": 104.0, "H": 224.0, "I": 197.0,
    "L": 201.0, "K": 236.0, "M": 224.0, "F": 240.0, "P": 159.0,
    "S": 155.0, "T": 172.0, "W": 285.0, "Y": 263.0, "V": 174.0,
}


def _sidechain_heavy(residue) -> list[int]:
    chosen = []
    for index in range(1, residue.nheavyatoms() + 1):
        if residue.atom_name(index).strip() not in BACKBONE:
            chosen.append(index)
    return chosen


def _named_heavy(residue, sidechain_only: bool) -> list[int]:
    chosen = []
    for index in range(1, residue.nheavyatoms() + 1):
        name = residue.atom_name(index).strip()
        if not name or name[0] not in {"N", "O"}:
            continue
        if sidechain_only and name in BACKBONE:
            continue
        chosen.append(index)
    return chosen


def _close(pose, left: int, left_atoms: list[int], right: int, right_atoms: list[int], cutoff: float) -> bool:
    if not left_atoms or not right_atoms:
        return False
    limit = cutoff * cutoff
    ra = pose.residue(left)
    rb = pose.residue(right)
    for ia in left_atoms:
        xyz = ra.xyz(ia)
        for ib in right_atoms:
            if xyz.distance_squared(rb.xyz(ib)) <= limit:
                return True
    return False


def classify_sites(pose, evo11) -> dict:
    from pyrosetta.rosetta.core.scoring.sasa import SasaCalc

    target_idx, binder_idx, _, _ = evo11._chain_indices(pose)
    if len(target_idx) != 219:
        raise RuntimeError(f"靶点长度 {len(target_idx)} != 219")
    interface = evo11._contacting(pose, binder_idx, target_idx, CONTACT_A)
    if len(interface) < 5:
        raise RuntimeError(f"界面接触残基只有 {len(interface)} 个")
    shell = set(evo11._second_shell(pose, binder_idx, interface, SHELL_A))
    calc = SasaCalc()
    calc.calculate(pose)
    sasa = calc.get_residue_sasa()
    local_of = {pose_index: local for local, pose_index in enumerate(binder_idx)}
    side = {index: _sidechain_heavy(pose.residue(index)) for index in binder_idx}
    polar = {index: _named_heavy(pose.residue(index), sidechain_only=True) for index in binder_idx}
    hetero = {index: _named_heavy(pose.residue(index), sidechain_only=False) for index in binder_idx}
    packing = set()
    polar_hit = set()
    for left_i, left in enumerate(binder_idx):
        for right in binder_idx[left_i + 1 :]:
            if local_of[right] - local_of[left] < SEQ_SEP:
                continue
            if _close(pose, left, side[left], right, side[right], PACK_A):
                packing.add(left)
                packing.add(right)
            if _close(pose, left, polar[left], right, hetero[right], POLAR_A) or _close(
                pose, right, polar[right], left, hetero[left], POLAR_A
            ):
                polar_hit.add(left)
                polar_hit.add(right)
    free = []
    bias = []
    n_candidate = 0
    n_pack_fixed = 0
    for index in binder_idx:
        if index in set(interface) or index in shell:
            continue
        try:
            area = float(sasa[index])
        except Exception:
            area = float(list(sasa)[index - 1])
        if area < MIN_SASA:
            continue
        n_candidate += 1
        aa = pose.residue(index).name1()
        rel = area / MAX_SASA.get(aa, 200.0)
        if index in packing and rel < REL_EXPOSED:
            n_pack_fixed += 1
            continue
        free.append(index)
        if rel >= REL_EXPOSED and index not in packing and index not in polar_hit:
            bias.append(index)
    return {
        "length": len(binder_idx),
        "n_interface": len(interface),
        "n_second_shell": len(shell),
        "n_candidate": n_candidate,
        "n_pack_fixed": n_pack_fixed,
        "free": free,
        "bias": bias,
    }


def _subsets(tokens: list[str], seed: int) -> list[tuple[str, ...]]:
    if not tokens:
        return []
    if len(tokens) <= MAX_MUTATIONS:
        return [tuple(tokens)]
    windows = []
    span = len(tokens)
    for start in range(span):
        window = tuple(tokens[(start + offset) % span] for offset in range(MAX_MUTATIONS))
        if window not in windows:
            windows.append(window)
    pool = list(combinations(tokens, MAX_MUTATIONS))
    if len(pool) <= MAX_SUBSETS:
        return pool
    rng = random.Random(seed)
    picked = []
    seen = set()
    for window in windows:
        if window not in seen:
            seen.add(window)
            picked.append(window)
    rng.shuffle(pool)
    for combo in pool:
        if len(picked) >= MAX_SUBSETS:
            break
        if combo not in seen:
            seen.add(combo)
            picked.append(combo)
    return picked


def _sample_capped(model, aa_order, evo11, pdb_path: str, subset: tuple[str, ...], bias_tokens: set[str], parent: str, taken: set[str], seed: int) -> list[dict]:
    model.set_seed(seed)
    model.prep_inputs(pdb_filename=pdb_path, chain="A,B", rm_aa="C", verbose=False)
    allowed = set(subset)
    binder_fixed = []
    pdb = model.pdb
    for residue, chain in zip(pdb["idx"]["residue"], pdb["idx"]["chain"]):
        if chain != "B":
            continue
        token = f"B{int(residue)}"
        if token not in allowed:
            binder_fixed.append(token)
    fix_pos = "A," + ",".join(binder_fixed) if binder_fixed else "A"
    model.prep_inputs(pdb_filename=pdb_path, chain="A,B", fix_pos=fix_pos, rm_aa="C", verbose=False)
    fixed = {int(i) for i in model._inputs.get("fix_pos", [])}
    bias = model._inputs["bias"]
    residues = model.pdb["idx"]["residue"]
    chains = model.pdb["idx"]["chain"]
    for index, (residue, chain) in enumerate(zip(residues, chains)):
        if index in fixed or chain != "B":
            continue
        token = f"B{int(residue)}"
        if token not in bias_tokens:
            continue
        for aa, value in evo11.HYDROPHILIC_BIAS.items():
            bias[index, aa_order[aa]] += value
    sampled = model.sample(num=1, batch=8, temperature=TEMPERATURE)
    kept = []
    for seq in sampled["seq"]:
        parts = str(seq).split("/")
        if len(parts) != 2:
            continue
        binder = parts[1]
        if binder in taken or binder == parent or len(binder) != len(parent):
            continue
        if not evo11.chemistry_clean(binder):
            continue
        mutations = evo11.mutation_list(parent, binder)
        if not 1 <= len(mutations) <= MAX_MUTATIONS:
            continue
        taken.add(binder)
        kept.append(
            {
                "sequence": binder,
                "mutations": mutations,
                "engine": "solublempnn_step3",
                "temperature": TEMPERATURE,
            }
        )
    return kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parents_tsv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--dalphaball", required=True)
    parser.add_argument("--evo_script", required=True)
    parser.add_argument("--max_parents", type=int, default=0)
    parser.add_argument("--seed_offset", type=int, default=0)
    parser.add_argument("--exclude_fasta", default="")
    parser.add_argument("--id_tag", default="step3")
    parser.add_argument("--n_keep", type=int, default=N_KEEP)
    args = parser.parse_args()
    if args.n_keep < 1:
        raise SystemExit("n_keep 至少为 1")
    excluded: dict[str, set[str]] = {}
    if args.exclude_fasta:
        header = ""
        chunks: list[str] = []
        for line in Path(args.exclude_fasta).read_text().splitlines():
            if line.startswith(">"):
                if header:
                    excluded.setdefault(header.split("__")[0], set()).add("".join(chunks))
                header = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
        if header:
            excluded.setdefault(header.split("__")[0], set()).add("".join(chunks))

    import importlib.util

    spec = importlib.util.spec_from_file_location("evo11", args.evo_script)
    evo11 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evo11)

    import jax
    from colabdesign.af.alphafold.common import residue_constants
    from colabdesign.mpnn import mk_mpnn_model

    devices = [str(device) for device in jax.devices()]
    if any("gpu" in item.lower() or "cuda" in item.lower() for item in devices):
        raise SystemExit(f"step3 看到了 GPU: {devices}")
    print(f"STEP3 devices={devices} max_mut={MAX_MUTATIONS} T={TEMPERATURE}", flush=True)
    evo11._worker_init(args.dalphaball)
    import pyrosetta

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pdb_dir = out / "parent_pdb"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = out / "step3.fasta"
    map_path = out / "step3_map.csv"
    site_path = out / "step3_sites.csv"
    done = set()
    if map_path.is_file() and site_path.is_file():
        with site_path.open() as handle:
            for row in csv.DictReader(handle):
                if row.get("status") == "ok":
                    done.add(row["parent_short"])
    parents = list(csv.DictReader(open(args.parents_tsv), delimiter="\t"))
    if args.max_parents > 0:
        parents = parents[: args.max_parents]
    model = mk_mpnn_model(model_name="v_48_020", backbone_noise=0.0, weights="soluble", seed=20261127)
    aa_order = residue_constants.restype_order
    map_fields = ["design_id", "parent_id", "parent_short", "n_mutations", "mutations", "n_free_sites", "n_bias_sites"]
    site_fields = [
        "parent_short", "parent_id", "cluster_id", "length", "n_interface", "n_second_shell",
        "n_candidate", "n_pack_fixed", "n_free", "n_bias", "n_kept", "status",
    ]
    new_map = not map_path.is_file()
    new_site = not site_path.is_file()
    with fasta_path.open("a") as fasta, map_path.open("a", newline="") as mapping, site_path.open("a", newline="") as sites:
        map_writer = csv.DictWriter(mapping, fieldnames=map_fields)
        site_writer = csv.DictWriter(sites, fieldnames=site_fields)
        if new_map:
            map_writer.writeheader()
        if new_site:
            site_writer.writeheader()
        for parent in parents:
            cluster = int(parent["cluster_id"])
            short = f"t3c{cluster:03d}"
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
            seq = None
            try:
                target_idx, binder_idx, _, _ = evo11._chain_indices(pose)
                seq = evo11._sequence(pose, binder_idx)
                if not evo11.chemistry_clean(seq):
                    raise RuntimeError("chemistry")
                info = classify_sites(pose, evo11)
            except RuntimeError as exc:
                print(f"SKIP {short} {exc}", flush=True)
                site_writer.writerow(
                    {
                        "parent_short": short,
                        "parent_id": parent["design_id"],
                        "cluster_id": cluster,
                        "length": "",
                        "n_interface": "",
                        "n_second_shell": "",
                        "n_candidate": "",
                        "n_pack_fixed": "",
                        "n_free": "",
                        "n_bias": "",
                        "n_kept": 0,
                        "status": "skip",
                    }
                )
                sites.flush()
                continue
            free_tokens = [evo11._pdb_token(pose, index) for index in info["free"]]
            bias_tokens = {evo11._pdb_token(pose, index) for index in info["bias"]}
            print(
                f"PARENT {short} L={info['length']} iface={info['n_interface']} "
                f"shell={info['n_second_shell']} candidate={info['n_candidate']} "
                f"pack_fixed={info['n_pack_fixed']} free={len(free_tokens)} bias={len(bias_tokens)}",
                flush=True,
            )
            kept = []
            if free_tokens:
                pdb_path = pdb_dir / f"{short}.pdb"
                pose.dump_pdb(str(pdb_path))
                taken = {seq} | excluded.get(short, set())
                seed = 20261127 + cluster * 17 + args.seed_offset
                for draw, subset in enumerate(_subsets(free_tokens, seed)):
                    if len(kept) >= args.n_keep:
                        break
                    kept.extend(
                        _sample_capped(
                            model,
                            aa_order,
                            evo11,
                            str(pdb_path),
                            subset,
                            bias_tokens,
                            seq,
                            taken,
                            seed + draw * 101,
                        )
                    )
                    kept = kept[: args.n_keep]
            for index, cand in enumerate(kept, start=1):
                design_id = f"{short}__{args.id_tag}_{index}"
                fasta.write(f">{design_id}\n{cand['sequence']}\n")
                map_writer.writerow(
                    {
                        "design_id": design_id,
                        "parent_id": parent["design_id"],
                        "parent_short": short,
                        "n_mutations": len(cand["mutations"]),
                        "mutations": ",".join(cand["mutations"]),
                        "n_free_sites": len(free_tokens),
                        "n_bias_sites": len(bias_tokens),
                    }
                )
            site_writer.writerow(
                {
                    "parent_short": short,
                    "parent_id": parent["design_id"],
                    "cluster_id": cluster,
                    "length": info["length"],
                    "n_interface": info["n_interface"],
                    "n_second_shell": info["n_second_shell"],
                    "n_candidate": info["n_candidate"],
                    "n_pack_fixed": info["n_pack_fixed"],
                    "n_free": len(free_tokens),
                    "n_bias": len(bias_tokens),
                    "n_kept": len(kept),
                    "status": "ok",
                }
            )
            fasta.flush()
            mapping.flush()
            sites.flush()
            print(f"STEP3 {short} n={len(kept)}", flush=True)
    print("BATCH_DONE", flush=True)


if __name__ == "__main__":
    main()
