#!/usr/bin/env python3
"""PSSM-guided single and double mutants of a docked VHH.

The input sequence is a fixed template (IgGM, RFantibody, or an R0 hit).
CDR residues, plus a short vernier flank that never includes cysteine, are
soft-optimized from a wild-type-biased simplex. Top-k substitutions from that
PSSM are enumerated as single and double mutants, then kept only when the
sequence still has exactly two cysteines, zero chemical liabilities, and
<= 70% identity to the known-binder database.

Run with ``tools/mosaic/.venv/bin/python``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
sys.path.insert(0, str(ROOT / "other_tracks" / "shared_vhh"))

import vhh_esmfold2_lib as vhh  # noqa: E402

import jax  # noqa: E402
import numpy as np  # noqa: E402


def _load_template(args) -> tuple[str, str]:
    if args.template_seq:
        return args.template_name or "template", args.template_seq.strip().upper()
    records = vhh.read_fasta(Path(args.template_fasta))
    if not records:
        raise SystemExit(f"no sequences in {args.template_fasta}")
    if args.template_name:
        for name, seq in records:
            if name == args.template_name:
                return name, seq
        raise SystemExit(f"{args.template_name} not in {args.template_fasta}")
    return records[0]


def _design_positions(seq: str, args, frameworks: list[dict]) -> tuple[str, list[int], list[int]]:
    if "X" in seq:
        cdr = [i for i, aa in enumerate(seq) if aa == "X"]
        fw_name = "masked_template"
    elif args.cdr_indices:
        cdr = vhh.parse_cdr_indices(args.cdr_indices, len(seq))
        fw_name = "user_cdr"
    else:
        fw_name, cdr = vhh.locate_cdrs_by_framework(seq, frameworks)
    vernier = vhh.vernier_positions(seq, cdr, args.vernier_flank)
    design = sorted(set(cdr) | set(vernier))
    if any(seq[i] == "C" for i in design):
        raise SystemExit("design set includes a cysteine; refusing to mutate the disulfide")
    return fw_name, cdr, design


def _propose(seq: str, cdr: list[int], design: list[int], pssm20: np.ndarray, top_k: int, max_doubles: int):
    """Point mutants of the input sequence, ranked by PSSM mass on the new amino acid."""
    pos_of = {int(p): i for i, p in enumerate(design)}
    cdr_set = set(cdr)
    singles = []
    best_sub = {}
    for pos in design:
        if seq[pos] == "X":
            continue
        row = pssm20[pos_of[pos]]
        order = np.argsort(-row)
        kept = 0
        for tok in order:
            aa = vhh.TOKENS[int(tok)]
            if aa == "C" or aa == seq[pos]:
                continue
            trial = list(seq)
            trial[pos] = aa
            mutant = "".join(trial)
            if mutant.count("C") != 2 or vhh.chem_liability_count(mutant) != 0:
                continue
            singles.append((float(row[int(tok)]), mutant, f"{pos+1}{aa}", 1))
            if pos not in best_sub:
                best_sub[pos] = aa
            kept += 1
            if kept >= top_k:
                break
    # Doubles: pair the top substitution at the most uncertain CDR sites.
    entropy_order = sorted(cdr, key=lambda p: -float(vhh._entropy(pssm20[pos_of[p]])))
    doubles = []
    sites = [p for p in entropy_order if p in best_sub and seq[p] != "X"]
    for i, p in enumerate(sites):
        for q in sites[i + 1 :]:
            trial = list(seq)
            trial[p] = best_sub[p]
            trial[q] = best_sub[q]
            mutant = "".join(trial)
            if mutant.count("C") != 2 or vhh.chem_liability_count(mutant) != 0:
                continue
            score = float(pssm20[pos_of[p], vhh.TOKENS.index(best_sub[p])]) + float(
                pssm20[pos_of[q], vhh.TOKENS.index(best_sub[q])]
            )
            doubles.append((score, mutant, f"{p+1}{best_sub[p]}+{q+1}{best_sub[q]}", 2))
            if len(doubles) >= max_doubles:
                break
        if len(doubles) >= max_doubles:
            break
    singles.sort(key=lambda item: item[0], reverse=True)
    doubles.sort(key=lambda item: item[0], reverse=True)
    return singles, doubles


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--template-fasta", default=None)
    ap.add_argument("--template-seq", default=None)
    ap.add_argument("--template-name", default=None)
    ap.add_argument("--cdr-indices", default=None, help="1-based inclusive ranges, e.g. 26-34,52-59,98-113")
    ap.add_argument("--vernier-flank", type=int, default=2)
    ap.add_argument("--target-json", required=True)
    ap.add_argument("--epitope-tag", required=True)
    ap.add_argument(
        "--frameworks-json",
        default=str(ROOT / "other_tracks" / "track02_tnfa" / "data" / "vhh_frameworks.json"),
    )
    ap.add_argument(
        "--known-fasta",
        default=str(ROOT / "other_tracks" / "track02_tnfa" / "literature" / "known_binders_novelty_db.fasta"),
    )
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--max-doubles", type=int, default=24)
    ap.add_argument("--max-scored", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--n-soft", type=int, default=40)
    ap.add_argument("--n-sharp", type=int, default=10)
    ap.add_argument("--loss-recycling", type=int, default=2)
    ap.add_argument("--score-recycling", type=int, default=1)
    ap.add_argument("--score-sampler-steps", type=int, default=8)
    ap.add_argument("--novelty-max", type=float, default=70.0)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-fasta", required=True)
    args = ap.parse_args()
    if not args.template_fasta and not args.template_seq:
        raise SystemExit("pass --template-fasta or --template-seq")

    t_wall = time.time()
    name, seq = _load_template(args)
    if any(aa not in vhh.TOKENS and aa != "X" for aa in seq):
        raise SystemExit("template contains a nonstandard amino acid")
    spec = vhh.load_target_spec(args.target_json)
    epi = vhh.epitope_indices(spec, args.epitope_tag)
    frameworks = json.loads(Path(args.frameworks_json).read_text())
    fw_name, cdr, design = _design_positions(seq, args, frameworks)
    parent = seq
    template_chars = list(seq)
    for pos in design:
        template_chars[pos] = "X"
    template = "".join(template_chars)
    design_arr = np.asarray(design, dtype=np.int32)
    known = vhh.read_fasta(Path(args.known_fasta)) if Path(args.known_fasta).is_file() else []
    if not known:
        raise SystemExit(f"known-binder database is empty: {args.known_fasta}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[redesign] {name} via {fw_name} L={len(seq)} cdr={len(cdr)} "
        f"vernier={len(design) - len(cdr)} epitope={args.epitope_tag} hotspots={len(epi)}",
        flush=True,
    )
    t_load = time.time()
    primary, secondary, esmc = vhh.load_folded_pair()
    print(f"[redesign] weights loaded in {time.time() - t_load:.1f}s", flush=True)
    pack, _ = vhh.add_esmc(primary, esmc).binder_features(len(template), vhh.target_chains(spec))
    loss = vhh.make_design_loss(
        primary,
        secondary,
        esmc,
        template,
        design_arr,
        epi,
        pack,
        recycling_steps=args.loss_recycling,
    )
    seed = int(args.seed_base) % (2**31 - 1)
    init = vhh.wt_biased_init(parent, design_arr, args.batch_size, seed)
    pssm19 = vhh.run_apgm(
        loss,
        batch_size=args.batch_size,
        n_pos=int(design_arr.size),
        n_soft=args.n_soft,
        n_sharp=args.n_sharp,
        seed=seed,
        init=init,
    )
    # Use the sharp distribution with the highest mode confidence.
    mode_conf = pssm19.max(axis=-1).mean(axis=-1)
    best_b = int(mode_conf.argmax())
    pssm20 = vhh.expand_pssm19(pssm19[best_b])
    decoded, edits = vhh.sequences_from_pssm(template, design_arr, pssm19[best_b : best_b + 1])[0]

    singles, doubles = _propose(parent, cdr, design, pssm20, args.top_k, args.max_doubles)
    candidates = [(1.0, decoded, f"pssm_decode_edits{edits}", 0)] + singles + doubles
    seen = set()
    kept = []
    for score, mutant, tag, n_mut in candidates:
        if mutant in seen:
            continue
        seen.add(mutant)
        if mutant.count("C") != 2 or vhh.chem_liability_count(mutant) != 0:
            continue
        nov = vhh.max_known_identity(mutant, known)
        if nov > args.novelty_max:
            continue
        kept.append((score, mutant, tag, n_mut, nov))
    kept.sort(key=lambda item: item[0], reverse=True)
    scored = kept[: args.max_scored]

    rows = []
    fasta_blocks = []
    for i, (score, mutant, tag, n_mut, nov) in enumerate(scored):
        t_score = time.time()
        iptm, plddt = vhh.score_binder(
            primary,
            esmc,
            pack,
            mutant,
            recycling_steps=args.score_recycling,
            sampler_steps=args.score_sampler_steps,
            key=jax.random.key(seed + 300 + i),
        )
        did = f"r1_{name}_{args.epitope_tag}_{i:02d}"
        rec = {
            "design_id": did,
            "parent": name,
            "framework_match": fw_name,
            "mutation": tag,
            "n_mutations": n_mut,
            "epitope_tag": args.epitope_tag,
            "length": len(mutant),
            "n_cys": mutant.count("C"),
            "chem_liabilities": vhh.chem_liability_count(mutant),
            "max_known_id_pct": nov,
            "pssm_score": round(float(score), 4),
            "design_iptm": round(iptm, 4),
            "design_plddt_binder": round(plddt, 2),
            "score_sec": round(time.time() - t_score, 1),
            "sequence": mutant,
        }
        rows.append(rec)
        fasta_blocks.append(f">{did}\n{mutant}\n")
        print(
            f"[+] {did} mut={tag} nmut={n_mut} cys={rec['n_cys']} chem={rec['chem_liabilities']} "
            f"nov={nov}% iptm={rec['design_iptm']} plddt={rec['design_plddt_binder']}",
            flush=True,
        )

    csv_path = out_dir / "candidates.csv"
    fields = list(rows[0].keys()) if rows else ["design_id"]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    Path(args.out_fasta).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_fasta).write_text("".join(fasta_blocks))
    summary = {
        "parent": name,
        "n_cdr": len(cdr),
        "n_design_positions": len(design),
        "n_singles_clean": len(singles),
        "n_doubles_clean": len(doubles),
        "n_passed_novelty": len(kept),
        "n_scored": len(rows),
        "novelty_max": args.novelty_max,
        "wall_sec": round(time.time() - t_wall, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[redesign] singles={len(singles)} doubles={len(doubles)} "
        f"novelty_pass={len(kept)} scored={len(rows)} wall={summary['wall_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
