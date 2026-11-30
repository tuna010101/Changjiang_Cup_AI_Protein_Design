#!/usr/bin/env python3
"""Direct ESMFold2-Experimental-Fast VHH CDR design against a JSON target spec.

Run with ``tools/mosaic/.venv/bin/python``. One batch of soft-then-sharp
simplex steps is launched per framework. CDR cysteines are banned in the
19-letter simplex and again at decode time; chemical liabilities that touch
a CDR, including junctions, are scrubbed until the count is zero.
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

import vhh_esmfold2_lib as vhh  # noqa: E402  env is configured on import

import jax  # noqa: E402


def _parse_cdr3_lens(spec: str | None, n: int) -> list[int | None]:
    if not spec:
        return [None] * n
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if len(parts) == 1:
        return [int(parts[0])] * n
    if len(parts) != n:
        raise SystemExit(f"--cdr3-lens has {len(parts)} values for {n} frameworks")
    return [int(p) for p in parts]


def _select_frameworks(frameworks: list[dict], names: str) -> list[dict]:
    if not names or names.strip().lower() == "all":
        return frameworks
    wanted = [n.strip() for n in names.split(",") if n.strip()]
    by_name = {fw["name"]: fw for fw in frameworks}
    missing = [n for n in wanted if n not in by_name]
    if missing:
        raise SystemExit(f"unknown framework names: {missing}")
    return [by_name[n] for n in wanted]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target-json", required=True)
    ap.add_argument(
        "--frameworks-json",
        default=str(ROOT / "other_tracks" / "track02_tnfa" / "data" / "vhh_frameworks.json"),
    )
    ap.add_argument("--framework-names", default="all")
    ap.add_argument("--epitope-tag", required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--n-soft", type=int, default=100)
    ap.add_argument("--n-sharp", type=int, default=20)
    ap.add_argument("--cdr3-lens", default=None, help="One length, or a comma list aligned with --framework-names")
    ap.add_argument("--loss-recycling", type=int, default=2)
    ap.add_argument("--score-recycling", type=int, default=1)
    ap.add_argument("--score-sampler-steps", type=int, default=8)
    ap.add_argument(
        "--verify-mode",
        choices=("design", "target_only"),
        default="design",
        help="design: iPTM on the refresh binder pack. target_only: one native repredict.",
    )
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--out-fasta", required=True)
    ap.add_argument("--use-full", action="store_true", help="Use full biohub/ESMFold2 (with MSA encoder) instead of Experimental-Fast.")
    ap.add_argument("--target-msa", default=None, help="Optional local .a3m MSA for target chain 0 (implies --use-full).")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        vhh.run_cpu_self_tests()
        return

    use_full = bool(args.use_full or args.target_msa)
    use_msa = bool(args.target_msa)
    t_wall = time.time()
    spec = vhh.load_target_spec(args.target_json)
    if args.target_msa:
        import hashlib
        from mosaic.cache import cache_dir
        msa_cache = cache_dir() / "msa"
        msa_cache.mkdir(parents=True, exist_ok=True)
        seq0 = spec["chains"][0]["sequence"]
        h = hashlib.sha256(seq0.encode("utf-8")).hexdigest()[:16]
        dst = msa_cache / f"{h}.a3m"
        dst.write_text(Path(args.target_msa).read_text())
        print(f"[esmfold2-vhh] seeded target MSA cache {dst} from {args.target_msa}", flush=True)
    epi = vhh.epitope_indices(spec, args.epitope_tag)
    frameworks = _select_frameworks(json.loads(Path(args.frameworks_json).read_text()), args.framework_names)
    cdr3_lens = _parse_cdr3_lens(args.cdr3_lens, len(frameworks))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = Path(args.out_fasta)
    fasta_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[esmfold2-vhh] target={spec['target_name']} epitope={args.epitope_tag} "
        f"hotspots={len(epi)} frameworks={len(frameworks)} batch={args.batch_size} "
        f"soft={args.n_soft} sharp={args.n_sharp} verify={args.verify_mode} full={use_full} msa={use_msa}",
        flush=True,
    )
    t_load = time.time()
    primary, secondary, esmc = vhh.load_folded_pair(use_full=use_full)
    print(f"[esmfold2-vhh] weights loaded in {time.time() - t_load:.1f}s", flush=True)

    rows = []
    fasta_blocks = []
    for fi, (fw, cdr3_len) in enumerate(zip(frameworks, cdr3_lens)):
        template, design = vhh.build_template(fw, cdr3_len)
        seed = (int(args.seed_base) + 10007 * fi) % (2**31 - 1)
        t_fw = time.time()
        pack, _ = vhh.add_esmc(primary, esmc).binder_features(len(template), vhh.target_chains(spec, use_msa=use_msa))
        loss = vhh.make_design_loss(
            primary,
            secondary,
            esmc,
            template,
            design,
            epi,
            pack,
            recycling_steps=args.loss_recycling,
        )
        init = vhh.gumbel_init(args.batch_size, int(design.size), seed)
        print(
            f"[esmfold2-vhh] {fw['name']} L={len(template)} cdr={int(design.size)} seed={seed}",
            flush=True,
        )
        pssm19 = vhh.run_apgm(
            loss,
            batch_size=args.batch_size,
            n_pos=int(design.size),
            n_soft=args.n_soft,
            n_sharp=args.n_sharp,
            seed=seed,
            init=init,
        )
        designed = vhh.sequences_from_pssm(template, design, pssm19)
        for bi, (seq, edits) in enumerate(designed):
            if len(seq) != len(template):
                raise RuntimeError(f"{fw['name']} batch {bi} length {len(seq)} != {len(template)}")
            n_cys = seq.count("C")
            chem = vhh.chem_liability_count(seq)
            t_score = time.time()
            if args.verify_mode == "design":
                iptm, plddt = vhh.score_binder(
                    primary,
                    esmc,
                    pack,
                    seq,
                    recycling_steps=args.score_recycling,
                    sampler_steps=args.score_sampler_steps,
                    key=jax.random.key(seed + 100 + bi),
                )
            else:
                iptm, plddt = vhh.score_native(
                    primary,
                    esmc,
                    spec,
                    seq,
                    recycling_steps=args.score_recycling,
                    sampler_steps=args.score_sampler_steps,
                    key=jax.random.key(seed + 100 + bi),
                )
            did = f"ef2_{fw['name']}_{args.epitope_tag}_s{seed}_b{bi}"
            rec = {
                "design_id": did,
                "framework": fw["name"],
                "epitope_tag": args.epitope_tag,
                "target_name": spec["target_name"],
                "length": len(seq),
                "n_cys": n_cys,
                "chem_liabilities": chem,
                "n_scrub_edits": edits,
                "design_iptm": round(iptm, 4),
                "design_plddt_binder": round(plddt, 2),
                "seed": seed,
                "batch_index": bi,
                "elapsed_sec": round(time.time() - t_fw, 1),
                "score_sec": round(time.time() - t_score, 1),
                "score_recycling": args.score_recycling,
                "score_sampler_steps": args.score_sampler_steps,
                "verify_mode": args.verify_mode,
                "n_epitope": int(len(epi)),
                "sequence": seq,
            }
            rows.append(rec)
            fasta_blocks.append(f">{did}\n{seq}\n")
            print(
                f"[+] {did} L={len(seq)} cys={n_cys} chem={chem} scrub={edits} "
                f"iptm={rec['design_iptm']} plddt={rec['design_plddt_binder']} "
                f"score={rec['score_sec']}s",
                flush=True,
            )

    csv_path = out_dir / "candidates.csv"
    fields = list(rows[0].keys()) if rows else ["design_id"]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    fasta_path.write_text("".join(fasta_blocks))
    n_ok = sum(r["n_cys"] == 2 and r["chem_liabilities"] == 0 for r in rows)
    summary = {
        "n_designs": len(rows),
        "n_cys2_chem0": n_ok,
        "iptm_mean": round(sum(r["design_iptm"] for r in rows) / max(len(rows), 1), 4),
        "iptm_min": round(min((r["design_iptm"] for r in rows), default=0.0), 4),
        "iptm_max": round(max((r["design_iptm"] for r in rows), default=0.0), 4),
        "wall_sec": round(time.time() - t_wall, 1),
        "csv": str(csv_path),
        "fasta": str(fasta_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"[esmfold2-vhh] wrote {len(rows)} designs, cys2+chem0={n_ok}, "
        f"iptm mean/min/max={summary['iptm_mean']}/{summary['iptm_min']}/{summary['iptm_max']} "
        f"wall={summary['wall_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
