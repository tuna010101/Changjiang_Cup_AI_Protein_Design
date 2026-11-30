#!/usr/bin/env python3
"""Score TL1A minibinder candidates against the full C3 homotrimer with Boltz-2.

Complex: 3 WT TL1A chains (Leu72-Leu251, 180 aa each, capped monomer MSA,
no crystal template for unbiased orthogonal validation) + 1 binder chain (no MSA).
Computes boltz2_ipsae_max, boltz2_iptm (from PAE logits), boltz2_plddt_binder,
and C3-invariant 2RE9 trimer / glycan clash geometry via tl1a_trimer_geometry.
"""

from __future__ import annotations

import argparse
import csv
import gc
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
CACHE_ROOT = ROOT / "cache" / "mosaic"
os.environ.setdefault("MOSAIC_CACHE_DIR", str(CACHE_ROOT))
os.environ.setdefault("HF_HOME", str(CACHE_ROOT / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.88")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", str(ROOT / "cache" / "jax_cache"))
(ROOT / "cache" / "jax_cache").mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(TRACK / "scripts"))

import jax
import numpy as np

from ipsae_utils import compute_ipsae_from_pae, compute_iptm_from_pae_logits


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


design = _load("tl1a_design", TRACK / "scripts" / "02_design_tl1a_mosaic.py")
geometry = _load("tl1a_geom_b2", TRACK / "scripts" / "tl1a_trimer_geometry.py")

CSV_FIELDS = [
    "design_id", "length", "status", "error", "elapsed_sec", "peak_vram_mib",
    "msa_keep", "boltz2_ipsae_max", "boltz2_ipsae_b2t", "boltz2_ipsae_t2b",
    "boltz2_iptm", "boltz2_pae_inter", "boltz2_pae_top50",
    "boltz2_plddt_target", "boltz2_plddt_binder",
    "chain_C_min_dist", "chain_C_clash_n_2p2", "glycan_min_dist",
    "align_rmsd_AB", "mapped_chains", "trimer_compatible", "cif_path",
]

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
        _VRAM_STOP.wait(2.0)


def read_fasta(path: Path) -> list[tuple[str, str]]:
    items, cur, buf = [], None, []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur is not None:
                items.append((cur, "".join(buf).upper()))
            cur = line[1:].split()[0]
            buf = []
        else:
            buf.append(line)
    if cur is not None:
        items.append((cur, "".join(buf).upper()))
    return items


def build_trimer_features(boltz2_module, wt: str, bseq: str, a3m: Path):
    yaml = "\n".join([
        "version: 1",
        "sequences:",
        f"  - protein:\n      id: [A]\n      sequence: {wt}\n      msa: {a3m}",
        f"  - protein:\n      id: [B]\n      sequence: {wt}\n      msa: {a3m}",
        f"  - protein:\n      id: [C]\n      sequence: {wt}\n      msa: {a3m}",
        f"  - protein:\n      id: [D]\n      sequence: {bseq}\n      msa: empty",
        "",
    ])
    return boltz2_module.load_features_and_structure_writer(yaml)


def write_csv(path: Path, order: list[str], done: dict[str, dict]) -> None:
    rows = [done[did] for did in order if did in done]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--msa_keep", type=int, default=256)
    ap.add_argument("--sampling_steps", type=int, default=200)
    ap.add_argument("--recycling_steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_csv = Path(args.out_csv).resolve()
    struct_dir = out_dir / "structures"
    json_dir = out_dir / "metrics"
    for d in (out_dir, struct_dir, json_dir):
        d.mkdir(parents=True, exist_ok=True)

    items = read_fasta(Path(args.fasta))
    if args.limit > 0:
        items = items[: args.limit]
    order = [did for did, _ in items]

    done: dict[str, dict] = {}
    for jf in json_dir.glob("*.json"):
        try:
            rec = json.loads(jf.read_text())
            if rec.get("status") == "ok" and rec.get("design_id"):
                done[rec["design_id"]] = rec
        except Exception:
            pass

    todo = [(did, seq) for did, seq in items if did not in done]
    print(f"[boltz2-trimer] total={len(items)} cached={len(done)} todo={len(todo)} msa_keep={args.msa_keep}", flush=True)
    if not todo:
        write_csv(out_csv, order, done)
        return

    import mosaic.models.boltz2 as boltz2_module
    from mosaic.models.boltz2 import Boltz2

    wt = design.read_wt_sequence()
    crystal = geometry.load_crystal()
    a3m = design.cap_monomer_a3m(
        TRACK / "data" / "pdbs" / "target.a3m",
        out_dir / f"target_msa{args.msa_keep}.a3m",
        max_seqs=args.msa_keep,
    )

    threading.Thread(target=_vram_loop, daemon=True).start()
    t_load = time.time()
    model = Boltz2()
    sampler = model.upstream_sampler(args.sampling_steps)
    key = jax.random.key(args.seed)
    target_len = 3 * len(wt)
    print(f"[boltz2-trimer] model loaded in {time.time() - t_load:.1f}s (target_len={target_len})", flush=True)

    todo.sort(key=lambda x: (len(x[1]), x[0]))
    for idx, (did, bseq) in enumerate(todo, start=1):
        ts = time.time()
        b_len = len(bseq)
        try:
            features, writer = build_trimer_features(boltz2_module, wt, bseq, a3m)
            pred = model.predict(
                features=features,
                writer=writer,
                recycling_steps=args.recycling_steps,
                sampler=sampler,
                key=key,
            )
            pae = np.asarray(pred.pae, dtype=np.float64)
            plddt = np.asarray(pred.plddt, dtype=np.float64)
            if plddt.max() <= 1.5:
                plddt = plddt * 100.0
            if getattr(pred.model_output, "pae_logits", None) is not None:
                iptm = compute_iptm_from_pae_logits(
                    np.asarray(pred.model_output.pae_logits),
                    np.asarray(pred.model_output.pae_bins),
                    target_len=target_len,
                    binder_len=b_len,
                    target_first=True,
                )
            else:
                iptm = float(np.asarray(pred.iptm))
            ipsae = compute_ipsae_from_pae(pae, target_len=target_len, binder_len=b_len, target_first=True)
            geo = geometry.pose_vs_crystal(pred.st, crystal, chain_c_cut=2.5, glycan_cut=3.0)
            cif_path = struct_dir / f"{did}.cif"
            pred.st.make_mmcif_document().write_file(str(cif_path))
            rec = {
                "design_id": did,
                "length": b_len,
                "status": "ok",
                "error": "",
                "elapsed_sec": round(time.time() - ts, 2),
                "peak_vram_mib": _VRAM_PEAK,
                "msa_keep": args.msa_keep,
                "boltz2_ipsae_max": round(ipsae["ipsae_max"], 4),
                "boltz2_ipsae_b2t": round(ipsae["ipsae_binder_to_target"], 4),
                "boltz2_ipsae_t2b": round(ipsae["ipsae_target_to_binder"], 4),
                "boltz2_iptm": round(iptm, 4),
                "boltz2_pae_inter": round(ipsae["pae_interaction"], 3),
                "boltz2_pae_top50": round(ipsae["pae_interface_top50"], 3),
                "boltz2_plddt_target": round(float(plddt[:target_len].mean()), 2),
                "boltz2_plddt_binder": round(float(plddt[target_len:].mean()), 2),
                "chain_C_min_dist": geo["chain_C_min_dist"],
                "chain_C_clash_n_2p2": geo["chain_C_clash_n_2p2"],
                "glycan_min_dist": geo["glycan_min_dist"],
                "align_rmsd_AB": geo["align_rmsd_AB"],
                "mapped_chains": geo["mapped_chains"],
                "trimer_compatible": geo["trimer_compatible"],
                "cif_path": str(cif_path.relative_to(TRACK)),
            }
            del features, writer, pred
            gc.collect()
        except Exception as exc:
            rec = {
                "design_id": did,
                "length": b_len,
                "status": "error",
                "error": f"{exc.__class__.__name__}: {exc}",
                "elapsed_sec": round(time.time() - ts, 2),
                "peak_vram_mib": _VRAM_PEAK,
                "msa_keep": args.msa_keep,
            }
        (json_dir / f"{did}.json").write_text(json.dumps(rec, indent=2))
        done[did] = rec
        write_csv(out_csv, order, done)
        if rec["status"] == "ok":
            print(
                f"[boltz2-trimer] ({idx}/{len(todo)}) {did} L={b_len} | "
                f"ipSAE={rec['boltz2_ipsae_max']:.4f} ipTM={rec['boltz2_iptm']:.4f} "
                f"pLDDT_b={rec['boltz2_plddt_binder']:.1f} rmsd={rec['align_rmsd_AB']} "
                f"cC={rec['chain_C_min_dist']} gly={rec['glycan_min_dist']} "
                f"vram={rec['peak_vram_mib']}M {rec['elapsed_sec']:.1f}s",
                flush=True,
            )
        else:
            print(f"[boltz2-trimer] ({idx}/{len(todo)}) {did} ERROR: {rec['error']}", flush=True)

    _VRAM_STOP.set()
    jax.clear_caches()
    print(f"[boltz2-trimer] DONE rows={len(done)} csv={out_csv}", flush=True)


if __name__ == "__main__":
    main()
