#!/usr/bin/env python3
"""Orthogonal Chai-1 scoring of TL1A binders on the full 2RE9 trimer.

Interpreter: /root/autodl-tmp/changjiang/envs/chai1/bin/python (chai_lab 0.6.1).

Complex FASTA order is binder, then WT O95150 Leu72–Leu251 copies A, B and C
(180 aa each). Chain letters in the CIF follow that order, so crystal
alignment maps predicted chains B/C onto 2RE9 A/B and measures the binder
against crystal chain C and Asn133/Asn229 on all three protomers.

chai1_ipTM is the maximum binder–target entry of per_chain_pair_iptm
(chain 0 versus the WT copies). The raw complex ipTM is stored separately
because the native trimer interface would otherwise dominate it.
chai1_ipSAE is Dunbrack ipSAE on the Chai-1 PAE block between the binder
and the concatenated WT copies (binder is token block 0).

Defaults are one diffusion sample, three trunk recycles and 200 diffusion
steps. When --msa_dir contains a precomputed *.aligned.pqt (WT sequence
hash from target.a3m), it is passed as msa_directory. Binder chains with
no matching parquet stay single-sequence. Override the flags for a
five-sample production rescore.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
os.environ.setdefault("CHAI_DOWNLOADS_DIR", str(ROOT / "cache" / "chai1"))
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "0")
os.environ.setdefault("DISABLE_PANDERA_IMPORT_WARNING", "True")

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(TRACK / "scripts"))

import numpy as np

from ipsae_utils import compute_ipsae_from_pae
from tl1a_trimer_geometry import CHAIN_LEN, load_crystal, pose_vs_crystal

CSV_FIELDS = [
    "design_id",
    "origin",
    "sequence",
    "length",
    "target_mode",
    "n_target_chains",
    "complex_len",
    "status",
    "error",
    "elapsed_sec",
    "peak_vram_mib",
    "best_model_idx",
    "chai1_ipTM",
    "chai1_ipSAE",
    "chai1_ipSAE_b2t",
    "chai1_iptm_complex",
    "chai1_ptm",
    "chai1_aggregate_score",
    "chai1_plddt_binder",
    "chain_C_min_dist",
    "glycan_min_dist",
    "align_rmsd_AB",
    "mapped_chains",
    "chain_C_clash_n_2p2",
    "best_cif",
    "best_pdb",
]

_CUDA_KERNELS_CHECKED = False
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
            used = int(out.strip().splitlines()[0])
            _VRAM_PEAK = max(_VRAM_PEAK, used)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        _VRAM_STOP.wait(2.0)


def assert_cuda_kernels(device: str) -> None:
    global _CUDA_KERNELS_CHECKED
    if _CUDA_KERNELS_CHECKED or not str(device).startswith("cuda"):
        return
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(f"Chai-1 was asked to use {device}, but CUDA is not available (torch {torch.__version__}).")
    archs = [str(item) for item in torch.cuda.get_arch_list()]
    tokens: set[str] = set()
    for item in archs:
        lowered = item.lower()
        tokens.add(lowered)
        digits = "".join(ch for ch in lowered if ch.isdigit())
        if digits:
            tokens.add(digits)
    major, minor = torch.cuda.get_device_capability(0)
    needed = f"sm_{major}{minor}"
    needed_digits = f"{major}{minor}"
    supported = any(
        token == needed or token == needed_digits or token.startswith(needed) or token.startswith(needed_digits)
        for token in tokens
    )
    if not supported:
        listed = ", ".join(archs) or "(none)"
        raise RuntimeError(
            f"PyTorch {torch.__version__} has no CUDA kernel for {torch.cuda.get_device_name(0)} ({needed}). "
            f"This build supports: {listed}."
        )
    _CUDA_KERNELS_CHECKED = True
    print(
        f"[chai1] cuda kernels ok torch={torch.__version__} device={torch.cuda.get_device_name(0)} {needed}",
        flush=True,
    )


def read_fasta(path: Path) -> list[tuple[str, str, str]]:
    items: list[tuple[str, str, str]] = []
    header = None
    buf: list[str] = []

    def flush() -> None:
        if header is None:
            return
        token = header.split()[0]
        origin = ""
        for part in header.split()[1:]:
            if part.startswith("origin="):
                origin = part.split("=", 1)[1]
        items.append((token, "".join(buf).upper(), origin))

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            flush()
            header = line[1:]
            buf = []
        else:
            buf.append("".join(line.split()))
    flush()
    return items


def read_wt() -> str:
    fasta = TRACK / "data" / "pdbs" / "tl1a_official_wt.fasta"
    seq = "".join(ln.strip() for ln in fasta.read_text().splitlines() if ln.strip() and not ln.startswith(">"))
    if len(seq) != CHAIN_LEN or not seq.startswith("LKGQ"):
        raise RuntimeError(f"Official WT is not Leu72–Leu251: len={len(seq)}")
    return seq


def safe_name(design_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._+-]+", "_", design_id).strip("._")
    return (cleaned or "design")[:180]


def design_dir(out_dir: Path, design_id: str) -> Path:
    return out_dir / safe_name(design_id)


def resolve_msa_directory(msa_dir: str) -> Path | None:
    if not msa_dir:
        return None
    path = Path(msa_dir)
    if path.is_dir() and any(path.glob("*.aligned.pqt")):
        return path
    return None


def load_cached(out_dir: Path, design_id: str, sequence: str, mode: str, args: argparse.Namespace) -> dict | None:
    path = design_dir(out_dir, design_id) / "metrics.json"
    if not path.is_file():
        return None
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if rec.get("status") != "ok" or rec.get("design_id") != design_id or rec.get("sequence") != sequence:
        return None
    if rec.get("target_mode") != mode:
        return None
    if int(rec.get("num_trunk_recycles", -1)) != int(args.num_trunk_recycles):
        return None
    if int(rec.get("num_diffn_timesteps", -1)) != int(args.num_diffn_timesteps):
        return None
    if int(rec.get("num_diffn_samples", -1)) != int(args.num_diffn_samples):
        return None
    if bool(rec.get("used_msa")) != bool(getattr(args, "msa_directory", None)):
        return None
    return rec


def write_table(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})


def tensor_float(value) -> float:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "float"):
        value = value.float()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        array = np.asarray(value.numpy(), dtype=float)
        if array.size == 1:
            return float(array.reshape(-1)[0])
        return float(array.mean())
    return float(value)


def as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=float)


def binder_pair_iptm(value) -> float:
    """Max ipTM between chain 0 (binder) and every later chain."""
    array = as_numpy(value)
    while array.ndim > 2 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 2 and array.shape[0] == array.shape[1] and array.shape[0] >= 2:
        row = array[0, 1:]
        finite = row[np.isfinite(row)]
        if finite.size:
            return float(np.max(finite))
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return float("nan")
    return float(np.max(finite))


def npz_scalar(data, key: str) -> float:
    array = np.asarray(data[key], dtype=float)
    if array.size == 1:
        return float(array.reshape(-1)[0])
    return float(array.reshape(-1)[0])


def write_complex_fasta(path: Path, wt: str, binder: str, n_copies: int) -> None:
    lines = [">protein|name=binder", binder]
    for label in ("target_A", "target_B", "target_C")[:n_copies]:
        lines.append(f">protein|name={label}")
        lines.append(wt)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def patch_torch_load() -> None:
    import torch

    if getattr(torch.load, "_chai_weights_only_safe", False):
        return
    _torch_load = torch.load

    def _load_checkpoint(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _torch_load(*args, **kwargs)

    _load_checkpoint._chai_weights_only_safe = True
    torch.load = _load_checkpoint


def empty_row(design_id: str, origin: str, binder: str, mode: str, n_copies: int) -> dict:
    row = {key: "" for key in CSV_FIELDS}
    row.update(
        {
            "design_id": design_id,
            "origin": origin,
            "sequence": binder,
            "length": len(binder),
            "target_mode": mode,
            "n_target_chains": n_copies,
            "complex_len": len(binder) + n_copies * CHAIN_LEN,
            "status": "error",
        }
    )
    return row


def score_one(
    design_id: str,
    origin: str,
    binder: str,
    wt: str,
    out_dir: Path,
    args: argparse.Namespace,
    crystal,
) -> dict:
    import torch

    assert_cuda_kernels(args.device)
    patch_torch_load()
    n_copies = 3 if args.mode == "trimer" else 2
    target_len = n_copies * CHAIN_LEN
    folder = design_dir(out_dir, design_id)
    raw = folder / "raw"
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True, exist_ok=True)
    fasta_path = folder / "input.fasta"
    write_complex_fasta(fasta_path, wt, binder, n_copies)

    from chai_lab.chai1 import run_inference

    if str(args.device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    infer_kwargs = {
        "output_dir": raw,
        "use_esm_embeddings": True,
        "use_msa_server": False,
        "use_templates_server": False,
        "num_trunk_recycles": args.num_trunk_recycles,
        "num_diffn_timesteps": args.num_diffn_timesteps,
        "num_diffn_samples": args.num_diffn_samples,
        "num_trunk_samples": 1,
        "seed": args.seed,
        "device": args.device,
        "low_memory": True,
    }
    msa_directory = getattr(args, "msa_directory", None)
    if msa_directory is not None:
        infer_kwargs["msa_directory"] = msa_directory
    candidates = run_inference(fasta_path, **infer_kwargs)
    scores = []
    for ranking, cif_path in zip(candidates.ranking_data, candidates.cif_paths):
        scores.append((tensor_float(ranking.aggregate_score), cif_path, ranking))
    if not scores:
        raise RuntimeError("Chai-1 returned no models")
    best_idx = max(range(len(scores)), key=lambda i: scores[i][0])
    _agg, best_cif, best_rank = scores[best_idx]
    best_npz = raw / f"scores.model_idx_{best_idx}.npz"
    kept_cif = folder / "best_model.cif"
    kept_pdb = folder / "best_model.pdb"
    kept_npz = folder / "best_scores.npz"
    shutil.copy2(best_cif, kept_cif)
    if best_npz.is_file():
        shutil.copy2(best_npz, kept_npz)

    iptm_complex = tensor_float(best_rank.ptm_scores.interface_ptm)
    ptm = tensor_float(best_rank.ptm_scores.complex_ptm)
    aggregate = tensor_float(best_rank.aggregate_score)
    iptm_binder = float("nan")
    if best_npz.is_file():
        with np.load(best_npz) as data:
            iptm_complex = npz_scalar(data, "iptm")
            ptm = npz_scalar(data, "ptm")
            aggregate = npz_scalar(data, "aggregate_score")
            if "per_chain_pair_iptm" in data.files:
                iptm_binder = binder_pair_iptm(data["per_chain_pair_iptm"])
    if not np.isfinite(iptm_binder):
        iptm_binder = iptm_complex

    pae = as_numpy(candidates.pae[best_idx])
    while pae.ndim > 2 and pae.shape[0] == 1:
        pae = pae[0]
    expected = (len(binder) + target_len, len(binder) + target_len)
    if pae.shape != expected:
        raise RuntimeError(f"Chai-1 PAE shape {pae.shape} != residue complex {expected}")
    ipsae = compute_ipsae_from_pae(pae, target_len=target_len, binder_len=len(binder), target_first=False)
    np.savez_compressed(folder / "pae.npz", pae=pae.astype(np.float16))

    plddt_binder = None
    if candidates.plddt is not None:
        values = as_numpy(candidates.plddt[best_idx]).reshape(-1)
        if values.size >= len(binder):
            binder_vals = values[: len(binder)]
            if np.nanmax(binder_vals) <= 1.5:
                binder_vals = binder_vals * 100.0
            plddt_binder = float(np.mean(binder_vals))

    import gemmi

    structure = gemmi.read_structure(str(kept_cif))
    try:
        structure.write_pdb(str(kept_pdb))
    except Exception as exc:
        kept_pdb.write_text(f"PDB conversion failed: {exc}\n", encoding="utf-8")
    geo = pose_vs_crystal(structure, crystal)
    shutil.rmtree(raw, ignore_errors=True)

    elapsed = time.perf_counter() - t0
    torch_peak = 0
    if str(args.device).startswith("cuda"):
        torch_peak = int(torch.cuda.max_memory_allocated() / (1024 * 1024))
    row = empty_row(design_id, origin, binder, args.mode, n_copies)
    row.update(
        {
            "status": "ok",
            "error": "",
            "elapsed_sec": round(elapsed, 2),
            "peak_vram_mib": max(_VRAM_PEAK, torch_peak),
            "best_model_idx": best_idx,
            "chai1_ipTM": round(float(iptm_binder), 4),
            "chai1_ipSAE": round(float(ipsae["ipsae_max"]), 4),
            "chai1_ipSAE_b2t": round(float(ipsae["ipsae_binder_to_target"]), 4),
            "chai1_iptm_complex": round(float(iptm_complex), 4),
            "chai1_ptm": round(float(ptm), 4),
            "chai1_aggregate_score": round(float(aggregate), 4),
            "chai1_plddt_binder": "" if plddt_binder is None else round(plddt_binder, 2),
            "chain_C_min_dist": "" if geo["chain_C_min_dist"] is None else geo["chain_C_min_dist"],
            "glycan_min_dist": "" if geo["glycan_min_dist"] is None else geo["glycan_min_dist"],
            "align_rmsd_AB": "" if geo["align_rmsd_AB"] is None else geo["align_rmsd_AB"],
            "mapped_chains": geo.get("mapped_chains", ""),
            "chain_C_clash_n_2p2": geo["chain_C_clash_n_2p2"],
            "best_cif": str(kept_cif),
            "best_pdb": str(kept_pdb) if kept_pdb.is_file() else "",
            "num_trunk_recycles": args.num_trunk_recycles,
            "num_diffn_timesteps": args.num_diffn_timesteps,
            "num_diffn_samples": args.num_diffn_samples,
            "used_msa": bool(getattr(args, "msa_directory", None)),
        }
    )
    if geo["geometry_note"]:
        row["error"] = geo["geometry_note"]
    del candidates
    gc.collect()
    if str(args.device).startswith("cuda"):
        torch.cuda.empty_cache()
    return row


def recompute_geometry(out_dir: Path, out_csv: Path) -> None:
    """Rewrite chain-C / glycan columns using the contacted-pair alignment."""
    import gemmi

    crystal = load_crystal()
    rows = []
    metrics = sorted(out_dir.glob("*/metrics.json"))
    if not metrics:
        raise SystemExit(f"no metrics under {out_dir}")
    for path in metrics:
        rec = json.loads(path.read_text(encoding="utf-8"))
        cif = Path(str(rec.get("best_cif") or ""))
        if not cif.is_file():
            cif = path.parent / "best_model.cif"
        if rec.get("status") == "ok" and cif.is_file():
            geo = pose_vs_crystal(gemmi.read_structure(str(cif)), crystal)
            rec["chain_C_min_dist"] = "" if geo["chain_C_min_dist"] is None else geo["chain_C_min_dist"]
            rec["glycan_min_dist"] = "" if geo["glycan_min_dist"] is None else geo["glycan_min_dist"]
            rec["align_rmsd_AB"] = "" if geo["align_rmsd_AB"] is None else geo["align_rmsd_AB"]
            rec["mapped_chains"] = geo.get("mapped_chains", "")
            rec["chain_C_clash_n_2p2"] = geo["chain_C_clash_n_2p2"]
            if geo["geometry_note"]:
                rec["error"] = geo["geometry_note"]
            path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            print(
                f"[geom] {rec['design_id']} map={rec['mapped_chains']} rmsd={rec['align_rmsd_AB']} "
                f"chainC={rec['chain_C_min_dist']} glycan={rec['glycan_min_dist']}",
                flush=True,
            )
        rows.append(rec)
    write_table(out_csv, rows)
    print(f"[geom] wrote {len(rows)} rows {out_csv}", flush=True)


def is_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return "out of memory" in text or "cuda" in text and "memory" in text


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chai-1 full-trimer orthogonal scores for Track 5 TL1A binders.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--fasta", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--mode", choices=("trimer", "dimer"), default="trimer")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--msa_dir",
        default=str(TRACK / "data" / "pdbs" / "chai1_msa"),
        help="Directory of precomputed *.aligned.pqt MSAs. Used only when a parquet is present.",
    )
    parser.add_argument("--num_trunk_recycles", type=int, default=3, help="Trunk recycles.")
    parser.add_argument("--num_diffn_timesteps", type=int, default=200, help="Diffusion steps.")
    parser.add_argument("--num_diffn_samples", type=int, default=1, help="Diffusion samples.")
    parser.add_argument(
        "--recompute_geometry",
        action="store_true",
        help="Refresh chain C / glycan columns from saved CIFs. Does not run Chai-1.",
    )
    args = parser.parse_args()
    if args.recompute_geometry:
        recompute_geometry(Path(args.out_dir), Path(args.out_csv))
        return

    fasta = Path(args.fasta)
    out_dir = Path(args.out_dir)
    out_csv = Path(args.out_csv)
    if not fasta.is_file():
        raise SystemExit(f"fasta not found: {fasta}")
    candidates = read_fasta(fasta)
    if args.limit > 0:
        candidates = candidates[: args.limit]
    if not candidates:
        raise SystemExit(f"no sequences in {fasta}")
    wt = read_wt()
    crystal = load_crystal()
    out_dir.mkdir(parents=True, exist_ok=True)
    args.msa_directory = resolve_msa_directory(args.msa_dir)
    if args.msa_dir and args.msa_directory is None:
        print(f"[chai1] no aligned.pqt in {args.msa_dir}; msa_directory not passed", flush=True)
    n_copies = 3 if args.mode == "trimer" else 2
    config = {
        "mode": args.mode,
        "n_target_chains": n_copies,
        "wt_len": len(wt),
        "n_designs": len(candidates),
        "num_trunk_recycles": args.num_trunk_recycles,
        "num_diffn_timesteps": args.num_diffn_timesteps,
        "num_diffn_samples": args.num_diffn_samples,
        "seed": args.seed,
        "msa_directory": "" if args.msa_directory is None else str(args.msa_directory),
        "used_msa": args.msa_directory is not None,
        "chai1_ipTM_definition": "max per_chain_pair_iptm between binder chain 0 and each WT copy",
        "chai1_ipSAE_definition": "Dunbrack ipSAE max, binder tokens first, target = concatenated WT copies",
        "chain_C_min_dist": "heavy-atom min after mapping the binder-contacted WT pair onto 2RE9 A/B (lower RMSD orientation)",
        "glycan_min_dist": "heavy-atom min to Asn133 and Asn229 on crystal chains A, B and C",
    }
    (out_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(
        f"[chai1] mode={args.mode} designs={len(candidates)} "
        f"complex0={len(candidates[0][1]) + n_copies * CHAIN_LEN} aa "
        f"recycles={args.num_trunk_recycles} steps={args.num_diffn_timesteps} samples={args.num_diffn_samples} "
        f"msa={'yes' if args.msa_directory is not None else 'no'}",
        flush=True,
    )
    threading.Thread(target=_vram_loop, daemon=True).start()

    rows: list[dict] = []
    n_ok = 0
    n_err = 0
    n_cached = 0
    for index, (design_id, seq, origin) in enumerate(candidates, 1):
        cached = load_cached(out_dir, design_id, seq, args.mode, args)
        if cached is not None:
            rows.append(cached)
            n_cached += 1
            print(f"[chai1] ({index}/{len(candidates)}) cache {design_id}", flush=True)
            write_table(out_csv, rows)
            continue
        print(
            f"[chai1] ({index}/{len(candidates)}) start {design_id} L={len(seq)} "
            f"complex={len(seq) + n_copies * CHAIN_LEN} origin={origin or '-'}",
            flush=True,
        )
        t0 = time.perf_counter()
        try:
            rec = score_one(design_id, origin, seq, wt, out_dir, args, crystal)
            n_ok += 1
            print(
                f"[chai1] ({index}/{len(candidates)}) ok {design_id} "
                f"ipTM={rec['chai1_ipTM']} ipSAE={rec['chai1_ipSAE']} "
                f"chainC={rec['chain_C_min_dist']} glycan={rec['glycan_min_dist']} "
                f"vram={rec['peak_vram_mib']}MiB {rec['elapsed_sec']}s",
                flush=True,
            )
        except Exception as exc:
            traceback.print_exc()
            rec = empty_row(design_id, origin, seq, args.mode, n_copies)
            rec["error"] = f"{type(exc).__name__}: {exc}"
            rec["elapsed_sec"] = round(time.perf_counter() - t0, 2)
            rec["peak_vram_mib"] = _VRAM_PEAK
            n_err += 1
            print(f"[chai1] ({index}/{len(candidates)}) ERROR {design_id}: {rec['error']}", flush=True)
            (design_dir(out_dir, design_id)).mkdir(parents=True, exist_ok=True)
            if is_oom(exc) and n_ok == 0 and n_cached == 0:
                (design_dir(out_dir, design_id) / "metrics.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
                rows.append(rec)
                write_table(out_csv, rows)
                print("[chai1] OOM_ON_FIRST exit 42", flush=True)
                _VRAM_STOP.set()
                raise SystemExit(42)
        (design_dir(out_dir, design_id) / "metrics.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        rows.append(rec)
        write_table(out_csv, rows)

    _VRAM_STOP.set()
    print(
        f"[chai1] done n={len(rows)} cached={n_cached} new_ok={n_ok} error={n_err} "
        f"peak_vram_mib={_VRAM_PEAK} csv={out_csv}",
        flush=True,
    )


if __name__ == "__main__":
    main()
