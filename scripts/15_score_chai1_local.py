#!/usr/bin/env python3
"""Score IL-7Rα binder complexes with the local Chai-1 install.

Interpreter: /root/autodl-tmp/changjiang/envs/chai1/bin/python (chai_lab==0.6.1).

The 2026-11-24 smoke test died in the traced ESM-2 forward
(``torch.eq`` inside ``traced_sdpa_esm2_t36_3B_UR50D_fp16.pt``) with
``CUDA error: no kernel image is available for execution on the device``.
That install was torch 2.6.0+cu126, whose kernels stop at sm_90. This
machine is an RTX 5090 (sm_120). The ESM file and ``conformers_v1.apkl``
were already in ``CHAI_DOWNLOADS_DIR``; the failure is not a download,
cache permission, or ``torch.load`` error. Trunk and diffusion are the
same CUDA build, so forcing ESM onto CPU would still fail. chai_lab 0.6.1
metadata pins ``torch<2.7``, which cannot contain sm_120. The env is
therefore on torch 2.7.1+cu128. ``assert_cuda_kernels`` refuses to score
on a CUDA device this wheel cannot execute.

The installed signature of chai_lab.chai1.run_inference is:

    run_inference(
        fasta_file: Path,
        *,
        output_dir: Path,
        use_esm_embeddings: bool = True,
        use_msa_server: bool = False,
        msa_server_url: str = "https://api.colabfold.com",
        msa_directory: Path | None = None,
        constraint_path: Path | None = None,
        use_templates_server: bool = False,
        template_hits_path: Path | None = None,
        recycle_msa_subsample: int = 0,
        num_trunk_recycles: int = 3,
        num_diffn_timesteps: int = 200,
        num_diffn_samples: int = 5,
        num_trunk_samples: int = 1,
        seed: int | None = None,
        device: str | None = None,
        low_memory: bool = True,
    ) -> StructureCandidates

Each diffusion sample writes pred.model_idx_{i}.cif and scores.model_idx_{i}.npz.
The npz keys from chai_lab.ranking.rank.get_scores are aggregate_score, ptm,
iptm, per_chain_ptm, per_chain_pair_iptm, has_inter_chain_clashes, and
chain_chain_clashes. This module does not import chai_lab or torch until a
scoring run starts, so --help stays on CPU and does not touch CUDA.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
os.environ.setdefault("CHAI_DOWNLOADS_DIR", str(ROOT / "cache" / "chai1"))
os.environ.setdefault("HF_HOME", str(ROOT / "cache" / "huggingface"))

TARGET_FASTA = ROOT / "data" / "target" / "IL7Ra_21_239.fasta"
TARGET_LEN = 219
CSV_FIELDS = [
    "design_id",
    "sequence",
    "length",
    "status",
    "error",
    "elapsed_sec",
    "best_model_idx",
    "chai1_iptm",
    "chai1_ptm",
    "chai1_aggregate_score",
    "chai1_per_chain_iptm",
    "chai1_plddt_binder",
    "chai1_n_epitope_contacts",
    "chai1_min_glycan_dist",
    "best_cif",
    "best_npz",
]


_CUDA_KERNELS_CHECKED = False


def assert_cuda_kernels(device: str) -> None:
    """Refuse CUDA scoring when this PyTorch build has no kernel for the GPU.

    Called only once a design actually needs a forward pass, so ``--help``
    and fully cached resumes never initialize CUDA.
    """
    global _CUDA_KERNELS_CHECKED
    if _CUDA_KERNELS_CHECKED or not str(device).startswith("cuda"):
        return
    import torch

    version = torch.__version__
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"Chai-1 was asked to use {device}, but CUDA is not available "
            f"(torch {version})."
        )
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
        token == needed
        or token == needed_digits
        or token.startswith(needed)
        or token.startswith(needed_digits)
        for token in tokens
    )
    if not supported:
        name = torch.cuda.get_device_name(0)
        listed = ", ".join(archs) or "(none)"
        raise RuntimeError(
            f"PyTorch {version} has no CUDA kernel for {name} ({needed}). "
            f"This build supports: {listed}. RTX 5090 / sm_120 needs "
            "torch>=2.7+cu128; torch 2.6.0+cu126 stops at sm_90, which is "
            "why the traced ESM-2 forward raised "
            "'no kernel image is available for execution on the device'."
        )
    _CUDA_KERNELS_CHECKED = True
    print(
        f"[chai1] cuda kernels ok torch={version} device={torch.cuda.get_device_name(0)} {needed}",
        flush=True,
    )


def read_fasta(path: Path) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    name = None
    buf: list[str] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                items.append((name, "".join(buf).upper()))
            name = line[1:].split()[0]
            buf = []
        else:
            buf.append("".join(line.split()))
    if name is not None:
        items.append((name, "".join(buf).upper()))
    return items


def read_target() -> str:
    records = read_fasta(TARGET_FASTA)
    if not records:
        raise RuntimeError(f"missing target fasta: {TARGET_FASTA}")
    seq = records[0][1]
    if len(seq) != TARGET_LEN:
        raise RuntimeError(f"WT IL-7Rα length is {len(seq)}, expected {TARGET_LEN}")
    return seq


def safe_name(design_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._+-]+", "_", design_id).strip("._")
    return (cleaned or "design")[:180]


def design_dir(out_dir: Path, design_id: str) -> Path:
    return out_dir / safe_name(design_id)


def load_cached(out_dir: Path, design_id: str) -> dict | None:
    path = design_dir(out_dir, design_id) / "metrics.json"
    if not path.is_file():
        return None
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if rec.get("status") == "ok" and rec.get("design_id") == design_id:
        return rec
    return None


def write_metrics(out_dir: Path, rec: dict) -> None:
    folder = design_dir(out_dir, rec["design_id"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")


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
        import numpy as np
        array = np.asarray(value.numpy(), dtype=float)
        if array.size == 1:
            return float(array.reshape(-1)[0])
        return float(array.mean())
    return float(value)


def pair_iptm(value) -> float:
    import numpy as np
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    array = np.asarray(value, dtype=float)
    if array.ndim == 0 or array.size == 1:
        return float(array.reshape(-1)[0])
    if array.ndim >= 2 and array.shape[-1] >= 2 and array.shape[-2] >= 2:
        return float(array[..., 0, 1])
    off = array.copy()
    if off.ndim == 2 and off.shape[0] == off.shape[1]:
        np.fill_diagonal(off, np.nan)
        finite = off[np.isfinite(off)]
        if finite.size:
            return float(np.nanmax(finite))
    return float(np.nanmax(array))


def npz_scalar(data, key: str) -> float:
    import numpy as np
    array = np.asarray(data[key], dtype=float)
    if array.ndim >= 2 and array.shape[-1] >= 2 and array.shape[-2] >= 2 and key == "per_chain_pair_iptm":
        return float(array[..., 0, 1])
    if array.size == 1:
        return float(array.reshape(-1)[0])
    return float(array.reshape(-1)[0])


def ca_geometry(cif_path: Path, target_len: int, binder_len: int) -> tuple[float | None, int | None, float | None]:
    """Return binder CA pLDDT mean, epitope contacts, and min glycan CA distance."""
    import numpy as np
    sys.path.insert(0, str(ROOT / "scripts"))
    from ipsae_utils import compute_interface_geometry

    chains: dict[str, list[tuple[int, float, float, float, float]]] = {}
    try:
        import gemmi
        structure = gemmi.read_structure(str(cif_path))
        model = structure[0]
        for chain in model:
            atoms = []
            for residue in chain:
                ca = None
                for atom in residue:
                    if atom.name.strip() == "CA":
                        ca = atom
                        break
                if ca is None:
                    continue
                atoms.append((int(residue.seqid.num), float(ca.pos.x), float(ca.pos.y), float(ca.pos.z), float(ca.b_iso)))
            if atoms:
                chains[chain.name] = atoms
    except Exception:
        chains = _cif_ca_stdlib(cif_path)
    if len(chains) < 2:
        return None, None, None
    ordered = list(chains.values())
    target = None
    binder = None
    for atoms in ordered:
        if len(atoms) == target_len and target is None:
            target = atoms
        elif len(atoms) == binder_len and binder is None:
            binder = atoms
    if target is None or binder is None:
        target, binder = ordered[0], ordered[1]
    if len(target) != target_len or len(binder) != binder_len:
        return None, None, None
    target_ca = np.asarray([[x, y, z] for _i, x, y, z, _b in target], dtype=float)
    binder_ca = np.asarray([[x, y, z] for _i, x, y, z, _b in binder], dtype=float)
    plddt = float(np.mean([b for *_rest, b in binder]))
    geom = compute_interface_geometry(target_ca, binder_ca)
    return plddt, int(geom["n_il7_epitope_contacts"]), float(geom["min_glycan_ca_dist"])


def _cif_ca_stdlib(cif_path: Path) -> dict[str, list[tuple[int, float, float, float, float]]]:
    lines = cif_path.read_text(encoding="utf-8", errors="replace").splitlines()
    chains: dict[str, list[tuple[int, float, float, float, float]]] = {}
    i = 0
    while i < len(lines):
        if lines[i].strip() != "loop_":
            i += 1
            continue
        i += 1
        cols: list[str] = []
        while i < len(lines) and lines[i].strip().startswith("_"):
            cols.append(lines[i].strip().split()[0])
            i += 1
        if "_atom_site.Cartn_x" not in cols:
            while i < len(lines) and lines[i].strip() not in {"#", "loop_"} and not lines[i].startswith("data_"):
                i += 1
            continue
        index = {name: n for n, name in enumerate(cols)}
        atom_i = index.get("_atom_site.label_atom_id", index.get("_atom_site.auth_atom_id"))
        chain_i = index.get("_atom_site.label_asym_id", index.get("_atom_site.auth_asym_id"))
        seq_i = index.get("_atom_site.label_seq_id", index.get("_atom_site.auth_seq_id"))
        x_i = index["_atom_site.Cartn_x"]
        y_i = index["_atom_site.Cartn_y"]
        z_i = index["_atom_site.Cartn_z"]
        b_i = index.get("_atom_site.B_iso_or_equiv")
        while i < len(lines):
            text = lines[i].strip()
            if not text or text in {"#", "loop_"} or text.startswith("data_") or text.startswith("_"):
                break
            parts = text.split()
            i += 1
            if atom_i is None or chain_i is None or seq_i is None:
                continue
            if max(atom_i, chain_i, seq_i, x_i, y_i, z_i) >= len(parts):
                continue
            if parts[atom_i].strip('"') != "CA":
                continue
            try:
                seq = int(float(parts[seq_i]))
                bval = float(parts[b_i]) if b_i is not None and b_i < len(parts) and parts[b_i] not in {".", "?"} else float("nan")
                item = (seq, float(parts[x_i]), float(parts[y_i]), float(parts[z_i]), bval)
            except ValueError:
                continue
            chains.setdefault(parts[chain_i], []).append(item)
        continue
    return chains


def write_complex_fasta(path: Path, target_seq: str, binder_seq: str) -> None:
    path.write_text(
        ">protein|name=target\n"
        f"{target_seq}\n"
        ">protein|name=binder\n"
        f"{binder_seq}\n",
        encoding="utf-8",
    )


def score_one(
    design_id: str,
    binder_seq: str,
    target_seq: str,
    out_dir: Path,
    args: argparse.Namespace,
) -> dict:
    assert_cuda_kernels(args.device)
    folder = design_dir(out_dir, design_id)
    raw = folder / "raw"
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True, exist_ok=True)
    fasta_path = folder / "input.fasta"
    write_complex_fasta(fasta_path, target_seq, binder_seq)

    import numpy as np
    import torch

    # torch>=2.6 defaults torch.load(..., weights_only=True). chai_lab 0.6.1
    # loads its weights through torch.jit.load, which does not take weights_only,
    # but any internal torch.load of a full pickle must still opt out explicitly.
    if not getattr(torch.load, "_chai_weights_only_safe", False):
        _torch_load = torch.load

        def _load_checkpoint(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _torch_load(*args, **kwargs)

        _load_checkpoint._chai_weights_only_safe = True
        torch.load = _load_checkpoint

    from chai_lab.chai1 import run_inference

    t0 = time.perf_counter()
    candidates = run_inference(
        fasta_path,
        output_dir=raw,
        use_esm_embeddings=True,
        use_msa_server=False,
        use_templates_server=False,
        num_trunk_recycles=args.num_trunk_recycles,
        num_diffn_timesteps=args.num_diffn_timesteps,
        num_diffn_samples=args.num_diffn_samples,
        num_trunk_samples=1,
        seed=args.seed,
        device=args.device,
        low_memory=True,
    )
    scores = []
    for ranking, cif_path in zip(candidates.ranking_data, candidates.cif_paths):
        scores.append((tensor_float(ranking.aggregate_score), cif_path, ranking))
    if not scores:
        raise RuntimeError("Chai-1 returned no models")
    best_idx = max(range(len(scores)), key=lambda i: scores[i][0])
    _agg, best_cif, best_rank = scores[best_idx]
    best_npz = raw / f"scores.model_idx_{best_idx}.npz"
    kept_cif = folder / "best_model.cif"
    kept_npz = folder / "best_scores.npz"
    shutil.copy2(best_cif, kept_cif)
    if best_npz.is_file():
        shutil.copy2(best_npz, kept_npz)

    iptm = tensor_float(best_rank.ptm_scores.interface_ptm)
    ptm = tensor_float(best_rank.ptm_scores.complex_ptm)
    aggregate = tensor_float(best_rank.aggregate_score)
    per_chain = pair_iptm(best_rank.ptm_scores.per_chain_pair_iptm)
    if best_npz.is_file():
        with np.load(best_npz) as data:
            iptm = npz_scalar(data, "iptm")
            ptm = npz_scalar(data, "ptm")
            aggregate = npz_scalar(data, "aggregate_score")
            if "per_chain_pair_iptm" in data.files:
                per_chain = npz_scalar(data, "per_chain_pair_iptm")

    plddt_binder = None
    if candidates.plddt is not None:
        column = candidates.plddt[best_idx]
        if hasattr(column, "detach"):
            column = column.detach().float().cpu().numpy()
        values = np.asarray(column, dtype=float).reshape(-1)
        if values.size >= TARGET_LEN + len(binder_seq):
            binder_vals = values[TARGET_LEN: TARGET_LEN + len(binder_seq)]
            if np.nanmax(binder_vals) <= 1.5:
                binder_vals = binder_vals * 100.0
            plddt_binder = float(np.mean(binder_vals))

    cif_plddt, n_epitope, min_glycan = ca_geometry(kept_cif, TARGET_LEN, len(binder_seq))
    if cif_plddt is not None and np.isfinite(cif_plddt):
        plddt_binder = cif_plddt
    elapsed = time.perf_counter() - t0
    return {
        "design_id": design_id,
        "sequence": binder_seq,
        "length": len(binder_seq),
        "status": "ok",
        "error": "",
        "elapsed_sec": round(elapsed, 2),
        "best_model_idx": best_idx,
        "chai1_iptm": round(iptm, 4),
        "chai1_ptm": round(ptm, 4),
        "chai1_aggregate_score": round(aggregate, 4),
        "chai1_per_chain_iptm": round(per_chain, 4),
        "chai1_plddt_binder": "" if plddt_binder is None else round(plddt_binder, 2),
        "chai1_n_epitope_contacts": "" if n_epitope is None else n_epitope,
        "chai1_min_glycan_dist": "" if min_glycan is None else round(min_glycan, 2),
        "best_cif": str(kept_cif),
        "best_npz": str(kept_npz if kept_npz.is_file() else best_npz),
    }


def failure(design_id: str, binder_seq: str, elapsed: float, exc: BaseException) -> dict:
    return {
        "design_id": design_id,
        "sequence": binder_seq,
        "length": len(binder_seq),
        "status": "error",
        "error": f"{type(exc).__name__}: {exc}",
        "elapsed_sec": round(elapsed, 2),
        "best_model_idx": "",
        "chai1_iptm": "",
        "chai1_ptm": "",
        "chai1_aggregate_score": "",
        "chai1_per_chain_iptm": "",
        "chai1_plddt_binder": "",
        "chai1_n_epitope_contacts": "",
        "chai1_min_glycan_dist": "",
        "best_cif": "",
        "best_npz": "",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local Chai-1 complex scoring for WT IL-7Rα (219 aa) plus a designed binder. "
        "Successful design ids are cached under --out_dir and skipped on resume."
    )
    parser.add_argument("--fasta", required=True, help="Binder FASTA. The first token of each header is the design id.")
    parser.add_argument("--out_dir", required=True, help="Per-design Chai-1 outputs and metrics cache.")
    parser.add_argument("--out_csv", required=True, help="Summary CSV rewritten after every design.")
    parser.add_argument("--limit", type=int, default=0, help="Score only the first N designs. 0 means all.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_trunk_recycles", type=int, default=3)
    parser.add_argument("--num_diffn_timesteps", type=int, default=200)
    parser.add_argument("--num_diffn_samples", type=int, default=5)
    args = parser.parse_args()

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
    target_seq = read_target()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    n_cached = 0
    n_ok = 0
    n_err = 0
    for index, (design_id, seq) in enumerate(candidates, 1):
        cached = load_cached(out_dir, design_id)
        if cached is not None and cached.get("sequence") in {seq, None, ""}:
            cached["sequence"] = seq
            rows.append(cached)
            n_cached += 1
            print(f"[chai1] ({index}/{len(candidates)}) cache {design_id}", flush=True)
            write_table(out_csv, rows)
            continue
        print(
            f"[chai1] ({index}/{len(candidates)}) start {design_id} L={len(seq)} "
            f"recycles={args.num_trunk_recycles} steps={args.num_diffn_timesteps} "
            f"samples={args.num_diffn_samples} device={args.device}",
            flush=True,
        )
        t0 = time.perf_counter()
        try:
            rec = score_one(design_id, seq, target_seq, out_dir, args)
            n_ok += 1
            print(
                f"[chai1] ({index}/{len(candidates)}) ok {design_id} "
                f"iptm={rec['chai1_iptm']} ptm={rec['chai1_ptm']} "
                f"agg={rec['chai1_aggregate_score']} {rec['elapsed_sec']}s",
                flush=True,
            )
        except Exception as exc:
            traceback.print_exc()
            rec = failure(design_id, seq, time.perf_counter() - t0, exc)
            n_err += 1
            print(f"[chai1] ({index}/{len(candidates)}) ERROR {design_id}: {rec['error']}", flush=True)
        write_metrics(out_dir, rec)
        rows.append(rec)
        write_table(out_csv, rows)
    print(
        f"[chai1] done n={len(rows)} cached={n_cached} new_ok={n_ok} error={n_err} csv={out_csv}",
        flush=True,
    )


if __name__ == "__main__":
    main()
