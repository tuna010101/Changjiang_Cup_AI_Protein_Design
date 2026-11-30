#!/usr/bin/env python3
"""CPU-only SolubleMPNN inverse folding for RFdiffusion3 IL-7Rα backbones.

Designs binder chain A and holds target chain B fixed. Cysteine is omitted
(the soluble-model equivalent of ProteinMPNN ``omit_AAs=C``). Temperature is
0.1. Four sequences are drawn per backbone.

This process never selects a GPU. ``CUDA_VISIBLE_DEVICES`` is cleared before
torch is imported, and the foundry engine is constructed with ``device="cpu"``.
The checkpoint is the campaign SolubleMPNN weight ``soluble_v_48_020.pt``
(legacy Dauparas ordering). The foundry file ``proteinmpnn_v_48_020.pt`` is
the vanilla model and is not loaded here.
"""

from __future__ import annotations

import argparse
import gzip
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

THREE_TO_ONE = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}

_ENGINE = None


def read_protein_chains(path: Path) -> list[tuple[str, str]]:
    """Return (chain_id, sequence) in file order, one entry per CA residue."""
    opener = gzip.open if path.suffix == ".gz" else open
    chains: list[tuple[str, list[str]]] = []
    index: dict[str, int] = {}
    seen: set[tuple[str, str]] = set()
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("ATOM"):
                continue
            parts = line.split()
            if len(parts) < 8 or parts[2] != "CA":
                continue
            comp = parts[4]
            chain = parts[5]
            seq_id = parts[7]
            key = (chain, seq_id)
            if key in seen:
                continue
            seen.add(key)
            if chain not in index:
                index[chain] = len(chains)
                chains.append((chain, []))
            chains[index[chain]][1].append(THREE_TO_ONE.get(comp, "X"))
    return [(chain, "".join(residues)) for chain, residues in chains]


def split_binder(full_seq: str, binder_seq: str, target_seq: str) -> str:
    """Take the designed binder from a full-complex or binder-only string."""
    binder_len = len(binder_seq)
    target_len = len(target_seq)
    if len(full_seq) == binder_len + target_len:
        designed = full_seq[:binder_len]
        held = full_seq[binder_len:]
        if held != target_seq:
            raise RuntimeError(
                f"固定的靶点链被改写了（{sum(a != b for a, b in zip(held, target_seq))} 处）"
            )
        return designed
    if len(full_seq) == binder_len:
        return full_seq
    raise RuntimeError(
        f"序列长度 {len(full_seq)} 对不上 binder {binder_len} + target {target_len}"
    )


def _init_worker(weights: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch
    from mpnn.inference_engines.mpnn import MPNNInferenceEngine

    torch.set_num_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("CUDA 仍然可见，拒绝在 GPU 上加载 SolubleMPNN")
    global _ENGINE
    _ENGINE = MPNNInferenceEngine(
        model_type="protein_mpnn",
        checkpoint_path=weights,
        is_legacy_weights=True,
        out_directory=None,
        write_fasta=False,
        write_structures=False,
        device="cpu",
    )
    if str(_ENGINE.device) != "cpu":
        raise RuntimeError(f"引擎设备不是 CPU: {_ENGINE.device}")


def _design_once(structure: str, name: str, seed: int, n_seq: int, temperature: float):
    from mpnn.utils.inference import MPNN_PER_INPUT_INFERENCE_DEFAULTS

    spec = dict(MPNN_PER_INPUT_INFERENCE_DEFAULTS)
    spec.update(
        {
            "structure_path": structure,
            "name": name,
            "seed": int(seed),
            "batch_size": int(n_seq),
            "number_of_batches": 1,
            "temperature": float(temperature),
            "omit": ["UNK", "CYS"],
            # designed_chains starts from "design nothing" and turns chain A on.
            # fixed_chains cannot be combined with it; chain B stays undesigned.
            "designed_chains": ["A"],
            "fixed_chains": None,
            "remove_waters": True,
        }
    )
    return _ENGINE.run(input_dicts=[spec], atom_arrays=None)


def _fold_one(task: dict) -> dict:
    path = Path(task["structure"])
    record = {"name": path.name, "stem": path.name.removesuffix(".cif.gz").removesuffix(".cif"), "status": "error"}
    try:
        chains = read_protein_chains(path)
        by_id = {chain: seq for chain, seq in chains}
        if set(by_id) != {"A", "B"}:
            raise RuntimeError(f"链不是 A/B: { {k: len(v) for k, v in by_id.items()} }")
        binder = by_id["A"]
        target = by_id["B"]
        if not (40 <= len(binder) <= 100):
            raise RuntimeError(f"binder 链 A 长度 {len(binder)} 不在 40–100")
        if not (180 <= len(target) <= 210):
            raise RuntimeError(f"靶点链 B 长度 {len(target)} 不在 180–210")
        if "X" in binder or "X" in target:
            raise RuntimeError("骨架含无法识别的残基")
        sequences = []
        last_error = None
        for attempt in range(3):
            seed = int(task["seed"]) + attempt * 10007
            results = _design_once(str(path), record["stem"], seed, task["n_seq"], task["temperature"])
            sequences = []
            last_error = None
            for result in results:
                full = result.output_dict["designed_sequence"]
                designed = split_binder(full, binder, target)
                if len(designed) != len(binder):
                    last_error = f"binder 长度 {len(designed)} != {len(binder)}"
                    break
                if "C" in designed or "X" in designed:
                    last_error = "binder 仍含 C 或 X"
                    break
                sequences.append(designed)
            if last_error is None and len(sequences) == task["n_seq"]:
                break
        if last_error is not None or len(sequences) != task["n_seq"]:
            raise RuntimeError(last_error or f"得到 {len(sequences)} 条，期望 {task['n_seq']}")
        record.update(
            {
                "status": "ok",
                "binder_len": len(binder),
                "target_len": len(target),
                "sequences": sequences,
                "error": None,
            }
        )
    except Exception as exc:  # noqa: BLE001 - one backbone must not kill the pool
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
    return record


def collect_structures(struct_dirs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for directory in struct_dirs:
        if not directory.is_dir():
            raise SystemExit(f"骨架目录不存在: {directory}")
        files.extend(directory.glob("*.cif.gz"))
        files.extend(directory.glob("*.cif"))
    unique = sorted({path.resolve() for path in files}, key=lambda path: path.name)
    if not unique:
        raise SystemExit("没有找到 cif/cif.gz 骨架")
    return unique


def write_fasta(path: Path, records: list[dict], temperature: float, weights: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            for index, sequence in enumerate(record["sequences"]):
                handle.write(
                    f">{record['stem']}_seq{index} "
                    f"backbone={record['stem']} chain=A length={record['binder_len']} "
                    f"T={temperature:g} omit=CYS model=soluble_v_48_020 "
                    f"weights={weights.name}\n"
                )
                handle.write(sequence + "\n")
    temporary.replace(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="CPU SolubleMPNN 0-Cys inverse folding")
    parser.add_argument("--struct_dir", type=Path, action="append", required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out_fasta", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--n_seq", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1111111)
    args = parser.parse_args(argv)
    if args.workers < 1 or args.n_seq < 1:
        parser.error("workers 和 n_seq 必须 >= 1")
    if args.temperature <= 0:
        parser.error("temperature 必须 > 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.weights.is_file():
        raise SystemExit(f"找不到 SolubleMPNN 权重: {args.weights}")
    structures = collect_structures(args.struct_dir)
    if args.limit is not None:
        structures = structures[: args.limit]
    tasks = [
        {
            "structure": str(path),
            "seed": args.seed + index,
            "n_seq": args.n_seq,
            "temperature": args.temperature,
        }
        for index, path in enumerate(structures)
    ]
    print(
        f"backbones={len(tasks)} seq_each={args.n_seq} workers={args.workers} "
        f"T={args.temperature} device=cpu weights={args.weights}",
        flush=True,
    )
    context = mp.get_context("spawn")
    results = []
    with context.Pool(
        processes=args.workers,
        initializer=_init_worker,
        initargs=(str(args.weights.resolve()),),
    ) as pool:
        done = 0
        for record in pool.imap_unordered(_fold_one, tasks, chunksize=1):
            done += 1
            results.append(record)
            if record["status"] == "ok":
                print(
                    f"[{done}/{len(tasks)}] {record['stem']} "
                    f"A{record['binder_len']}/B{record['target_len']} "
                    f"n={len(record['sequences'])} cys=0",
                    flush=True,
                )
            else:
                print(f"[{done}/{len(tasks)}] {record['stem']} FAILED {record['error']}", flush=True)
                trace = record.get("traceback")
                if trace:
                    print(trace, flush=True)
    ok = [row for row in results if row["status"] == "ok"]
    bad = [row for row in results if row["status"] != "ok"]
    ok.sort(key=lambda row: row["stem"])
    print(f"SUMMARY ok={len(ok)} err={len(bad)} sequences={sum(len(row['sequences']) for row in ok)}", flush=True)
    if bad or len(ok) != len(tasks):
        return 1
    write_fasta(args.out_fasta, ok, args.temperature, args.weights)
    print(f"FASTA {args.out_fasta}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
