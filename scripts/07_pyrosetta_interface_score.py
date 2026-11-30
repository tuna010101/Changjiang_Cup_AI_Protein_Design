#!/root/autodl-tmp/changjiang/envs/bindcraft/bin/python
"""CPU-only PyRosetta interface scoring for IL-7Rα minibinder complexes.

Orthogonal physical check against neural ipSAE / ipTM. Uses the ref2015
score function, InterfaceAnalyzerMover (dG_separated, dSASA, shape
complementarity, packstat, interface H-bonds, interface residue count) and
the BuriedUnsatHbonds filter in ddG style (interface BUNS).

No GPU, CUDA, or JAX is initialized. Each worker is pinned to one CPU thread.

no_relax scores the coordinates as predicted. On this machine that is about
10–15 s per complex (InterfaceAnalyzer with pack_separated plus DAlphaBall
BUNS). --relax runs one coordinate-constrained FastRelax repeat
(max_iter=200, backbone and chi free, jump fixed), the same practical
protocol BindCraft uses for scoring; expect on the order of one to a few
minutes per complex, not the multi-repeat default FastRelax.

Checkpoint: out_dir/metrics/<design_id>.json is reused when it is a
successful record for the same relax setting. Failed records are retried.

Example:
  python scripts/07_pyrosetta_interface_score.py \\
    --struct_dir runs/blind_42/protenix/structures \\
    --out_dir runs/blind_42/pyrosetta_protenix \\
    --out_csv runs/blind_42/pyrosetta_protenix.csv \\
    --no_relax --workers 6
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

# Hard-disable GPU visibility before any scientific library is imported.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path("/root/autodl-tmp/changjiang")
DALPHABALL = ROOT / "tools" / "BindCraft" / "functions" / "DAlphaBall.gcc"
SCHEMA_VERSION = 1
RNG_SEED = 1111111

METRIC_FIELDS = (
    "dG_separated",
    "dSASA_int",
    "dG_per_dSASA",
    "sc_value",
    "packstat",
    "delta_unsatHbonds",
    "hbonds_int",
    "nres_int",
    "complex_total_score",
    "binder_score_per_res",
    "elapsed_sec",
)

CSV_FIELDS = (
    "design_id",
    "struct_file",
    "target_chain",
    "binder_chain",
    "target_nres",
    "binder_nres",
    "relax",
    *METRIC_FIELDS,
    "binder_score",
    "status",
    "error",
)

_SFX = None
_BUNS = None


def _finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _design_sort_key(design_id: str):
    digits = ""
    for char in reversed(design_id):
        if char.isdigit():
            digits = char + digits
        else:
            break
    return (int(digits) if digits else 10**12, design_id)


def list_structures(struct_dir: Path) -> list[Path]:
    if not struct_dir.is_dir():
        raise SystemExit(f"结构目录不存在: {struct_dir}")
    files = [
        path
        for path in struct_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".cif", ".mmcif", ".pdb"}
    ]
    return sorted(files, key=lambda path: _design_sort_key(path.stem))


def cache_is_usable(path: Path, relax: bool) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("schema_version") != SCHEMA_VERSION:
        return None
    if bool(payload.get("relax")) != bool(relax):
        return None
    if payload.get("status") != "ok":
        return None
    for key in METRIC_FIELDS:
        if payload.get(key) is None:
            return None
    return payload


def cif_to_pdb_biopython(cif_path: Path, pdb_path: Path) -> None:
    """Convert mmCIF to PDB when PyRosetta cannot read the cif directly."""
    from Bio.PDB import MMCIFParser, PDBIO

    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure(cif_path.stem, str(cif_path))
    writer = PDBIO()
    writer.set_structure(structure)
    pdb_path.parent.mkdir(parents=True, exist_ok=True)
    writer.save(str(pdb_path))


def _pose_is_complex(pose) -> bool:
    return pose is not None and pose.total_residue() > 0 and pose.num_chains() >= 2


def load_pose(struct_path: Path, tmp_dir: Path):
    import pyrosetta

    errors = []
    try:
        pose = pyrosetta.pose_from_file(str(struct_path))
        if _pose_is_complex(pose):
            return pose, "pose_from_file"
        errors.append(
            f"pose_from_file gave {pose.total_residue()} residues and {pose.num_chains()} chains"
        )
    except Exception as exc:  # noqa: BLE001 - per-structure isolation
        errors.append(f"pose_from_file: {type(exc).__name__}: {exc}")

    if struct_path.suffix.lower() not in {".cif", ".mmcif"}:
        raise RuntimeError("无法读取结构: " + "; ".join(errors))

    tmp_dir.mkdir(parents=True, exist_ok=True)
    pdb_path = tmp_dir / f"{struct_path.stem}.{os.getpid()}.pdb"
    try:
        cif_to_pdb_biopython(struct_path, pdb_path)
        pose = pyrosetta.pose_from_file(str(pdb_path))
    finally:
        pdb_path.unlink(missing_ok=True)
    if not _pose_is_complex(pose):
        raise RuntimeError(
            "mmCIF 直接读取和 BioPython 转 PDB 后都不是两条以上的链: " + "; ".join(errors)
        )
    return pose, "biopython_pdb"


def chain_lengths(pose) -> dict[str, int]:
    pdb_info = pose.pdb_info()
    counts: dict[str, int] = {}
    for index in range(1, pose.total_residue() + 1):
        if not pose.residue(index).is_protein():
            continue
        if pdb_info is not None:
            chain_id = str(pdb_info.chain(index)).strip()
        else:
            chain_id = chr(ord("A") + int(pose.chain(index)) - 1)
        if not chain_id:
            chain_id = "?"
        counts[chain_id] = counts.get(chain_id, 0) + 1
    return counts


def _looks_like_target(nres: int) -> bool:
    return 180 <= nres <= 260


def _looks_like_binder(nres: int) -> bool:
    return 40 <= nres <= 100


def identify_chains(pose, target_pref: str, binder_pref: str):
    """Pick target (IL-7Rα, ~219 aa) and binder (40–100 aa).

    Prefer the requested chain IDs when their lengths agree. If the IDs are
    swapped relative to length, trust the length. Otherwise assign by length.
    """
    counts = chain_lengths(pose)
    warnings = []
    target_id = target_pref if target_pref in counts else None
    binder_id = binder_pref if binder_pref in counts else None

    if target_id and binder_id and target_id != binder_id:
        target_n = counts[target_id]
        binder_n = counts[binder_id]
        if _looks_like_binder(target_n) and _looks_like_target(binder_n):
            warnings.append(
                f"链 ID 与长度对调（{target_id}={target_n}, {binder_id}={binder_n}），已按长度改派"
            )
            target_id, binder_id = binder_id, target_id
        else:
            if not _looks_like_target(target_n):
                warnings.append(f"靶点链 {target_id} 长度为 {target_n}，不在 180–260")
            if not _looks_like_binder(binder_n):
                warnings.append(f"binder 链 {binder_id} 长度为 {binder_n}，不在 40–100")
    else:
        target_pool = [(chain, nres) for chain, nres in counts.items() if _looks_like_target(nres)]
        if target_pool:
            target_id = min(target_pool, key=lambda item: abs(item[1] - 219))[0]
        binder_pool = [
            (chain, nres)
            for chain, nres in counts.items()
            if chain != target_id and _looks_like_binder(nres)
        ]
        if binder_pool:
            binder_id = min(binder_pool, key=lambda item: abs(item[1] - 70))[0]
        if target_id is None or binder_id is None or target_id == binder_id:
            raise RuntimeError(f"无法根据链 ID/链长识别靶点与 binder: {counts}")
        warnings.append(
            f"未同时匹配到请求的链 {target_pref}/{binder_pref}，已按长度指定 "
            f"target={target_id}({counts[target_id]}) binder={binder_id}({counts[binder_id]})"
        )

    if target_id == binder_id:
        raise RuntimeError(f"靶点与 binder 被指到同一条链: {counts}")
    return target_id, binder_id, counts, warnings


def _make_buns_filter():
    from pyrosetta.rosetta.protocols.rosetta_scripts import XmlObjects

    xml = """
<ROSETTASCRIPTS>
  <SCOREFXNS>
    <ScoreFunction name="ref2015" weights="ref2015"/>
  </SCOREFXNS>
  <FILTERS>
    <BuriedUnsatHbonds name="buns" report_all_heavy_atom_unsats="true" scorefxn="ref2015"
      ignore_surface_res="false" use_ddG_style="true" dalphaball_sasa="1"
      probe_radius="1.1" burial_cutoff_apo="0.2" confidence="0"/>
  </FILTERS>
  <PROTOCOLS>
    <Add filter_name="buns"/>
  </PROTOCOLS>
</ROSETTASCRIPTS>
""".strip()
    return XmlObjects.create_from_string(xml).get_filter("buns")


def _worker_init(dalphaball: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    global _SFX, _BUNS
    import pyrosetta

    pyrosetta.init(
        "-mute all -ignore_unrecognized_res true -load_PDB_components false "
        "-multithreading:total_threads 1 -constant_seed "
        f"-jran {RNG_SEED} -holes:dalphaball {dalphaball}",
        silent=True,
    )
    _SFX = pyrosetta.create_score_function("ref2015")
    if _SFX.get_name() != "ref2015":
        raise RuntimeError(f"打分函数不是 ref2015: {_SFX.get_name()}")
    _BUNS = _make_buns_filter()


def _relax_pose(pose, scorefxn):
    import pyrosetta
    from pyrosetta.rosetta.core.kinematics import MoveMap
    from pyrosetta.rosetta.protocols.relax import FastRelax

    relax_score = scorefxn.clone()
    movemap = MoveMap()
    movemap.set_bb(True)
    movemap.set_chi(True)
    movemap.set_jump(False)
    fast_relax = FastRelax(relax_score, 1)
    fast_relax.set_scorefxn(relax_score)
    fast_relax.set_movemap(movemap)
    fast_relax.max_iter(200)
    fast_relax.min_type("lbfgs_armijo_nonmonotone")
    fast_relax.constrain_relax_to_start_coords(True)
    start = pose.clone()
    fast_relax.apply(pose)
    pose.remove_constraints()
    ca_rms = float(pyrosetta.rosetta.core.scoring.CA_rmsd(start, pose))
    return ca_rms


def _score_pose(pose, target_chain: str, binder_chain: str) -> dict:
    import pyrosetta
    from pyrosetta.rosetta.core.pose import DockingPartners
    from pyrosetta.rosetta.core.select.residue_selector import ChainSelector
    from pyrosetta.rosetta.core.simple_metrics.metrics import TotalEnergyMetric
    from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover

    pyrosetta.rosetta.basic.random.init_random_generators(RNG_SEED, "mt19937")
    analyzer = InterfaceAnalyzerMover()
    analyzer.set_interface(DockingPartners.docking_partners_from_string(f"{target_chain}_{binder_chain}"))
    analyzer.set_scorefunction(_SFX)
    analyzer.set_pack_input(False)
    analyzer.set_pack_separated(True)
    analyzer.set_pack_rounds(1)
    analyzer.set_compute_packstat(True)
    analyzer.set_compute_interface_energy(True)
    analyzer.set_calc_dSASA(True)
    analyzer.set_compute_interface_sc(True)
    analyzer.set_skip_reporting(True)
    analyzer.set_use_tracer(False)
    analyzer.apply(pose)

    interface = analyzer.get_all_data()
    dG = _finite(analyzer.get_interface_dG())
    dSASA = _finite(analyzer.get_interface_delta_sasa())
    if dG is None or dSASA is None or abs(dSASA) < 1e-8:
        dG_per_dSASA = None
    else:
        dG_per_dSASA = dG / dSASA * 100.0

    complex_total = _finite(_SFX(pose))
    binder_metric = TotalEnergyMetric()
    binder_metric.set_scorefunction(_SFX)
    binder_metric.set_residue_selector(ChainSelector(binder_chain))
    binder_score = _finite(binder_metric.calculate(pose))
    binder_nres = chain_lengths(pose).get(binder_chain)
    if binder_score is None or not binder_nres:
        binder_per_res = None
    else:
        binder_per_res = binder_score / float(binder_nres)

    # ddG-style BuriedUnsatHbonds (DAlphaBall), same definition BindCraft reports.
    delta_unsat = _finite(_BUNS.report_sm(pose))

    return {
        "dG_separated": dG,
        "dSASA_int": dSASA,
        "dG_per_dSASA": dG_per_dSASA,
        "sc_value": _finite(interface.sc_value),
        "packstat": _finite(interface.packstat),
        "delta_unsatHbonds": delta_unsat,
        "hbonds_int": int(interface.interface_hbonds),
        "nres_int": int(analyzer.get_num_interface_residues()),
        "complex_total_score": complex_total,
        "binder_score": binder_score,
        "binder_score_per_res": binder_per_res,
        "side1_score": _finite(analyzer.get_side1_score()),
        "side2_score": _finite(analyzer.get_side2_score()),
    }


def _score_one(task: dict) -> dict:
    started = time.perf_counter()
    design_id = task["design_id"]
    record = {
        "schema_version": SCHEMA_VERSION,
        "design_id": design_id,
        "struct_file": task["struct_file"],
        "relax": bool(task["relax"]),
        "score_function": "ref2015",
        "pack_separated": True,
        "buns": "BuriedUnsatHbonds ddG-style dalphaball probe_radius=1.1 burial_cutoff_apo=0.2",
        "sc_source": "InterfaceAnalyzerMover Lawrence-Colman shape complementarity",
        "status": "error",
        "error": None,
    }
    try:
        pose, loaded_via = load_pose(Path(task["struct_file"]), Path(task["tmp_dir"]))
        target_chain, binder_chain, counts, warnings = identify_chains(
            pose, task["target_chain"], task["binder_chain"]
        )
        record.update(
            {
                "loaded_via": loaded_via,
                "target_chain": target_chain,
                "binder_chain": binder_chain,
                "target_nres": counts[target_chain],
                "binder_nres": counts[binder_chain],
                "chain_lengths": counts,
                "chain_warnings": warnings,
            }
        )
        if task["relax"]:
            record["relax_protocol"] = (
                "FastRelax repeats=1 max_iter=200 coord_constraint bb+chi jump_fixed "
                "lbfgs_armijo_nonmonotone"
            )
            record["relax_ca_rms"] = _relax_pose(pose, _SFX)
            relaxed_path = Path(task["relaxed_pdb"])
            relaxed_path.parent.mkdir(parents=True, exist_ok=True)
            pose.dump_pdb(str(relaxed_path))
            record["relaxed_pdb"] = str(relaxed_path)
        metrics = _score_pose(pose, target_chain, binder_chain)
        record.update(metrics)
        missing = [key for key in METRIC_FIELDS if key != "elapsed_sec" and record.get(key) is None]
        if missing:
            raise RuntimeError("指标为空: " + ", ".join(missing))
        record["status"] = "ok"
    except Exception as exc:  # noqa: BLE001 - one structure must not kill the pool
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
    record["elapsed_sec"] = round(time.perf_counter() - started, 3)
    _atomic_write_json(Path(task["json_path"]), record)
    return record


def write_csv(csv_path: Path, records: list[dict]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda row: _design_sort_key(str(row.get("design_id", ""))))
    temporary = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in ordered:
            writer.writerow({key: row.get(key, "") for key in CSV_FIELDS})
    temporary.replace(csv_path)


def _fmt(value, digits):
    if value is None or value == "":
        return "NA"
    return f"{float(value):.{digits}f}"


def print_summary(records: list[dict]) -> None:
    ok = [row for row in records if row.get("status") == "ok"]
    bad = [row for row in records if row.get("status") != "ok"]
    print(f"SUMMARY n={len(records)} ok={len(ok)} err={len(bad)}", flush=True)
    for key, digits in (
        ("dG_separated", 2),
        ("dSASA_int", 1),
        ("sc_value", 3),
        ("delta_unsatHbonds", 2),
        ("dG_per_dSASA", 3),
        ("packstat", 3),
        ("hbonds_int", 1),
        ("nres_int", 1),
        ("complex_total_score", 2),
        ("binder_score_per_res", 3),
        ("elapsed_sec", 2),
    ):
        values = [float(row[key]) for row in ok if row.get(key) is not None]
        if not values:
            print(f"{key} NA", flush=True)
            continue
        print(
            f"{key} median={_fmt(statistics.median(values), digits)} "
            f"min={_fmt(min(values), digits)} max={_fmt(max(values), digits)}",
            flush=True,
        )
    warnings = [row["design_id"] for row in ok if row.get("chain_warnings")]
    if warnings:
        print("CHAIN_WARN " + ",".join(warnings), flush=True)
    if bad:
        for row in bad:
            print(f"ERROR {row.get('design_id')}: {row.get('error')}", flush=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PyRosetta CPU 界面物理化学评分（ref2015）")
    parser.add_argument("--struct_dir", required=True, type=Path, help="含 .cif/.pdb 的目录")
    parser.add_argument("--out_dir", required=True, type=Path, help="JSON 缓存与可选 relaxed PDB 目录")
    parser.add_argument("--out_csv", required=True, type=Path, help="汇总 CSV 路径")
    parser.add_argument("--target_chain", default="A", help="靶点链 ID，默认 A")
    parser.add_argument("--binder_chain", default="B", help="binder 链 ID，默认 B")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--relax", dest="relax", action="store_true", help="坐标约束 FastRelax 后再打分")
    mode.add_argument("--no_relax", dest="relax", action="store_false", help="直接对预测坐标打分（默认）")
    parser.set_defaults(relax=False)
    parser.add_argument("--workers", type=int, default=4, help="CPU 进程数，默认 4")
    parser.add_argument("--limit", type=int, default=None, help="只跑排序后的前 N 条")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers 必须 >= 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须 >= 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not DALPHABALL.is_file():
        raise SystemExit(f"找不到 DAlphaBall: {DALPHABALL}")
    structures = list_structures(args.struct_dir)
    if args.limit is not None:
        structures = structures[: args.limit]
    if not structures:
        raise SystemExit(f"目录中没有 cif/pdb: {args.struct_dir}")

    metrics_dir = args.out_dir / "metrics"
    tmp_dir = args.out_dir / "_tmp"
    relaxed_dir = args.out_dir / "relaxed"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    if args.relax:
        relaxed_dir.mkdir(parents=True, exist_ok=True)

    cached: list[dict] = []
    pending: list[dict] = []
    for struct_path in structures:
        json_path = metrics_dir / f"{struct_path.stem}.json"
        existing = cache_is_usable(json_path, args.relax)
        if existing is not None:
            cached.append(existing)
            continue
        pending.append(
            {
                "design_id": struct_path.stem,
                "struct_file": str(struct_path.resolve()),
                "json_path": str(json_path),
                "tmp_dir": str(tmp_dir),
                "relaxed_pdb": str(relaxed_dir / f"{struct_path.stem}.pdb"),
                "target_chain": args.target_chain,
                "binder_chain": args.binder_chain,
                "relax": bool(args.relax),
            }
        )

    mode = "relax" if args.relax else "no_relax"
    print(
        f"structures={len(structures)} cached={len(cached)} pending={len(pending)} "
        f"workers={args.workers} mode={mode}",
        flush=True,
    )
    results = list(cached)
    if pending:
        context = mp.get_context("spawn")
        with context.Pool(
            processes=args.workers,
            initializer=_worker_init,
            initargs=(str(DALPHABALL),),
        ) as pool:
            done = 0
            for record in pool.imap_unordered(_score_one, pending, chunksize=1):
                done += 1
                results.append(record)
                write_csv(args.out_csv, results)
                if record.get("status") == "ok":
                    print(
                        f"[{done}/{len(pending)}] {record['design_id']} "
                        f"dG={_fmt(record.get('dG_separated'), 2)} "
                        f"dSASA={_fmt(record.get('dSASA_int'), 1)} "
                        f"sc={_fmt(record.get('sc_value'), 3)} "
                        f"buns={_fmt(record.get('delta_unsatHbonds'), 1)} "
                        f"chains={record.get('target_chain')}{record.get('target_nres')}/"
                        f"{record.get('binder_chain')}{record.get('binder_nres')} "
                        f"{record.get('elapsed_sec')}s",
                        flush=True,
                    )
                else:
                    print(
                        f"[{done}/{len(pending)}] {record['design_id']} FAILED {record.get('error')}",
                        flush=True,
                    )
    else:
        write_csv(args.out_csv, results)

    print_summary(results)
    print(f"CSV {args.out_csv}", flush=True)
    return 0 if all(row.get("status") == "ok" for row in results) else 1


if __name__ == "__main__":
    sys.exit(main())
