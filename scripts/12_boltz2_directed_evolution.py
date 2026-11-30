#!/usr/bin/env python3
"""CPU-only directed evolution of the three Mosaic-Boltz2 ESMFold2 leaders.

Surgery 1: 19-AA saturation (no Cys) of each NG dipeptide site, plus the
best chemistry-clean double mutants.
Surgery 2: the same interface SSM + FastDesign + low-T SolubleMPNN engines
as scripts/11_local_directed_evolution.py, about 30 variants per parent.

Every survivor is scored with one paired ref2015 FastRelax. Workers are
hard-capped at 16. This process is not allowed to see a GPU.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import sys
import time
import traceback
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

REMOTE_ROOT = Path("/root/autodl-tmp/changjiang_remote")
LOCAL_ROOT = Path("/root/autodl-tmp/changjiang")
ROOT = REMOTE_ROOT if REMOTE_ROOT.is_dir() else LOCAL_ROOT
SCRIPT_DIR = Path(__file__).resolve().parent
STRUCT_DIR = Path("/root/autodl-cloud/changjiang_sync/mosaic_boltz2_top20_esmfold2/structures")
OUT_DIR = ROOT / "runs/directed_evo_boltz2"
SCAN_AAS = "ADEFGHIKLMNPQRSTVWY"  # 19, cysteine omitted
MAX_WORKERS = 16
N_DOUBLE_KEEP = 8

PARENTS = [
    {
        "leaderboard_rank": 1,
        "design_id": "boltz2_core_L96_b011_r0",
        "novelty_safe_id": "boltz2_core_L96_b011_r0",
        "ng_scan": True,
        "leaderboard_score": 1.2743,
        "leaderboard_ipsae": 0.8903,
        "leaderboard_iptm": 0.9539,
        "leaderboard_dG": -81.2763,
        "leaderboard_sc": 0.6469,
    },
    {
        "leaderboard_rank": 2,
        "design_id": "boltz2_core_L80_b002_r0",
        "novelty_safe_id": "boltz2_core_L80_b002_r0",
        "ng_scan": True,
        "leaderboard_score": 1.2279,
        "leaderboard_ipsae": 0.8265,
        "leaderboard_iptm": 0.8688,
        "leaderboard_dG": -85.0171,
        "leaderboard_sc": 0.7046,
    },
    {
        "leaderboard_rank": 3,
        "design_id": "boltz2_core_L96_b007_r0",
        "novelty_safe_id": "boltz2_core_L96_b007_r0",
        "ng_scan": False,
        "leaderboard_score": 1.1886,
        "leaderboard_ipsae": 0.8022,
        "leaderboard_iptm": 0.8939,
        "leaderboard_dG": -80.0141,
        "leaderboard_sc": 0.6356,
    },
]


def _load_evo():
    path = SCRIPT_DIR / "11_local_directed_evolution.py"
    spec = importlib.util.spec_from_file_location("evo11", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"无法加载 {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["evo11"] = module
    spec.loader.exec_module(module)
    module.NOVELTY_DIR = ROOT / "data" / "novelty_db"
    module.DALPHABALL = ROOT / "tools" / "BindCraft" / "functions" / "DAlphaBall.gcc"
    module.SOLUBLE_PT = (
        ROOT / "tools/mosaic/src/mosaic/proteinmpnn/weights/soluble_v_48_020.pt"
    )
    if "perfect_clean" not in module.CSV_FIELDS:
        module.CSV_FIELDS = list(module.CSV_FIELDS) + ["perfect_clean", "ng_cleared"]
    return module


EVO = _load_evo()


def iter_variant_specs(parent: dict, nom: dict, mpnn_rows: list[dict]) -> list[dict]:
    specs = [
        {
            "design_id": f"{parent['novelty_safe_id']}__parent",
            "engine": "parent",
            "sequence": nom["parent_sequence"],
            "mutations": [],
            "scan_delta_approx_dG": 0.0,
            "seed": 1111111,
        }
    ]
    prefix = {
        "ng_single": "ng",
        "ng_double": "ng2",
        "pyrosetta_ssm": "ssm",
        "pyrosetta_combo": "combo",
        "pyrosetta_fastdesign": "fd",
    }
    counters: dict[str, int] = {}
    for cand in nom["candidates"]:
        engine = cand["engine"]
        counters[engine] = counters.get(engine, 0) + 1
        tag = prefix[engine]
        specs.append(
            {
                "design_id": f"{parent['novelty_safe_id']}__{tag}_{counters[engine]}",
                "engine": engine,
                "sequence": cand["sequence"],
                "mutations": list(cand["mutations"]),
                "scan_delta_approx_dG": cand.get("scan_delta_approx_dG"),
                "seed": 3000000 + len(specs) * 13 + int(parent["leaderboard_rank"]),
            }
        )
    surf = 0
    full = 0
    for cand in mpnn_rows:
        if cand["engine"] == "solublempnn_surface":
            surf += 1
            tag = f"surf_{surf}"
        else:
            full += 1
            tag = f"full_{full}"
        specs.append(
            {
                "design_id": f"{parent['novelty_safe_id']}__mpnn_{tag}",
                "engine": cand["engine"],
                "sequence": cand["sequence"],
                "mutations": list(cand["mutations"]),
                "scan_delta_approx_dG": None,
                "seed": 4000000 + len(specs) * 13 + int(parent["leaderboard_rank"]),
            }
        )
    return specs


EVO.iter_variant_specs = iter_variant_specs


def _parent_paths() -> list[dict]:
    rows = []
    for parent in PARENTS:
        struct = STRUCT_DIR / f"{parent['design_id']}.cif"
        if not struct.is_file():
            fallback = LOCAL_ROOT / "runs/esmfold2_mosaic_boltz2/esmfold2/structures" / f"{parent['design_id']}.cif"
            struct = fallback
        if not struct.is_file():
            raise SystemExit(f"缺少 ESMFold2 结构: {parent['design_id']}")
        rows.append({**parent, "struct": str(struct)})
    return rows


def _scan_row(pose, binder_idx, parent_seq, parent_dg, mutations, seed):
    """mutations are 0-based binder positions. Returns a candidate or a reject reason."""
    trial = pose.clone()
    for local, aa in mutations:
        if aa == "C":
            return None, "cys"
        EVO._mutate(trial, binder_idx[local], aa)
    seq = EVO._sequence(trial, binder_idx)
    if seq == parent_seq:
        return None, "unchanged"
    if not EVO.chemistry_clean(seq):
        hot = EVO.chem_hotspots(seq)
        return None, f"hotspot:{hot['chem_hotspot_count']}/cys:{hot['cys_count']}"
    centers = [binder_idx[local] for local, _ in mutations]
    EVO._set_seed(seed)
    EVO._pack_neighborhood(trial, centers)
    seq = EVO._sequence(trial, binder_idx)
    if not EVO.chemistry_clean(seq):
        return None, "hotspot_after_pack"
    delta = EVO._approx_dg(trial) - parent_dg
    return {
        "sequence": seq,
        "mutations": EVO.mutation_list(parent_seq, seq),
        "scan_delta_approx_dG": round(delta, 4),
    }, "ok"


def _ng_scan(pose, binder_idx, parent_seq, seed: int) -> tuple[list[dict], list[dict]]:
    sites = [i for i in range(len(parent_seq) - 1) if parent_seq[i : i + 2] == "NG"]
    if not sites:
        raise RuntimeError("要求去 NG，但序列里没有 NG")
    # One dipeptide per call. These two leaders each have a single NG.
    start = sites[0]
    pair = [start, start + 1]
    parent_ref = pose.clone()
    EVO._set_seed(seed)
    EVO._pack_neighborhood(parent_ref, [binder_idx[i] for i in pair])
    parent_dg = EVO._approx_dg(parent_ref)
    print(
        f"  NG sites 1-based={[i + 1 for i in pair]} "
        f"dipeptide={parent_seq[start:start + 2]} parent_approx_dG={parent_dg:.2f}",
        flush=True,
    )
    singles = []
    by_site: dict[int, list[dict]] = {start: [], start + 1: []}
    n_reject = 0
    for local in pair:
        wt = parent_seq[local]
        for aa in SCAN_AAS:
            if aa == wt:
                continue
            row, reason = _scan_row(
                pose,
                binder_idx,
                parent_seq,
                parent_dg,
                [(local, aa)],
                seed + (local + 1) * 100 + ord(aa),
            )
            if row is None:
                n_reject += 1
                continue
            row["engine"] = "ng_single"
            row["ng_site"] = local + 1
            row["ng_aa"] = aa
            singles.append(row)
            by_site[local].append(row)
        by_site[local].sort(key=lambda item: item["scan_delta_approx_dG"])
    singles.sort(key=lambda item: (item["scan_delta_approx_dG"], item["mutations"][0]))
    # Every non-Cys, non-WT pair. Sequence-level hotspot rejection is free;
    # only chemistry-clean pairs pay for pack + approx ΔG. Top pairs are relaxed.
    doubles = []
    seen = set()
    n_pair_dirty = 0
    for aa1 in SCAN_AAS:
        if aa1 == parent_seq[start]:
            continue
        for aa2 in SCAN_AAS:
            if aa2 == parent_seq[start + 1]:
                continue
            chars = list(parent_seq)
            chars[start] = aa1
            chars[start + 1] = aa2
            if not EVO.chemistry_clean("".join(chars)):
                n_pair_dirty += 1
                continue
            row, reason = _scan_row(
                pose,
                binder_idx,
                parent_seq,
                parent_dg,
                [(start, aa1), (start + 1, aa2)],
                seed + 8000 + ord(aa1) * 40 + ord(aa2),
            )
            if row is None or row["sequence"] in seen:
                continue
            seen.add(row["sequence"])
            row["engine"] = "ng_double"
            doubles.append(row)
    doubles.sort(key=lambda item: (item["scan_delta_approx_dG"], item["mutations"][0]))
    kept_doubles = doubles[:N_DOUBLE_KEEP]
    print(
        f"  NG singles clean={len(singles)} rejected={n_reject} "
        f"doubles_scored={len(doubles)} dirty_pairs={n_pair_dirty} keep={len(kept_doubles)} "
        f"best_single={singles[0]['scan_delta_approx_dG'] if singles else 'NA'} "
        f"best_double={kept_doubles[0]['scan_delta_approx_dG'] if kept_doubles else 'NA'}",
        flush=True,
    )
    table = []
    for row in singles:
        table.append({**row, "kind": "single"})
    for row in doubles:
        table.append({**row, "kind": "double", "kept_for_relax": row["sequence"] in {item["sequence"] for item in kept_doubles}})
    return singles + kept_doubles, table


def nominate_boltz2(task: dict) -> dict:
    started = time.perf_counter()
    out_path = Path(task["out_json"])
    cached = EVO._load_json(out_path)
    if cached is not None and cached.get("status") == "ok":
        print(f"NOMINATE cache {task['novelty_safe_id']}", flush=True)
        return cached
    record = {
        "schema": 2,
        "status": "error",
        "novelty_safe_id": task["novelty_safe_id"],
        "design_id": task["design_id"],
        "error": None,
    }
    try:
        import pyrosetta

        print(f"NOMINATE start {task['novelty_safe_id']} ng_scan={task['ng_scan']}", flush=True)
        pose = pyrosetta.pose_from_file(task["struct"])
        target_idx, binder_idx, target_chain, binder_chain = EVO._chain_indices(pose)
        if len(target_idx) != 219:
            raise RuntimeError(f"靶点长度 {len(target_idx)} != 219")
        if not (40 <= len(binder_idx) <= 100):
            raise RuntimeError(f"binder 长度 {len(binder_idx)} 不在 40–100")
        parent_seq = EVO._sequence(pose, binder_idx)
        hot = EVO.chem_hotspots(parent_seq)
        if hot["cys_count"] != 0:
            raise RuntimeError("母株含 Cys")
        if task["ng_scan"]:
            if hot["n_NG"] < 1:
                raise RuntimeError("NG 手术对象里没有 NG")
            if hot["chem_hotspot_count"] != hot["n_NG"]:
                raise RuntimeError(f"母株除 NG 外还有其它热点: {hot}")
        elif not EVO.chemistry_clean(parent_seq):
            raise RuntimeError(f"干净冠军母株不是 0 热点: {hot}")
        interface = EVO._contacting(pose, binder_idx, target_idx, EVO.CONTACT_A)
        if len(interface) < 5:
            raise RuntimeError(f"界面接触残基只有 {len(interface)} 个")
        shell = EVO._second_shell(pose, binder_idx, interface, EVO.SECOND_SHELL_A)
        ng_rows: list[dict] = []
        ng_table: list[dict] = []
        if task["ng_scan"]:
            ng_rows, ng_table = _ng_scan(pose, binder_idx, parent_seq, task["seed"] + 17)
        scanned = EVO._scan_parent(pose, binder_idx, interface, task["seed"])
        picked = EVO._pick_ssm_and_combos(pose, binder_idx, scanned, parent_seq, task["seed"] + 97)
        design_positions = interface + [i for i in shell if i not in set(interface)]
        repack_binder = [i for i in binder_idx if i not in set(design_positions)]
        designs = []
        seen = {parent_seq} | {row["sequence"] for row in ng_rows + picked}
        attempt = 0
        while len(designs) < EVO.N_FASTDESIGN and attempt < 14:
            attempt += 1
            seq = EVO._run_fastdesign(
                pose,
                design_positions,
                repack_binder,
                binder_idx,
                target_idx,
                task["seed"] + 1009 * attempt,
            )
            if seq in seen or not EVO.chemistry_clean(seq):
                continue
            seen.add(seq)
            designs.append(
                {
                    "sequence": seq,
                    "mutations": EVO.mutation_list(parent_seq, seq),
                    "scan_delta_approx_dG": None,
                    "engine": "pyrosetta_fastdesign",
                    "seed": task["seed"] + 1009 * attempt,
                }
            )
            print(
                f"  FastDesign {task['novelty_safe_id']} #{len(designs)} nmut={len(designs[-1]['mutations'])}",
                flush=True,
            )
        exposed = EVO._exposed_binder(pose, binder_idx, set(interface))
        pdb_dir = Path(task["pdb_dir"])
        pdb_dir.mkdir(parents=True, exist_ok=True)
        pdb_path = pdb_dir / f"{task['novelty_safe_id']}.pdb"
        pose.dump_pdb(str(pdb_path))
        candidates = ng_rows + picked + designs
        if task["ng_scan"]:
            dirty = [row["sequence"] for row in candidates if not EVO.chemistry_clean(row["sequence"])]
            if dirty:
                raise RuntimeError(f"NG 母株产生了 {len(dirty)} 条未清除热点的候选")
        record.update(
            {
                "status": "ok",
                "error": None,
                "target_chain": target_chain,
                "binder_chain": binder_chain,
                "parent_sequence": parent_seq,
                "parent_hotspots": hot,
                "ng_positions_1based": [i + 1 for i in range(len(parent_seq) - 1) if parent_seq[i : i + 2] == "NG"],
                "target_sequence": EVO._sequence(pose, target_idx),
                "n_interface": len(interface),
                "n_second_shell": len(shell),
                "interface_pdb": [EVO._pdb_token(pose, i) for i in interface],
                "exposed_noncontact_pdb": [EVO._pdb_token(pose, i) for i in exposed],
                "pdb_path": str(pdb_path),
                "candidates": candidates,
                "ng_table": ng_table,
                "n_ng": len(ng_rows),
                "n_fastdesign": len(designs),
                "elapsed_sec": round(time.perf_counter() - started, 1),
            }
        )
        print(
            f"NOMINATE done {task['novelty_safe_id']} iface={len(interface)} shell={len(shell)} "
            f"ng={len(ng_rows)} picked={len(picked)} fd={len(designs)} exposed={len(exposed)} "
            f"{record['elapsed_sec']}s",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
        print(f"NOMINATE FAIL {task['novelty_safe_id']}: {record['error']}", flush=True)
    EVO._atomic_write_json(out_path, record)
    return record


def _mark_perfect(records: list[dict]) -> None:
    for row in records:
        seq = row.get("sequence") or ""
        hot = EVO.chem_hotspots(seq) if seq else {}
        cleared = bool(seq) and hot.get("n_NG", 1) == 0 and hot.get("chem_hotspot_count", 1) == 0 and hot.get("cys_count", 1) == 0
        row["ng_cleared"] = cleared
        perfect = False
        if (
            row.get("engine") != "parent"
            and row.get("status") == "ok"
            and isinstance(row.get("delta_pyr_dG"), float)
            and cleared
            and row.get("safety_pass")
        ):
            perfect = (
                row["delta_pyr_dG"] < -0.01
                and row["delta_pyr_sc_value"] > 0.001
                and row["delta_unsat_hbonds"] <= 0.01
            )
        row["perfect_clean"] = bool(perfect)


def _write_scan_table(nominations: dict[str, dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "parent_id",
        "kind",
        "mutations",
        "n_mutations",
        "scan_delta_approx_dG",
        "kept_for_relax",
        "sequence",
    ]
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for parent_id, nom in nominations.items():
            for row in nom.get("ng_table") or []:
                writer.writerow(
                    {
                        "parent_id": parent_id,
                        "kind": row.get("kind"),
                        "mutations": ",".join(row.get("mutations") or []),
                        "n_mutations": len(row.get("mutations") or []),
                        "scan_delta_approx_dG": row.get("scan_delta_approx_dG"),
                        "kept_for_relax": row.get("kind") == "single" or bool(row.get("kept_for_relax")),
                        "sequence": row.get("sequence"),
                    }
                )
    temporary.replace(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Boltz2 榜首 3 株本地定向进化（16 核 CPU）")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--smoke", action="store_true", help="只核对三条结构、链和 NG 位点")
    return parser.parse_args(argv)


def _smoke(parents: list[dict]) -> int:
    import pyrosetta

    pyrosetta.init(
        "-mute all -ignore_unrecognized_res true -load_PDB_components false "
        f"-holes:dalphaball {EVO.DALPHABALL}",
        silent=True,
    )
    for parent in parents:
        pose = pyrosetta.pose_from_file(parent["struct"])
        target_idx, binder_idx, target_chain, binder_chain = EVO._chain_indices(pose)
        seq = EVO._sequence(pose, binder_idx)
        hot = EVO.chem_hotspots(seq)
        sites = [i + 1 for i in range(len(seq) - 1) if seq[i : i + 2] == "NG"]
        print(
            f"SMOKE {parent['design_id']} target={target_chain}:{len(target_idx)} "
            f"binder={binder_chain}:{len(binder_idx)} NG={sites} hot={hot}",
            flush=True,
        )
        if len(target_idx) != 219 or len(binder_idx) != len(seq):
            return 1
        if parent["ng_scan"] and hot["n_NG"] != 1:
            return 1
        if not parent["ng_scan"] and not EVO.chemistry_clean(seq):
            return 1
    print("SMOKE_OK", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
        raise SystemExit("CUDA_VISIBLE_DEVICES 非空，拒绝启动")
    if args.workers < 1 or args.workers > MAX_WORKERS:
        raise SystemExit(f"workers 必须在 1–{MAX_WORKERS}，收到 {args.workers}")
    if not EVO.DALPHABALL.is_file():
        raise SystemExit(f"缺少 DAlphaBall: {EVO.DALPHABALL}")
    n_known = 0
    for fasta in sorted(EVO.NOVELTY_DIR.glob("*.fasta")):
        from check_novelty import read_fasta

        n_known += len(read_fasta(fasta))
    if n_known != 122:
        raise SystemExit(f"原创度库应为 122 条，实际 {n_known} @ {EVO.NOVELTY_DIR}")
    parents = _parent_paths()
    if args.smoke:
        return _smoke(parents)
    EVO._nice()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "parents.json").write_text(
        __import__("json").dumps(
            {"workers": args.workers, "nproc": os.cpu_count(), "cuda": "", "parents": parents},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"PARENTS n={len(parents)} workers={args.workers} nproc={os.cpu_count()} cuda='' jax=cpu nice=10",
        flush=True,
    )
    nom_dir = out_dir / "cache" / "nominate"
    pdb_dir = out_dir / "parent_pdb"
    nom_tasks = []
    for index, parent in enumerate(parents):
        nom_tasks.append(
            {
                **parent,
                "seed": 2111111 + index * 10007,
                "out_json": str(nom_dir / f"{parent['novelty_safe_id']}.json"),
                "pdb_dir": str(pdb_dir),
            }
        )
    print(f"STAGE nominate workers={min(args.workers, len(nom_tasks))}", flush=True)
    nominated = EVO._pool_map(min(args.workers, len(nom_tasks)), nominate_boltz2, nom_tasks)
    failed = [row for row in nominated if row.get("status") != "ok"]
    if failed:
        for row in failed:
            print(f"NOMINATE_ERROR {row.get('novelty_safe_id')}: {row.get('error')}", flush=True)
            if row.get("traceback"):
                print(row["traceback"], flush=True)
        raise SystemExit("提名阶段失败，停止在 FastRelax 之前")
    nominations = {row["novelty_safe_id"]: row for row in nominated}
    for row in nominated:
        row["leaderboard_rank"] = next(
            parent["leaderboard_rank"] for parent in parents if parent["novelty_safe_id"] == row["novelty_safe_id"]
        )
    _write_scan_table(nominations, out_dir / "ng_saturation_approx.csv")
    print("STAGE solublempnn", flush=True)
    mpnn = EVO.design_soluble_mpnn(nominated, out_dir)
    for parent in parents:
        if not parent["ng_scan"]:
            continue
        dirty = [row for row in mpnn.get(parent["novelty_safe_id"], []) if not EVO.chemistry_clean(row["sequence"])]
        if dirty:
            raise SystemExit(f"{parent['novelty_safe_id']} 的 SolubleMPNN 产出了 {len(dirty)} 条含热点序列")
    relax_dir = out_dir / "cache" / "relax"
    relax_tasks = []
    for parent in parents:
        nom = nominations[parent["novelty_safe_id"]]
        pieces = iter_variant_specs(parent, nom, mpnn.get(parent["novelty_safe_id"], []))
        for piece in pieces:
            if parent["ng_scan"] and piece["engine"] != "parent" and not EVO.chemistry_clean(piece["sequence"]):
                raise SystemExit(f"拒绝含热点候选 {piece['design_id']}")
            relax_tasks.append(
                {
                    **piece,
                    "parent_id": parent["novelty_safe_id"],
                    "novelty_safe_id": parent["novelty_safe_id"],
                    "leaderboard_rank": parent["leaderboard_rank"],
                    "struct": parent["struct"],
                    "n_interface": nom["n_interface"],
                    "n_second_shell": nom["n_second_shell"],
                    "out_json": str(relax_dir / f"{piece['design_id']}.json"),
                }
            )
    print(f"STAGE relax n={len(relax_tasks)} workers={args.workers}", flush=True)
    EVO._pool_map(args.workers, EVO.relax_candidate, relax_tasks)
    records = EVO.assemble(parents, nominations, mpnn, relax_dir)
    _mark_perfect(records)
    csv_path = out_dir / "evo_boltz2_ranked.csv"
    fasta_path = out_dir / "evo_boltz2_top_for_esmfold2.fasta"
    elites = EVO.write_outputs(records, csv_path, fasta_path)
    ok = [row for row in records if row.get("status") == "ok"]
    perfect = [row for row in records if row.get("perfect_clean")]
    print(
        f"BOLTZ2_EVO_DONE records={len(records)} ok={len(ok)} elites={len(elites)} "
        f"perfect={len(perfect)} csv={csv_path} fasta={fasta_path}",
        flush=True,
    )
    for parent in parents:
        family = [row for row in records if row.get("novelty_safe_id") == parent["novelty_safe_id"]]
        base = next(row for row in family if row.get("engine") == "parent")
        variants = [row for row in family if row.get("engine") != "parent" and row.get("status") == "ok"]
        perfect_f = [row for row in variants if row.get("perfect_clean")]
        ng_clear = [row for row in variants if row.get("ng_cleared")]
        pool = perfect_f or [row for row in variants if row.get("elite")] or variants
        best = min(pool, key=lambda row: (row["delta_pyr_dG"], -row["delta_pyr_sc_value"], row["n_mutations"])) if pool and base.get("status") == "ok" else None
        print(
            f"REPORT {parent['novelty_safe_id']} parent_dG={base.get('pyr_dG')} parent_sc={base.get('pyr_sc_value')} "
            f"parent_unsat={base.get('pyr_unsat_hbonds')} variants={len(variants)} "
            f"ng_clear={len(ng_clear)} elite={sum(1 for row in variants if row.get('elite'))} perfect={len(perfect_f)}",
            flush=True,
        )
        if best:
            print(
                f"  BEST {best['design_id']} engine={best['engine']} mut={best['mutations']} "
                f"dG={best['pyr_dG']} sc={best['pyr_sc_value']} unsat={best['pyr_unsat_hbonds']} "
                f"ddG={best['delta_pyr_dG']} dSC={best['delta_pyr_sc_value']} dUnsat={best['delta_unsat_hbonds']} "
                f"ident={best['max_known_identity_cov80']} perfect={best['perfect_clean']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
