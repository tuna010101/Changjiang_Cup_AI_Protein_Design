#!/usr/bin/env python3
"""CPU-only directed evolution of six uncovered high-scoring cluster parents.

Same engines as scripts/11 and 12: 19-AA chemistry-hotspot removal when the
parent is not clean, interface saturation, 2–3 site combos, interface
FastDesign, and low-temperature soluble ProteinMPNN. Every survivor, including
the parent, is scored with one paired ref2015 FastRelax.

This process must not see a GPU. Worker count is hard-capped at 24.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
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
ROOT = REMOTE_ROOT if (REMOTE_ROOT / "envs/bindcraft/bin/python").is_file() else LOCAL_ROOT
SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = ROOT / "runs/directed_evo_v2_clusters"
SCAN_AAS = "ADEFGHIKLMNPQRSTVWY"
MAX_WORKERS = 24
N_HOT_SINGLES = 4
N_HOT_DOUBLES = 2
MAX_VARIANTS = 30

# s984769 is not in the ESMFold2 library. The only clean l94 family inside the
# unrested ipSAE>=0.75 pool is s986787; mpnn7 has the highest ipSAE and the
# lowest known identity of that family. The other five are real structures.
PARENTS = [
    {
        "leaderboard_rank": 3,
        "design_id": "il7ra_core_l94_s986787_mpnn7",
        "novelty_safe_id": "il7ra_core_l94_s986787_mpnn7",
        "cluster_note": "real clean l94 substitute for absent s984769_mpnn5",
        "struct_rel": "runs/esmfold2_bindcraft_core/esmfold2/structures/il7ra_core_l94_s986787_mpnn7.cif",
        "focus_unsat": True,
    },
    {
        "leaderboard_rank": 6,
        "design_id": "il7ra_wide_L70_rank_62",
        "novelty_safe_id": "il7ra_wide_L70_rank_62",
        "cluster_note": "v1 cluster 8 member; NG present, remove before evolution",
        "struct_rel": "runs/esmfold2_pxdesign_b2/esmfold2/structures/il7ra_wide_L70_rank_62.cif",
        "focus_unsat": False,
    },
    {
        "leaderboard_rank": 9,
        "design_id": "il7ra_core_l77_s677173_mpnn1",
        "novelty_safe_id": "il7ra_core_l77_s677173_mpnn1",
        "cluster_note": "BindCraft Accepted, not in v1 top50; NG present",
        "struct_rel": "runs/esmfold2_bindcraft_core/esmfold2/structures/il7ra_core_l77_s677173_mpnn1.cif",
        "focus_unsat": False,
    },
    {
        "leaderboard_rank": 19,
        "design_id": "il7ra_core_l92_s505898_mpnn7",
        "novelty_safe_id": "il7ra_core_l92_s505898_mpnn7",
        "cluster_note": "v1 cluster 9 representative",
        "struct_rel": "runs/esmfold2_bindcraft_core/esmfold2/structures/il7ra_core_l92_s505898_mpnn7.cif",
        "focus_unsat": False,
    },
    {
        "leaderboard_rank": 25,
        "design_id": "il7ra_wide_L92_rank_77",
        "novelty_safe_id": "il7ra_wide_L92_rank_77",
        "cluster_note": "v1 cluster 10 representative, chemistry clean",
        "struct_rel": "runs/esmfold2_pxdesign_b2/esmfold2/structures/il7ra_wide_L92_rank_77.cif",
        "focus_unsat": False,
    },
    {
        "leaderboard_rank": 26,
        "design_id": "il7ra_core_l75_s417577_mpnn3",
        "novelty_safe_id": "il7ra_core_l75_s417577_mpnn3",
        "cluster_note": "v1 cluster 11 representative, chemistry clean Accepted",
        "struct_rel": "runs/esmfold2_bindcraft_core/esmfold2/structures/il7ra_core_l75_s417577_mpnn3.cif",
        "focus_unsat": False,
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
    module.SOLUBLE_PT = ROOT / "tools/mosaic/src/mosaic/proteinmpnn/weights/soluble_v_48_020.pt"
    module.N_SURFACE = 6
    module.N_FULL = 6
    module.N_SINGLES = 5
    module.N_COMBOS = 3
    module.N_FASTDESIGN = 6
    return module


EVO = _load_evo()


def hotspot_sites(seq: str) -> list[int]:
    sites: set[int] = set()
    for i in range(len(seq) - 1):
        if seq[i : i + 2] in {"NG", "NS", "DG"}:
            sites.add(i)
            sites.add(i + 1)
    for i in range(len(seq) - 2):
        if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in "ST":
            sites.add(i)
            sites.add(i + 2)
    return sorted(sites)


def _scan_row(pose, binder_idx, parent_seq, parent_dg, mutations, seed):
    trial = pose.clone()
    for local, aa in mutations:
        if aa == "C":
            return None
        EVO._mutate(trial, binder_idx[local], aa)
    seq = EVO._sequence(trial, binder_idx)
    if seq == parent_seq or not EVO.chemistry_clean(seq):
        return None
    centers = [binder_idx[local] for local, _ in mutations]
    EVO._set_seed(seed)
    EVO._pack_neighborhood(trial, centers)
    seq = EVO._sequence(trial, binder_idx)
    if not EVO.chemistry_clean(seq):
        return None
    delta = EVO._approx_dg(trial) - parent_dg
    return {
        "sequence": seq,
        "mutations": EVO.mutation_list(parent_seq, seq),
        "scan_delta_approx_dG": round(delta, 4),
    }


def _hotspot_scan(pose, binder_idx, parent_seq, seed: int) -> tuple[list[dict], list[dict]]:
    sites = hotspot_sites(parent_seq)
    if not sites:
        return [], []
    parent_ref = pose.clone()
    EVO._set_seed(seed)
    EVO._pack_neighborhood(parent_ref, [binder_idx[i] for i in sites])
    parent_dg = EVO._approx_dg(parent_ref)
    print(
        f"  hotspot sites 1-based={[i + 1 for i in sites]} "
        f"parent_approx_dG={parent_dg:.2f}",
        flush=True,
    )
    singles = []
    by_site: dict[int, list[dict]] = {site: [] for site in sites}
    for local in sites:
        wt = parent_seq[local]
        for aa in SCAN_AAS:
            if aa == wt:
                continue
            row = _scan_row(
                pose,
                binder_idx,
                parent_seq,
                parent_dg,
                [(local, aa)],
                seed + (local + 1) * 100 + ord(aa),
            )
            if row is None:
                continue
            row["engine"] = "hotspot_single"
            singles.append(row)
            by_site[local].append(row)
        by_site[local].sort(key=lambda item: item["scan_delta_approx_dG"])
    singles.sort(key=lambda item: (item["scan_delta_approx_dG"], item["mutations"][0]))
    doubles = []
    seen = set()
    if len(sites) == 2:
        left, right = sites
        best_left = by_site[left][:4]
        best_right = by_site[right][:4]
        for row1 in best_left:
            aa1 = row1["mutations"][0][-1]
            for row2 in best_right:
                aa2 = row2["mutations"][0][-1]
                chars = list(parent_seq)
                chars[left] = aa1
                chars[right] = aa2
                if not EVO.chemistry_clean("".join(chars)):
                    continue
                row = _scan_row(
                    pose,
                    binder_idx,
                    parent_seq,
                    parent_dg,
                    [(left, aa1), (right, aa2)],
                    seed + 8000 + ord(aa1) * 40 + ord(aa2),
                )
                if row is None or row["sequence"] in seen:
                    continue
                seen.add(row["sequence"])
                row["engine"] = "hotspot_double"
                doubles.append(row)
        doubles.sort(key=lambda item: (item["scan_delta_approx_dG"], item["mutations"][0]))
    kept = singles[:N_HOT_SINGLES] + doubles[:N_HOT_DOUBLES]
    print(
        f"  hotspot singles={len(singles)} doubles={len(doubles)} keep={len(kept)} "
        f"best={kept[0]['scan_delta_approx_dG'] if kept else 'NA'}",
        flush=True,
    )
    table = [{**row, "kind": "single"} for row in singles]
    kept_seq = {row["sequence"] for row in kept}
    for row in doubles:
        table.append({**row, "kind": "double", "kept_for_relax": row["sequence"] in kept_seq})
    return kept, table


def nominate_v2(task: dict) -> dict:
    started = time.perf_counter()
    out_path = Path(task["out_json"])
    cached = EVO._load_json(out_path)
    if cached is not None and cached.get("status") == "ok" and cached.get("candidates"):
        print(f"NOMINATE cache {task['novelty_safe_id']}", flush=True)
        return cached
    record = {
        "schema": EVO.SCHEMA,
        "status": "error",
        "novelty_safe_id": task["novelty_safe_id"],
        "design_id": task["design_id"],
        "error": None,
    }
    try:
        import pyrosetta

        print(f"NOMINATE start {task['novelty_safe_id']}", flush=True)
        pose = pyrosetta.pose_from_file(task["struct"])
        target_idx, binder_idx, target_chain, binder_chain = EVO._chain_indices(pose)
        if len(target_idx) != 219:
            raise RuntimeError(f"靶点长度 {len(target_idx)} != 219")
        if not (40 <= len(binder_idx) <= 100):
            raise RuntimeError(f"binder 长度 {len(binder_idx)} 不在 40–100")
        parent_seq = EVO._sequence(pose, binder_idx)
        hot = EVO.chem_hotspots(parent_seq)
        if hot["cys_count"] != 0:
            raise RuntimeError(f"母株含 Cys: {hot}")
        interface = EVO._contacting(pose, binder_idx, target_idx, EVO.CONTACT_A)
        if len(interface) < 5:
            raise RuntimeError(f"界面接触残基只有 {len(interface)} 个")
        shell = EVO._second_shell(pose, binder_idx, interface, EVO.SECOND_SHELL_A)
        hot_rows, hot_table = _hotspot_scan(pose, binder_idx, parent_seq, task["seed"] + 17)
        if hot["chem_hotspot_count"] and not hot_rows:
            raise RuntimeError(f"热点未能清掉: {hot}")
        # Interface SSM / FastDesign must start from a chemistry-clean sequence.
        # Otherwise every point mutant still carries the parental NG/NS/DG site.
        design_pose = pose
        design_seq = parent_seq
        if hot_rows:
            design_pose = pose.clone()
            EVO._thread_sequence(design_pose, binder_idx, hot_rows[0]["sequence"])
            design_seq = EVO._sequence(design_pose, binder_idx)
            if not EVO.chemistry_clean(design_seq):
                raise RuntimeError("最佳去热点序列仍不洁净")
            print(
                f"  clean backbone {task['novelty_safe_id']} via {','.join(hot_rows[0]['mutations'])}",
                flush=True,
            )
        scanned = EVO._scan_parent(design_pose, binder_idx, interface, task["seed"])
        picked = EVO._pick_ssm_and_combos(
            design_pose, binder_idx, scanned, design_seq, task["seed"] + 97
        )
        design_positions = interface + [i for i in shell if i not in set(interface)]
        repack_binder = [i for i in binder_idx if i not in set(design_positions)]
        designs = []
        seen = {parent_seq, design_seq} | {row["sequence"] for row in hot_rows + picked}
        attempt = 0
        while len(designs) < EVO.N_FASTDESIGN and attempt < 12:
            attempt += 1
            seq = EVO._run_fastdesign(
                design_pose,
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
        exposed = EVO._exposed_binder(design_pose, binder_idx, set(interface))
        for row in picked + designs:
            row["mutations"] = EVO.mutation_list(parent_seq, row["sequence"])
        pdb_dir = Path(task["pdb_dir"])
        pdb_dir.mkdir(parents=True, exist_ok=True)
        pdb_path = pdb_dir / f"{task['novelty_safe_id']}.pdb"
        design_pose.dump_pdb(str(pdb_path))
        candidates = hot_rows + picked + designs
        dirty = [row["sequence"] for row in candidates if not EVO.chemistry_clean(row["sequence"])]
        if dirty:
            raise RuntimeError(f"产生了 {len(dirty)} 条未清除热点的候选")
        record.update(
            {
                "status": "ok",
                "error": None,
                "target_chain": target_chain,
                "binder_chain": binder_chain,
                "parent_sequence": parent_seq,
                "parent_hotspots": hot,
                "hotspot_sites_1based": [i + 1 for i in hotspot_sites(parent_seq)],
                "target_sequence": EVO._sequence(pose, target_idx),
                "n_interface": len(interface),
                "n_second_shell": len(shell),
                "interface_pdb": [EVO._pdb_token(pose, i) for i in interface],
                "exposed_noncontact_pdb": [EVO._pdb_token(pose, i) for i in exposed],
                "pdb_path": str(pdb_path),
                "candidates": candidates,
                "hot_table": hot_table,
                "n_hot": len(hot_rows),
                "n_fastdesign": len(designs),
                "elapsed_sec": round(time.perf_counter() - started, 1),
            }
        )
        print(
            f"NOMINATE done {task['novelty_safe_id']} iface={len(interface)} shell={len(shell)} "
            f"hot={len(hot_rows)} picked={len(picked)} fd={len(designs)} exposed={len(exposed)} "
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
        "hotspot_single": "hot",
        "hotspot_double": "hot2",
        "pyrosetta_ssm": "ssm",
        "pyrosetta_combo": "combo",
        "pyrosetta_fastdesign": "fd",
    }
    counters: dict[str, int] = {}
    for cand in nom["candidates"]:
        engine = cand["engine"]
        counters[engine] = counters.get(engine, 0) + 1
        specs.append(
            {
                "design_id": f"{parent['novelty_safe_id']}__{prefix[engine]}_{counters[engine]}",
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
    parent_row = specs[0]
    variants = specs[1:]
    if len(variants) > MAX_VARIANTS:
        order = {
            "hotspot_single": 0,
            "hotspot_double": 1,
            "pyrosetta_ssm": 2,
            "pyrosetta_combo": 3,
            "pyrosetta_fastdesign": 4,
            "solublempnn_surface": 5,
            "solublempnn_full": 6,
        }
        variants = sorted(variants, key=lambda row: order.get(row["engine"], 9))[:MAX_VARIANTS]
    return [parent_row] + variants


def _parent_paths() -> list[dict]:
    rows = []
    search_roots = [LOCAL_ROOT, ROOT, Path("/root/autodl-cloud/changjiang_sync/directed_evo_v2_parents")]
    for parent in PARENTS:
        struct = None
        for base in search_roots:
            candidate = base / parent["struct_rel"] if base != search_roots[-1] else base / f"{parent['design_id']}.cif"
            if candidate.is_file():
                struct = candidate
                break
        if struct is None:
            raise SystemExit(f"缺少 ESMFold2 结构: {parent['design_id']}")
        rows.append({**parent, "struct": str(struct)})
    return rows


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
        print(
            f"SMOKE {parent['design_id']} target={target_chain}:{len(target_idx)} "
            f"binder={binder_chain}:{len(binder_idx)} hot={hot} sites={[i+1 for i in hotspot_sites(seq)]}",
            flush=True,
        )
        if len(target_idx) != 219 or hot["cys_count"] != 0:
            return 1
    print("SMOKE_OK", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="6 个未覆盖高分簇的本地定向进化（CPU，最多 24 核）")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", None):
        raise SystemExit("CUDA_VISIBLE_DEVICES 非空，拒绝启动")
    if args.workers < 1 or args.workers > MAX_WORKERS:
        raise SystemExit(f"workers 必须在 1–{MAX_WORKERS}，收到 {args.workers}")
    if not EVO.DALPHABALL.is_file():
        raise SystemExit(f"缺少 DAlphaBall: {EVO.DALPHABALL}")
    n_known = 0
    from check_novelty import read_fasta

    for fasta in sorted(EVO.NOVELTY_DIR.glob("*.fasta")):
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
        json.dumps(
            {
                "workers": args.workers,
                "nproc": os.cpu_count(),
                "cuda": "",
                "note": "il7ra_core_l94_s984769_mpnn5 is absent; using real clean l94 il7ra_core_l94_s986787_mpnn7",
                "parents": parents,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"PARENTS n={len(parents)} workers={args.workers} nproc={os.cpu_count()} cuda='' jax=cpu",
        flush=True,
    )
    nom_dir = out_dir / "cache" / "nominate"
    pdb_dir = out_dir / "parent_pdb"
    nom_tasks = []
    for index, parent in enumerate(parents):
        nom_tasks.append(
            {
                **parent,
                "seed": 3111111 + index * 10007,
                "out_json": str(nom_dir / f"{parent['novelty_safe_id']}.json"),
                "pdb_dir": str(pdb_dir),
            }
        )
    print(f"STAGE nominate workers={min(args.workers, len(nom_tasks))}", flush=True)
    nominated = EVO._pool_map(min(args.workers, len(nom_tasks)), nominate_v2, nom_tasks)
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
    print("STAGE solublempnn", flush=True)
    EVO.iter_variant_specs = iter_variant_specs
    mpnn = EVO.design_soluble_mpnn(nominated, out_dir)
    relax_dir = out_dir / "cache" / "relax"
    relax_tasks = []
    for parent in parents:
        nom = nominations[parent["novelty_safe_id"]]
        pieces = iter_variant_specs(parent, nom, mpnn.get(parent["novelty_safe_id"], []))
        n_var = sum(1 for piece in pieces if piece["engine"] != "parent")
        print(f"  QUEUE {parent['novelty_safe_id']} variants={n_var}", flush=True)
        for piece in pieces:
            if piece["engine"] != "parent" and not EVO.chemistry_clean(piece["sequence"]):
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
    csv_path = out_dir / "evo_v2_ranked.csv"
    fasta_path = out_dir / "evo_v2_top_for_esmfold2.fasta"
    elites = EVO.write_outputs(records, csv_path, fasta_path)
    ok = [row for row in records if row.get("status") == "ok"]
    print(
        f"V2_EVO_DONE records={len(records)} ok={len(ok)} elites={len(elites)} csv={csv_path} fasta={fasta_path}",
        flush=True,
    )
    for parent in parents:
        family = [row for row in records if row.get("novelty_safe_id") == parent["novelty_safe_id"]]
        base = next(row for row in family if row.get("engine") == "parent")
        elites_f = [row for row in family if row.get("elite")]
        pool = elites_f or [
            row for row in family if row.get("engine") != "parent" and row.get("status") == "ok" and row.get("safety_pass") and row.get("chem_hotspot_count") == 0
        ]
        best = None
        if pool and base.get("status") == "ok":
            best = min(pool, key=lambda row: (row["pyr_dG"], -row["pyr_sc_value"], row["pyr_unsat_hbonds"], row["n_mutations"]))
        print(
            f"REPORT {parent['novelty_safe_id']} parent_dG={base.get('pyr_dG')} parent_sc={base.get('pyr_sc_value')} "
            f"parent_unsat={base.get('pyr_unsat_hbonds')} parent_ident={base.get('max_known_identity_cov80')} "
            f"elite={len(elites_f)}",
            flush=True,
        )
        if best:
            print(
                f"  BEST {best['design_id']} engine={best['engine']} mut={best['mutations']} n={best['n_mutations']} "
                f"dG={best['pyr_dG']} sc={best['pyr_sc_value']} unsat={best['pyr_unsat_hbonds']} "
                f"ident={best['max_known_identity_cov80']} elite={best['elite']}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
