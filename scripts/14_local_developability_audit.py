#!/usr/bin/env python3
"""纯 CPU 单体可开发性 / 聚集审计。

对复合物 PDB 的 binder 链（默认 B）做一次 ref2015 FastRelax，再计算：

- monomer_ref2015_per_res：松弛后 ref2015 总分 / 残基数，越低越稳定
- monomer_sap_total / monomer_sap_per_res / monomer_sap_max_res：
  PyRosetta SapScoreMetric 与 PerResidueSapScoreMetric 的最大残基热点
- packstat：core.scoring.packstat.compute_packing_score(pose, oversample=0)，
  固定随机种子，核心紧密度，越高越紧
- monomer_buried_unsat：单体埋藏未饱和重原子氢键数
  （BuriedUnsatHbonds，use_ddG_style=false，不是界面 Δ）
- surface_hydrophobic_frac：SasaCalc 疏水 SASA / 总 SASA
- net_charge_pH74、gravy、max_hydro_run：与 scripts/ipsae_utils.py 相同定义
- pI：与 scripts/11_local_directed_evolution.py 相同的 Bjellqvist 括号
- instability_index：Biopython Guruprasad 不稳定性指数

序列指标用湿实验表里的序列。结构指标用链 B 单体松弛后的坐标。
可选调用独立环境里的 aggrescan3D（静态模式，不调用 FoldX）。装不上或
两分钟内跑不完 42 株则跳过，不把空结果写成 0。

严禁 GPU：进程启动时把 CUDA_VISIBLE_DEVICES 置空，不 import torch。
并发硬上限 32，默认 24。必须用带 pyrosetta 的解释器启动，例如::

  CUDA_VISIBLE_DEVICES="" envs/bindcraft/bin/python \\
    scripts/14_local_developability_audit.py --workers 24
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

# 在任何科学库之前关掉 GPU 可见性。spawn 出的子进程会重新 import 本文件。
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

ROOT = Path("/root/autodl-tmp/changjiang")
MAX_WORKERS = 32
SCHEMA_VERSION = 1
RNG_SEED = 1111111
HYDROPHOBIC = set("ILVFWYM")  # 与 ipsae_utils.compute_sequence_developability 一致，不含 A
KD_SCALE = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5, "M": 1.9, "A": 1.8,
    "G": -0.4, "T": -0.7, "S": -0.8, "W": -0.9, "Y": -1.3, "P": -1.6,
    "H": -3.2, "E": -3.5, "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

STRUCT_FIELDS = (
    "monomer_ref2015_total",
    "monomer_ref2015_per_res",
    "monomer_sap_total",
    "monomer_sap_per_res",
    "monomer_sap_max_res",
    "packstat",
    "monomer_buried_unsat",
    "surface_hydrophobic_frac",
    "relax_ca_rms",
    "binder_nres",
    "structure_sequence",
    "elapsed_sec",
)
SEQ_FIELDS = (
    "net_charge_pH74",
    "pI",
    "gravy",
    "instability_index",
    "max_hydro_run",
)
A3D_FIELDS = ("a3d_avg_score", "a3d_max_score", "a3d_total_score")
METRIC_FIELDS = (
    "monomer_ref2015_per_res",
    "monomer_sap_total",
    "monomer_sap_per_res",
    "monomer_sap_max_res",
    "packstat",
    "monomer_buried_unsat",
    "surface_hydrophobic_frac",
    *SEQ_FIELDS,
    *A3D_FIELDS,
)

DEFINITIONS = {
    "monomer_ref2015_per_res": "单体 FastRelax 后 ref2015 总分/残基；越低越稳定",
    "monomer_sap_total": "SapScoreMetric 全长总和；越高越容易聚集",
    "monomer_sap_per_res": "SAP 总和/残基",
    "monomer_sap_max_res": "单残基 SAP 最大值，聚集热点",
    "packstat": "Rosetta packstat oversample=0，固定种子；越高核心越紧",
    "monomer_buried_unsat": "单体埋藏未饱和极性重原子数（非界面 ddG）",
    "surface_hydrophobic_frac": "SasaCalc 疏水 SASA/总 SASA",
    "net_charge_pH74": "K+R+0.1*H-D-E，与 ipsae_utils 相同",
    "pI": "Bjellqvist 等电点，搜索区间 [1,14]",
    "gravy": "Kyte-Doolittle 均值；越高越疏水",
    "instability_index": "Guruprasad 指数（Biopython）；>40 通常视为不稳定",
    "max_hydro_run": "最长连续疏水段，字母表 ILVFWYM",
    "a3d_avg_score": "Aggrescan3D 残基分均值",
    "a3d_max_score": "Aggrescan3D 残基分最大值",
    "a3d_total_score": "Aggrescan3D 残基分总和",
}

CSV_FIELDS = (
    "design_id",
    "binder_chain",
    "binder_nres",
    "sequence",
    "structure_sequence",
    "sequence_match",
    *STRUCT_FIELDS[:8],
    *SEQ_FIELDS,
    *A3D_FIELDS,
    "relax_ca_rms",
    "elapsed_sec",
    "orig_binder",
    "adaptyv_binder",
    "adaptyv_kd_nM",
    "contrast_group",
    "status",
    "error",
    "a3d_status",
    "a3d_error",
    "monomer_pdb",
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


def _round(value, digits):
    number = _finite(value)
    if number is None:
        return None
    return round(number, digits)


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


def _as_bool(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "t", "yes"}


def isoelectric_point(seq: str) -> float:
    """Bjellqvist pI，括号与 scripts/11_local_directed_evolution.py 相同。"""
    if not seq:
        return float("nan")
    pos_pk = {"K": 10.0, "R": 12.0, "H": 5.98}
    neg_pk = {"D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}
    pk_n = {"A": 7.59, "M": 7.0, "S": 6.93, "P": 8.36, "T": 6.82, "V": 7.44, "E": 7.7}
    pk_c = {"D": 4.55, "E": 4.75}
    nterm = pk_n.get(seq[0], 7.5)
    cterm = pk_c.get(seq[-1], 3.55)
    counts = {aa: seq.count(aa) for aa in "KRHDECY"}

    def charge(ph: float) -> float:
        positive = 1.0 / (10 ** (ph - nterm) + 1.0)
        for aa, pka in pos_pk.items():
            positive += counts[aa] / (10 ** (ph - pka) + 1.0)
        negative = 1.0 / (10 ** (cterm - ph) + 1.0)
        for aa, pka in neg_pk.items():
            negative += counts[aa] / (10 ** (pka - ph) + 1.0)
        return positive - negative

    lo, hi = 1.0, 14.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if charge(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def max_hydro_run(seq: str) -> int:
    best = 0
    current = 0
    for aa in seq:
        if aa in HYDROPHOBIC:
            current += 1
            if current > best:
                best = current
        else:
            current = 0
    return best


def sequence_metrics(seq: str) -> dict:
    from Bio.SeqUtils.ProtParam import ProteinAnalysis

    seq = "".join(str(seq).split()).upper()
    length = max(1, len(seq))
    net = seq.count("K") + seq.count("R") + 0.1 * seq.count("H") - seq.count("D") - seq.count("E")
    gravy = sum(KD_SCALE.get(aa, 0.0) for aa in seq) / length
    instability = float(ProteinAnalysis(seq).instability_index()) if len(seq) >= 2 else float("nan")
    return {
        "net_charge_pH74": round(net, 2),
        "pI": round(isoelectric_point(seq), 4),
        "gravy": round(gravy, 4),
        "instability_index": round(instability, 4),
        "max_hydro_run": max_hydro_run(seq),
    }


def load_ground_truth(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            design_id = row["design_id"].strip()
            kd = row.get("adaptyv_kd_nM", "")
            rows[design_id] = {
                "design_id": design_id,
                "sequence": "".join(row["sequence"].split()).upper(),
                "orig_binder": _as_bool(row.get("orig_binder")),
                "adaptyv_binder": (row.get("adaptyv_binder") or "").strip().lower(),
                "adaptyv_kd_nM": kd.strip() if isinstance(kd, str) else kd,
            }
    return rows


def contrast_group(orig_binder: bool, adaptyv_binder: str) -> str:
    if adaptyv_binder == "strong":
        return "strong_tp"
    if orig_binder and adaptyv_binder == "none":
        return "static_fp"
    return "other"


def list_pdbs(struct_dir: Path) -> dict[str, Path]:
    if not struct_dir.is_dir():
        raise SystemExit(f"结构目录不存在: {struct_dir}")
    found = {}
    for path in struct_dir.iterdir():
        if path.is_file() and path.suffix.lower() == ".pdb":
            found[path.stem] = path
    return found


def cache_is_usable(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("schema_version") != SCHEMA_VERSION or payload.get("status") != "ok":
        return None
    for key in STRUCT_FIELDS:
        if payload.get(key) is None:
            return None
    return payload


def _worker_init(dalphaball: str) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        os.nice(5)
    except OSError:
        pass
    global _SFX, _BUNS
    import pyrosetta
    from pyrosetta.rosetta.protocols.rosetta_scripts import XmlObjects

    pyrosetta.init(
        "-mute all -ignore_unrecognized_res true -load_PDB_components false "
        "-multithreading:total_threads 1 -constant_seed "
        f"-jran {RNG_SEED} -holes:dalphaball {dalphaball}",
        silent=True,
    )
    _SFX = pyrosetta.create_score_function("ref2015")
    if _SFX.get_name() != "ref2015":
        raise RuntimeError(f"打分函数不是 ref2015: {_SFX.get_name()}")
    xml = """
<ROSETTASCRIPTS>
  <SCOREFXNS>
    <ScoreFunction name="ref2015" weights="ref2015"/>
  </SCOREFXNS>
  <FILTERS>
    <BuriedUnsatHbonds name="buns" report_all_heavy_atom_unsats="true" scorefxn="ref2015"
      ignore_surface_res="true" use_ddG_style="false" dalphaball_sasa="1"
      probe_radius="1.1" burial_cutoff="0.2" confidence="0"/>
  </FILTERS>
  <PROTOCOLS>
    <Add filter_name="buns"/>
  </PROTOCOLS>
</ROSETTASCRIPTS>
""".strip()
    _BUNS = XmlObjects.create_from_string(xml).get_filter("buns")


def _extract_chain(pose, chain_id: str):
    matches = []
    for part in pose.split_by_chain():
        info = part.pdb_info()
        if info is None:
            continue
        if str(info.chain(1)).strip() == chain_id:
            matches.append(part)
    if len(matches) != 1:
        raise RuntimeError(f"链 {chain_id} 匹配到 {len(matches)} 段，期望 1")
    monomer = matches[0]
    for index in range(1, monomer.total_residue() + 1):
        if not monomer.residue(index).is_protein():
            raise RuntimeError(f"链 {chain_id} 第 {index} 位不是蛋白残基")
    return monomer


def _sequence(pose) -> str:
    return "".join(pose.residue(i).name1() for i in range(1, pose.total_residue() + 1))


def _relax_monomer(pose, scorefxn) -> float:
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
    return float(pyrosetta.rosetta.core.scoring.CA_rmsd(start, pose))


def _score_monomer(pose) -> dict:
    import pyrosetta
    from pyrosetta.rosetta.core.pack.guidance_scoreterms.sap import (
        PerResidueSapScoreMetric,
        SapScoreMetric,
    )
    from pyrosetta.rosetta.core.scoring.packstat import compute_packing_score
    from pyrosetta.rosetta.core.scoring.sasa import SasaCalc

    pyrosetta.rosetta.basic.random.init_random_generators(RNG_SEED, "mt19937")
    nres = int(pose.total_residue())
    total = float(_SFX(pose))
    sap_total = float(SapScoreMetric().calculate(pose))
    per = PerResidueSapScoreMetric().calculate(pose)
    per_values = [float(value) for value in per.values()]
    if not per_values:
        raise RuntimeError("PerResidueSapScoreMetric 没有返回残基")
    calc = SasaCalc()
    calc.calculate(pose)
    sasa = float(calc.get_total_sasa())
    hsasa = float(calc.get_total_hsasa())
    if sasa <= 1e-6:
        hydro_frac = None
    else:
        hydro_frac = hsasa / sasa
    return {
        "binder_nres": nres,
        "structure_sequence": _sequence(pose),
        "monomer_ref2015_total": _round(total, 4),
        "monomer_ref2015_per_res": _round(total / nres, 4),
        "monomer_sap_total": _round(sap_total, 4),
        "monomer_sap_per_res": _round(sap_total / nres, 4),
        "monomer_sap_max_res": _round(max(per_values), 4),
        "packstat": _round(compute_packing_score(pose, 0), 4),
        "monomer_buried_unsat": _round(_BUNS.report_sm(pose), 4),
        "surface_hydrophobic_frac": _round(hydro_frac, 4),
    }


def _score_one(task: dict) -> dict:
    started = time.perf_counter()
    design_id = task["design_id"]
    cache_path = Path(task["cache_path"])
    cached = cache_is_usable(cache_path)
    if cached is not None:
        cached["cache_hit"] = True
        print(f"CACHE {design_id}", flush=True)
        return cached
    record = {
        "schema_version": SCHEMA_VERSION,
        "design_id": design_id,
        "struct_file": task["struct_file"],
        "binder_chain": task["binder_chain"],
        "status": "error",
        "error": None,
        "protocol": (
            "extract chain; FastRelax repeats=1 max_iter=200 coord_constraint "
            "bb+chi lbfgs_armijo_nonmonotone; ref2015; SapScoreMetric; "
            "packstat oversample=0 seed=1111111; BuriedUnsatHbonds absolute "
            "burial_cutoff=0.2; SasaCalc hsasa/sasa"
        ),
    }
    try:
        import pyrosetta

        pyrosetta.rosetta.basic.random.init_random_generators(RNG_SEED, "mt19937")
        pose = pyrosetta.pose_from_file(task["struct_file"])
        monomer = _extract_chain(pose, task["binder_chain"])
        before = _sequence(monomer)
        ca_rms = _relax_monomer(monomer, _SFX)
        after = _sequence(monomer)
        if after != before:
            raise RuntimeError("FastRelax 改写了单体序列")
        metrics = _score_monomer(monomer)
        monomer_path = Path(task["monomer_dir"]) / f"{design_id}.pdb"
        monomer_path.parent.mkdir(parents=True, exist_ok=True)
        monomer.dump_pdb(str(monomer_path))
        record.update(metrics)
        record["relax_ca_rms"] = _round(ca_rms, 4)
        record["elapsed_sec"] = round(time.perf_counter() - started, 1)
        record["monomer_pdb"] = str(monomer_path)
        record["status"] = "ok"
        record["error"] = None
        print(
            f"OK {design_id} nres={record['binder_nres']} "
            f"E/res={record['monomer_ref2015_per_res']:.3f} "
            f"sap_max={record['monomer_sap_max_res']:.3f} "
            f"pack={record['packstat']:.3f} "
            f"bun={record['monomer_buried_unsat']:.1f} "
            f"{record['elapsed_sec']}s",
            flush=True,
        )
    except Exception as exc:  # noqa: BLE001 - 单株失败不能拖垮整批
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
        record["elapsed_sec"] = round(time.perf_counter() - started, 1)
        print(f"FAIL {design_id}: {record['error']}", flush=True)
    _atomic_write_json(cache_path, record)
    return record


def _label(row: dict, contrast: str):
    adaptyv = row.get("adaptyv_binder")
    orig = bool(row.get("orig_binder"))
    if contrast == "strong_vs_static_fp":
        if adaptyv == "strong":
            return 1
        if orig and adaptyv == "none":
            return 0
        return None
    if contrast == "orig_strong_vs_static_fp":
        if orig and adaptyv == "strong":
            return 1
        if orig and adaptyv == "none":
            return 0
        return None
    raise KeyError(contrast)


def _auc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    wins = 0.0
    for left in pos:
        for right in neg:
            if left > right:
                wins += 1.0
            elif left == right:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _spearman(scores: list[float], labels: list[int]):
    if len(scores) < 3 or len(set(scores)) < 2 or len(set(labels)) < 2:
        return None, None
    from scipy.stats import spearmanr

    result = spearmanr(scores, labels)
    rho = _finite(result.statistic)
    pvalue = _finite(result.pvalue)
    return rho, pvalue


def calibrate(rows: list[dict]) -> list[dict]:
    output = []
    contrasts = (
        ("strong_vs_static_fp", True, "强结合(adaptyv=strong) vs 静态假阳性(orig_binder 且 adaptyv=none)"),
        ("orig_strong_vs_static_fp", False, "orig_binder 且 strong vs 同一组静态假阳性"),
    )
    for metric in METRIC_FIELDS:
        for contrast, primary, description in contrasts:
            paired = []
            for row in rows:
                label = _label(row, contrast)
                value = _finite(row.get(metric))
                if label is None or value is None:
                    continue
                paired.append((value, label))
            pos = [value for value, label in paired if label == 1]
            neg = [value for value, label in paired if label == 0]
            auc = _auc(pos, neg)
            rho, pvalue = _spearman(
                [value for value, _ in paired],
                [label for _, label in paired],
            )
            output.append(
                {
                    "metric": metric,
                    "contrast": contrast,
                    "primary": primary,
                    "description": description,
                    "definition": DEFINITIONS[metric],
                    "n_pos": len(pos),
                    "n_neg": len(neg),
                    "auc_high_means_strong": None if auc is None else round(auc, 4),
                    "auc_low_means_strong": None if auc is None else round(1.0 - auc, 4),
                    "spearman_r": None if rho is None else round(rho, 4),
                    "spearman_p": None if pvalue is None else round(pvalue, 4),
                    "mean_strong": None if not pos else round(statistics.fmean(pos), 4),
                    "mean_static_fp": None if not neg else round(statistics.fmean(neg), 4),
                    "median_strong": None if not pos else round(statistics.median(pos), 4),
                    "median_static_fp": None if not neg else round(statistics.median(neg), 4),
                }
            )
    return output


def _parse_a3d_csv(path: Path) -> dict | None:
    if not path.is_file():
        return None
    scores = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "score" not in reader.fieldnames:
            return None
        for row in reader:
            value = _finite(row.get("score"))
            if value is None:
                continue
            scores.append(value)
    if not scores:
        return None
    return {
        "a3d_avg_score": round(sum(scores) / len(scores), 4),
        "a3d_max_score": round(max(scores), 4),
        "a3d_total_score": round(sum(scores), 4),
        "a3d_nres": len(scores),
    }


def _run_aggrescan(executable: str, pdb: Path, work_dir: Path, timeout: float) -> tuple[dict | None, str | None]:
    import subprocess

    if work_dir.exists():
        # 静态模式会拒绝覆盖已有 output.pdb。每次用干净目录。
        import shutil

        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    cmd = [executable, "-i", str(pdb), "-w", str(work_dir), "-v", "1"]
    try:
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
    except subprocess.TimeoutExpired as exc:
        return None, f"TimeoutExpired: {exc}"
    except OSError as exc:
        return None, f"{type(exc).__name__}: {exc}"
    parsed = _parse_a3d_csv(work_dir / "A3D.csv")
    if completed.returncode != 0 or parsed is None:
        tail = (completed.stderr or completed.stdout or "").strip().splitlines()
        detail = " | ".join(tail[-8:])[:800]
        return None, f"returncode={completed.returncode} {detail}".strip()
    return parsed, None


def run_a3d(executable: str, jobs: list[tuple[str, Path]], out_dir: Path, budget_sec: float) -> tuple[dict, str | None]:
    """全部在 budget_sec 内成功才保留分数。否则整批丢弃并返回原因。"""
    if not jobs:
        return {}, "没有单体 PDB 可跑 Aggrescan3D"
    started = time.perf_counter()
    collected = {}
    for index, (design_id, pdb) in enumerate(jobs, start=1):
        remaining = budget_sec - (time.perf_counter() - started)
        if remaining <= 1.0:
            return {}, (
                f"Aggrescan3D 在 {budget_sec:.0f}s 预算内没有跑完 {len(jobs)} 株"
                f"（完成 {index - 1}/{len(jobs)} 后超时），按要求不并入部分结果"
            )
        parsed, error = _run_aggrescan(
            executable,
            pdb,
            out_dir / design_id,
            timeout=remaining,
        )
        if error or parsed is None:
            return {}, f"{design_id}: {error or '没有 A3D.csv'}"
        collected[design_id] = parsed
        print(
            f"A3D {design_id} avg={parsed['a3d_avg_score']:.3f} "
            f"max={parsed['a3d_max_score']:.3f}",
            flush=True,
        )
    elapsed = time.perf_counter() - started
    if len(collected) != len(jobs):
        return {}, f"Aggrescan3D 只完成 {len(collected)}/{len(jobs)}"
    print(f"A3D batch {len(collected)} designs in {elapsed:.1f}s", flush=True)
    return collected, None


def _blank_a3d() -> dict:
    return {key: None for key in A3D_FIELDS}


def assemble_rows(truth: dict[str, dict], structural: dict[str, dict], a3d: dict, a3d_error: str | None) -> list[dict]:
    rows = []
    for design_id in sorted(truth, key=_design_sort_key):
        meta = truth[design_id]
        struct = structural.get(design_id) or {}
        seq = sequence_metrics(meta["sequence"])
        structure_sequence = struct.get("structure_sequence") or ""
        a3d_row = a3d.get(design_id) or {}
        status = struct.get("status") or "missing_structure"
        row = {
            "design_id": design_id,
            "binder_chain": struct.get("binder_chain") or "B",
            "binder_nres": struct.get("binder_nres"),
            "sequence": meta["sequence"],
            "structure_sequence": structure_sequence,
            "sequence_match": bool(structure_sequence) and structure_sequence == meta["sequence"],
            "relax_ca_rms": struct.get("relax_ca_rms"),
            "elapsed_sec": struct.get("elapsed_sec"),
            "orig_binder": meta["orig_binder"],
            "adaptyv_binder": meta["adaptyv_binder"],
            "adaptyv_kd_nM": meta["adaptyv_kd_nM"],
            "contrast_group": contrast_group(meta["orig_binder"], meta["adaptyv_binder"]),
            "status": status,
            "error": struct.get("error"),
            "monomer_pdb": struct.get("monomer_pdb") or "",
            "a3d_status": "ok" if design_id in a3d else ("skipped" if a3d_error else ""),
            "a3d_error": "" if design_id in a3d else (a3d_error or ""),
        }
        for key in STRUCT_FIELDS[:8]:
            row[key] = struct.get(key)
        row.update(seq)
        if design_id in a3d:
            row.update({key: a3d_row.get(key) for key in A3D_FIELDS})
        else:
            row.update(_blank_a3d())
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fields})
    temporary.replace(path)


def _print_calibration(rows: list[dict], stats: list[dict]) -> None:
    counts = {}
    for row in rows:
        counts[row["contrast_group"]] = counts.get(row["contrast_group"], 0) + 1
    ok = sum(row["status"] == "ok" for row in rows)
    matched = sum(bool(row["sequence_match"]) for row in rows)
    print(f"structures_ok={ok}/{len(rows)} sequence_match={matched}/{len(rows)} groups={counts}", flush=True)
    print("primary contrast AUC (high score => strong). auc_low_means_strong = 1-AUC", flush=True)
    for item in stats:
        if not item["primary"]:
            continue
        print(
            f"{item['metric']:28s} n={item['n_pos']}/{item['n_neg']} "
            f"AUC={item['auc_high_means_strong']} low_better_AUC={item['auc_low_means_strong']} "
            f"rho={item['spearman_r']} p={item['spearman_p']} "
            f"mean_strong={item['mean_strong']} mean_fp={item['mean_static_fp']}",
            flush=True,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="纯 CPU 单体可开发性审计（盲测标定）")
    parser.add_argument(
        "--struct-dir",
        type=Path,
        default=ROOT / "runs/blind_42/pyrosetta_protenix_relaxed/relaxed",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=ROOT / "data/benchmark/blind_42_ground_truth.csv",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=ROOT / "runs/blind_42/developability_blind42.csv",
    )
    parser.add_argument("--calibration-csv", type=Path, default=None)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT / "runs/blind_42/developability_cache",
    )
    parser.add_argument(
        "--monomer-dir",
        type=Path,
        default=ROOT / "runs/blind_42/developability_monomers",
    )
    parser.add_argument(
        "--dalphaball",
        type=Path,
        default=ROOT / "tools/BindCraft/functions/DAlphaBall.gcc",
    )
    parser.add_argument("--binder-chain", default="B")
    parser.add_argument("--only", default="", help="逗号分隔的 design_id。缓存仍写入，正式汇总不要用这个过滤。")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--a3d-executable", default="", help="aggrescan 控制台脚本的绝对路径")
    parser.add_argument("--a3d-budget-sec", type=float, default=120.0)
    parser.add_argument("--a3d-skip-reason", default="")
    parser.add_argument("--a3d-work-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        raise SystemExit(f"workers 必须在 1..{MAX_WORKERS}，收到 {args.workers}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {""}:
        raise SystemExit("CUDA_VISIBLE_DEVICES 必须为空，本脚本拒绝在可见 GPU 上运行")
    dalphaball = args.dalphaball.resolve()
    if not dalphaball.is_file():
        raise SystemExit(f"找不到 DAlphaBall: {dalphaball}")
    truth = load_ground_truth(args.ground_truth)
    if args.only.strip():
        wanted = {item.strip() for item in args.only.split(",") if item.strip()}
        truth = {key: value for key, value in truth.items() if key in wanted}
        missing_ids = sorted(wanted - set(truth), key=_design_sort_key)
        if missing_ids:
            raise SystemExit(f"--only 里有未知 design_id: {', '.join(missing_ids)}")
    pdbs = list_pdbs(args.struct_dir)
    missing = sorted(set(truth) - set(pdbs), key=_design_sort_key)
    if missing:
        print(f"WARNING 缺少 PDB: {', '.join(missing)}", flush=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.monomer_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    structural: dict[str, dict] = {}
    for design_id in sorted(set(truth) & set(pdbs), key=_design_sort_key):
        cache_path = args.cache_dir / f"{design_id}.json"
        cached = cache_is_usable(cache_path)
        if cached is not None:
            structural[design_id] = cached
            continue
        tasks.append(
            {
                "design_id": design_id,
                "struct_file": str(pdbs[design_id]),
                "binder_chain": args.binder_chain,
                "cache_path": str(cache_path),
                "monomer_dir": str(args.monomer_dir),
            }
        )
    print(
        f"designs={len(truth)} cached={len(structural)} to_score={len(tasks)} workers={args.workers}",
        flush=True,
    )
    if tasks:
        workers = min(args.workers, len(tasks))
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers, initializer=_worker_init, initargs=(str(dalphaball),)) as pool:
            for record in pool.imap_unordered(_score_one, tasks):
                structural[record["design_id"]] = record

    a3d: dict = {}
    a3d_error = args.a3d_skip_reason.strip() or None
    if args.a3d_executable and a3d_error is None:
        jobs = []
        for design_id, record in structural.items():
            if record.get("status") != "ok":
                continue
            monomer = Path(record.get("monomer_pdb") or (args.monomer_dir / f"{design_id}.pdb"))
            if monomer.is_file():
                jobs.append((design_id, monomer))
        jobs.sort(key=lambda item: _design_sort_key(item[0]))
        work = args.a3d_work_dir or (args.cache_dir.parent / "developability_a3d")
        a3d, a3d_error = run_a3d(args.a3d_executable, jobs, work, args.a3d_budget_sec)
        if a3d_error:
            print(f"A3D_SKIP {a3d_error}", flush=True)
            a3d = {}

    rows = assemble_rows(truth, structural, a3d, a3d_error)
    stats = calibrate(rows)
    calibration_csv = args.calibration_csv or args.out_csv.with_name(args.out_csv.stem + "_calibration.csv")
    write_csv(args.out_csv, rows, CSV_FIELDS)
    cal_fields = tuple(stats[0].keys()) if stats else ("metric",)
    write_csv(calibration_csv, stats, cal_fields)
    _print_calibration(rows, stats)
    print(f"wrote {args.out_csv}", flush=True)
    print(f"wrote {calibration_csv}", flush=True)
    failed = [row["design_id"] for row in rows if row["status"] != "ok"]
    if failed:
        print(f"FAILED {', '.join(failed)}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
