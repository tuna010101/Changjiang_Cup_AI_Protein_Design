#!/usr/bin/env python3
"""Local full-trimer ESMFold2 for PXDesign slot-2, then RFD3 batch-3 reps.

Slot-2 jobs are the second length of each epitope account:
  tl1a_tri_px1_floor_L80, tl1a_tri_px2_dr3de_L90,
  tl1a_tri_px3_rim10_L86, tl1a_tri_px4_c03v_L94.

Structures and metrics stay on the shared trimer/ cache used by
03b_score_tl1a_trimer_esmfold2.py. The CSV is
runs/02_esmfold2_official/local_slot2/esmfold2_trimer_slot2.csv.

RFD3 batch 3 contributes 16 sequences: two 0-Cys MPNN designs from each of
eight length-stratified clean backbones. Clean means crystal chain-C
clash count at 2.2 A is 0 and glycan-site distance is at least 3.0 A.
If every backbone is clean, eight are taken at even spacing along the
length-sorted list so the 16-sequence budget still covers the length range.
Stdout prints counts and design ids only.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
PX = TRACK / "runs" / "01_generation" / "pxdesign_web"
RFD3_DIR = TRACK / "runs" / "01_generation" / "asterfire" / "rfd3_batch3"
RFD3_FASTA = RFD3_DIR / "rfd3_batch3_mpnn_0cys.fasta"
RFD3_GEOM = RFD3_DIR / "geometry.csv"
OUT = TRACK / "runs" / "02_esmfold2_official" / "local_slot2"
SCORE_CSV = OUT / "esmfold2_trimer_slot2.csv"
FASTA = OUT / "local_slot2.fasta"

SLOT2_JOBS = (
    ("tl1a_tri_px1_floor_L80", PX / "acc1"),
    ("tl1a_tri_px2_dr3de_L90", PX / "acc2"),
    ("tl1a_tri_px3_rim10_L86", PX / "acc3"),
    ("tl1a_tri_px4_c03v_L94", PX / "acc4"),
)

SCORED_DIRS = (
    TRACK / "runs/02_esmfold2_official",
    TRACK / "runs/02_esmfold2_official/local_wave2",
    TRACK / "runs/02_esmfold2_official/remote_wave1",
    TRACK / "runs/02_esmfold2_official/remote_wave2",
)

_prep = importlib.util.spec_from_file_location(
    "tl1a_wave2_prep",
    TRACK / "scripts" / "03e_prepare_wave2_fastas.py",
)
prep = importlib.util.module_from_spec(_prep)
_prep.loader.exec_module(prep)


def blocked_sequences() -> set[str]:
    """Sequences already queued or scored in earlier trimer waves."""
    found: set[str] = set()
    csv_names = {
        "esmfold2_trimer_wave1.csv",
        "esmfold2_trimer_local_wave2.csv",
        "esmfold2_trimer_remote_wave1.csv",
        "esmfold2_trimer_px_b2.csv",
        "esmfold2_trimer_rfd3_176271_half1.csv",
    }
    for directory in SCORED_DIRS:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.csv")):
            if path.name not in csv_names and path.parent != SCORED_DIRS[0]:
                continue
            if path.parent == SCORED_DIRS[0] and path.name != "esmfold2_trimer_wave1.csv":
                continue
            with path.open(newline="", encoding="utf-8", errors="replace") as handle:
                for row in csv.DictReader(handle):
                    seq = "".join((row.get("sequence") or "").split()).upper()
                    if seq:
                        found.add(seq)
        for path in sorted(directory.glob("*.fasta")):
            if path.parent == SCORED_DIRS[0]:
                continue
            for _header, seq in prep.read_fasta(path):
                found.add("".join(seq.split()).upper())
    return found


def load_known() -> list[tuple[str, str]]:
    known = prep.read_fasta(TRACK / "literature" / "known_binders_novelty_db.fasta")
    known.extend(prep.read_fasta(TRACK / "data" / "pdbs" / "tl1a_official_wt.fasta"))
    if len(known) < 2:
        raise SystemExit(f"novelty references incomplete: {len(known)}")
    return known


def tar_is_complete(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 10_000:
        return False
    try:
        with tarfile.open(path, "r:gz") as handle:
            names = handle.getnames()
    except (tarfile.TarError, EOFError, OSError):
        return False
    return any(name.endswith("/summary.csv") or name.endswith("summary.csv") for name in names)


def extract_stable() -> list[str]:
    extracted = []
    for job, acc in SLOT2_JOBS:
        dest = acc / "design_outputs" / job / "summary.csv"
        tar_path = acc / f"{job}.tar.gz"
        if dest.is_file():
            continue
        if not tar_is_complete(tar_path):
            continue
        acc.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_path, "r:gz") as handle:
            handle.extractall(acc)
        if not dest.is_file():
            raise SystemExit(f"extracted {tar_path.name} but {dest} is missing")
        extracted.append(job)
        print(f"[slot2] extracted {job}", flush=True)
    return extracted


def pending_jobs() -> list[str]:
    pending = []
    for job, acc in SLOT2_JOBS:
        dest = acc / "design_outputs" / job / "summary.csv"
        tar_path = acc / f"{job}.tar.gz"
        if dest.is_file() or tar_is_complete(tar_path):
            continue
        pending.append(job)
    return pending


def _blank_rec(job: str, rank: int, seq: str, meta: dict, cif: Path | None) -> dict:
    return {
        "design_id": f"{job}_rank{rank}",
        "sequence": seq,
        "origin": "pxdesign_slot2",
        "task_name": job,
        "rank": rank,
        "length": len(seq),
        "n_cys": seq.count("C"),
        "ptx_iptm": meta.get("ptx_iptm", ""),
        "af2_iptm": meta.get("af2_iptm", ""),
        "af2_ig_easy_success": meta.get("AF2-IG-easy-success", meta.get("af2_ig_easy_success", "")),
        "source_cif": "" if cif is None else str(cif.relative_to(TRACK)),
    }


def collect_px(known, blocked: set[str]) -> tuple[list[dict], dict]:
    """0-Cys slot-2 designs from orig_designed CIFs, plus a completed harvest FASTA."""
    stats = {"jobs": {}, "drop": {}, "pass": 0, "fasta_only": 0, "cif_summary_mismatch": 0}
    passed: list[dict] = []
    seen: set[str] = set()
    for job, acc in SLOT2_JOBS:
        job_dir = acc / "design_outputs" / job
        job_stat = {"ready": job_dir.is_dir(), "cif": 0, "pass": 0}
        summary = prep.load_summary(job_dir / "summary.csv") if job_dir.is_dir() else {}
        cifs = []
        if job_dir.is_dir():
            cifs = sorted(
                (job_dir / "orig_designed").glob("rank_*.cif"),
                key=lambda path: int(path.stem.split("_")[-1]),
            )
        job_stat["cif"] = len(cifs)
        seen_ranks: set[str] = set()
        for cif in cifs:
            rank = cif.stem.split("_")[-1]
            seen_ranks.add(rank)
            chains = prep.cif_entity_seqs(cif)
            if "C0" not in chains:
                raise SystemExit(f"{cif} has no binder chain C0; chains={sorted(chains)}")
            seq = chains["C0"]
            meta = summary.get(rank, {})
            summary_seq = "".join((meta.get("sequence") or "").split()).upper()
            if summary_seq and summary_seq != seq:
                stats["cif_summary_mismatch"] += 1
            rec = _blank_rec(job, int(rank), seq, meta, cif)
            reason = prep.gate(rec, known, blocked, seen)
            rec["filter"] = reason or "pass"
            stats["drop"][rec["filter"]] = stats["drop"].get(rec["filter"], 0) + 1
            if rec["filter"] == "pass":
                seen.add(seq)
                passed.append(rec)
                job_stat["pass"] += 1
        for rank, meta in summary.items():
            if rank in seen_ranks:
                continue
            seq = "".join((meta.get("sequence") or "").split()).upper()
            rec = _blank_rec(job, int(rank), seq, meta, None)
            reason = prep.gate(rec, known, blocked, seen)
            rec["filter"] = reason or "pass"
            stats["drop"][rec["filter"]] = stats["drop"].get(rec["filter"], 0) + 1
            if rec["filter"] == "pass":
                seen.add(seq)
                passed.append(rec)
                job_stat["pass"] += 1
                stats["fasta_only"] += 1
        stats["jobs"][job] = job_stat
    harvest = PX / "harvested_slot2_only.fasta"
    if harvest.is_file():
        for header, seq in _read_full_fasta(harvest):
            token = header.split()[0]
            job = token.split("|")[0]
            if job not in {name for name, _acc in SLOT2_JOBS}:
                continue
            rank = 0
            for part in token.split("|"):
                if part.startswith("rank"):
                    rank = int(part.replace("rank", "") or "0")
            seq = "".join(seq.split()).upper()
            if any(rec["sequence"] == seq for rec in passed):
                continue
            meta = {}
            for part in token.split("|"):
                if part.startswith("ptx_iptm="):
                    meta["ptx_iptm"] = part.split("=", 1)[1]
            rec = _blank_rec(job, rank, seq, meta, None)
            reason = prep.gate(rec, known, blocked, seen)
            rec["filter"] = reason or "pass"
            stats["drop"][rec["filter"]] = stats["drop"].get(rec["filter"], 0) + 1
            if rec["filter"] == "pass":
                seen.add(seq)
                passed.append(rec)
                stats["fasta_only"] += 1
                stats["jobs"].setdefault(job, {"ready": True, "cif": 0, "pass": 0})
                stats["jobs"][job]["pass"] = stats["jobs"][job].get("pass", 0) + 1
    stats["pass"] = len(passed)
    return passed, stats


def _read_full_fasta(path: Path) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    header: str | None = None
    buf: list[str] = []

    def flush() -> None:
        if header is not None:
            items.append((header, "".join(buf).upper()))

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


def _backbone_index(name: str) -> int:
    stem = Path(name).name
    digits = []
    token = stem.split("binder_")[-1].split("_model")[0]
    if token.isdigit():
        return int(token)
    for ch in stem:
        if ch.isdigit():
            digits.append(ch)
        elif digits:
            break
    return int("".join(digits) or "0")


def _even_indices(n: int, k: int) -> list[int]:
    if n <= k:
        return list(range(n))
    chosen: list[int] = []
    used: set[int] = set()
    for i in range(k):
        idx = int(round(i * (n - 1) / (k - 1)))
        if idx not in used:
            chosen.append(idx)
            used.add(idx)
    cursor = 0
    while len(chosen) < min(k, n) and cursor < n:
        if cursor not in used:
            chosen.append(cursor)
            used.add(cursor)
        cursor += 1
    return chosen[:k]


def collect_rep16(known, blocked: set[str], px_seqs: set[str]) -> tuple[list[dict], dict]:
    if not RFD3_FASTA.is_file():
        raise SystemExit(f"missing {RFD3_FASTA}")
    if not RFD3_GEOM.is_file():
        raise SystemExit(f"missing {RFD3_GEOM}")
    with RFD3_GEOM.open(newline="", encoding="utf-8") as handle:
        geo_rows = list(csv.DictReader(handle))
    clean = []
    for row in geo_rows:
        clash = int(float(row["chain_C_clash_n_2p2"]))
        gly = float(row["glycan_min_dist"])
        if clash == 0 and gly >= 3.0:
            name = row["backbone"]
            clean.append({
                "backbone": Path(name).stem,
                "length": int(float(row["binder_len"])),
                "index": _backbone_index(name),
                "chain_C_min_dist": float(row["chain_C_min_dist"]),
                "glycan_min_dist": gly,
            })
    clean.sort(key=lambda rec: (rec["length"], rec["index"]))
    by_bb: dict[str, list[tuple[int, str, str]]] = {}
    for header, seq in _read_full_fasta(RFD3_FASTA):
        token = header.split()[0]
        backbone = ""
        for part in header.split():
            if part.startswith("backbone="):
                backbone = part.split("=", 1)[1]
        if not backbone:
            backbone = token.rsplit("_seq", 1)[0]
        seq_i = int(token.rsplit("_seq", 1)[-1]) if "_seq" in token else len(by_bb.get(backbone, []))
        by_bb.setdefault(backbone, []).append((seq_i, token, "".join(seq.split()).upper()))
    for seqs in by_bb.values():
        seqs.sort(key=lambda item: item[0])

    def take(backbone: str, limit: int, seen: set[str]) -> list[dict]:
        taken = []
        for _seq_i, token, seq in by_bb.get(backbone, []):
            if len(taken) >= limit:
                break
            rec = {
                "design_id": f"rfd3_batch3_{token}",
                "sequence": seq,
                "origin": "rfd3_batch3_rep16",
                "task_name": "rfd3_batch3",
                "rank": _seq_i,
                "length": len(seq),
                "n_cys": seq.count("C"),
                "backbone": backbone,
            }
            reason = prep.gate(rec, known, blocked | px_seqs, seen)
            rec["filter"] = reason or "pass"
            if rec["filter"] == "pass":
                seen.add(seq)
                taken.append(rec)
        return taken

    primary_idx = _even_indices(len(clean), 8)
    primary = [clean[i] for i in primary_idx]
    seen: set[str] = set()
    selected: list[dict] = []
    used_bb: set[str] = set()
    short = []
    for bb in primary:
        got = take(bb["backbone"], 2, seen)
        used_bb.add(bb["backbone"])
        selected.extend(got)
        if len(got) < 2:
            short.append(f"{bb['backbone']}:{len(got)}")
    if len(selected) < 16:
        for bb in clean:
            if bb["backbone"] in used_bb:
                continue
            room = 16 - len(selected)
            if room <= 0:
                break
            got = take(bb["backbone"], min(2, room), seen)
            if got:
                used_bb.add(bb["backbone"])
                selected.extend(got)
    selected = selected[:16]
    stats = {
        "n_backbones_geom": len(geo_rows),
        "n_clean": len(clean),
        "clean_definition": "chain_C_clash_n_2p2==0 and glycan_min_dist>=3.0",
        "primary_backbones": [bb["backbone"] for bb in primary],
        "primary_lengths": [bb["length"] for bb in primary],
        "short_primary": short,
        "n_selected": len(selected),
        "selected_ids": [rec["design_id"] for rec in selected],
        "selected_backbones": [rec["backbone"] for rec in selected],
    }
    return selected, stats


def write_fasta(path: Path, rows: list[dict]) -> None:
    lines = []
    for rec in rows:
        task = rec.get("task_name", "")
        lines.append(f">{rec['design_id']} origin={rec['origin']} task={task}")
        lines.append(rec["sequence"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def panel_from_fasta() -> list[dict]:
    if not FASTA.is_file():
        raise SystemExit(f"missing {FASTA}")
    rows = []
    for header, seq in _read_full_fasta(FASTA):
        token = header.split()[0]
        origin = ""
        for part in header.split()[1:]:
            if part.startswith("origin="):
                origin = part.split("=", 1)[1]
        if not origin:
            raise SystemExit(f"{token} is missing an origin tag")
        rows.append({"design_id": token, "sequence": "".join(seq.split()).upper(), "origin": origin})
    if not rows:
        raise SystemExit("fasta panel is empty")
    return rows


def score_subprocess() -> None:
    """Fresh interpreter so the ESMFold2 weights are released before the next batch."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--score-only"]
    print("[slot2] spawn score-only", flush=True)
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise SystemExit(f"score-only exit {result.returncode}")


def score(panel: list[dict]) -> None:
    _spec = importlib.util.spec_from_file_location(
        "tl1a_esmfold2_trimer",
        TRACK / "scripts" / "03b_score_tl1a_trimer_esmfold2.py",
    )
    mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(mod)
    if mod.JSON_DIR != mod.OUT_ROOT / "trimer" / "metrics":
        raise SystemExit(f"refusing to score: JSON_DIR was retargeted to {mod.JSON_DIR}")
    if mod.STRUCT_DIR != mod.OUT_ROOT / "trimer" / "structures":
        raise SystemExit(f"refusing to score: STRUCT_DIR was retargeted to {mod.STRUCT_DIR}")
    dimer_table = mod.read_dimer_table(
        TRACK / "runs/02_esmfold2_official/esmfold2_official_scores.csv"
    )
    folded = []
    for rec in panel:
        folded.append({
            "design_id": rec["design_id"],
            "sequence": rec["sequence"],
            "origin": rec["origin"],
            "dimer": mod.dimer_fields(dimer_table.get(rec["design_id"])),
        })
    if not folded:
        raise SystemExit("refusing to score an empty panel")
    if folded[0]["origin"] != "pxdesign_slot2" and any(item["origin"] == "pxdesign_slot2" for item in folded):
        raise SystemExit("PXDesign slot-2 designs must be scored before rfd3_batch3_rep16")
    print(
        f"[local-slot2] n={len(folded)} first={folded[0]['design_id']} "
        f"origin={folded[0]['origin']} last={folded[-1]['design_id']} "
        f"origin={folded[-1]['origin']}",
        flush=True,
    )
    print(f"[local-slot2] json_dir={mod.JSON_DIR}", flush=True)
    print(f"[local-slot2] struct_dir={mod.STRUCT_DIR}", flush=True)
    print(f"[local-slot2] csv={SCORE_CSV}", flush=True)
    code = mod.score_panel(folded, SCORE_CSV, probe_gate=False)
    if code not in (0, None):
        raise SystemExit(f"score_panel exit {code}")


def main() -> None:
    if "--score-only" in sys.argv:
        score(panel_from_fasta())
        return
    t0 = time.time()
    known = load_known()
    blocked = blocked_sequences()
    print(f"[slot2] blocked_prior={len(blocked)}", flush=True)
    extract_stable()
    px, px_stats = collect_px(known, blocked)
    print("[slot2] initial " + json.dumps(px_stats), flush=True)
    pending = pending_jobs()
    if px and pending:
        print(f"[slot2] score ready PX while pending={pending}", flush=True)
        OUT.mkdir(parents=True, exist_ok=True)
        write_fasta(FASTA, px)
        score_subprocess()
    elif not px:
        while time.time() - t0 < 180 and not px:
            print(f"[slot2] waiting harvest pending={pending_jobs()}", flush=True)
            time.sleep(15)
            extract_stable()
            px, px_stats = collect_px(known, blocked)
            print("[slot2] poll " + json.dumps(px_stats), flush=True)
    deadline_left = 180 - (time.time() - t0)
    if pending_jobs() and deadline_left > 0:
        print(f"[slot2] poll {deadline_left:.0f}s for remaining jobs {pending_jobs()}", flush=True)
        while time.time() - t0 < 180 and pending_jobs():
            time.sleep(15)
            extract_stable()
        extract_stable()
        px, px_stats = collect_px(known, blocked)
        print("[slot2] after-wait " + json.dumps(px_stats), flush=True)
    # A partial archive that appeared during the first fold gets up to 90s.
    t_partial = time.time()
    while time.time() - t_partial < 90 and pending_jobs():
        partial = [
            job for job, acc in SLOT2_JOBS
            if (acc / f"{job}.tar.gz").is_file()
            and not (acc / "design_outputs" / job / "summary.csv").is_file()
        ]
        if not partial:
            break
        print(f"[slot2] partial tar still open: {partial}", flush=True)
        time.sleep(15)
        extract_stable()
    extract_stable()
    px, px_stats = collect_px(known, blocked)
    rep, rep_stats = collect_rep16(known, blocked, {rec["sequence"] for rec in px})
    panel = px + rep
    if not panel:
        raise SystemExit("local slot2 panel is empty")
    OUT.mkdir(parents=True, exist_ok=True)
    write_fasta(FASTA, panel)
    manifest = {
        "px": px_stats,
        "px_ids": [rec["design_id"] for rec in px],
        "rep16": {key: value for key, value in rep_stats.items()},
        "n_panel": len(panel),
        "n_px": len(px),
        "n_rep16": len(rep),
        "pending_at_score": pending_jobs(),
        "elapsed_before_final_score_sec": round(time.time() - t0, 1),
        "order": "pxdesign_slot2 jobs L80,L90,L86,L94 then rfd3_batch3_rep16",
    }
    (OUT / "local_slot2_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("[slot2] final_px " + json.dumps(px_stats), flush=True)
    printable = {key: value for key, value in rep_stats.items() if key != "selected_ids"}
    print("[slot2] rep16 " + json.dumps(printable), flush=True)
    print("[slot2] rep16_ids " + " ".join(rep_stats["selected_ids"]), flush=True)
    print(f"[slot2] panel={len(panel)} px={len(px)} rep16={len(rep)} fasta={FASTA}", flush=True)
    score_subprocess()


if __name__ == "__main__":
    main()
