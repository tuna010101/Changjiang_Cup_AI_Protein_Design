#!/usr/bin/env python3
"""Local full-trimer ESMFold2 for PXDesign c03v_L78, then RFD3 176271 #33..64.

score_panel, JSON_DIR and STRUCT_DIR stay on the shared trimer/ cache from
03b_score_tl1a_trimer_esmfold2.py. The CSV is written under local_wave2/.
Sequences already present in remote_wave2 FASTAs or esmfold2_trimer_wave1.csv
are excluded. Stdout prints counts and design ids only.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
PX_ROOT = TRACK / "runs" / "01_generation" / "pxdesign_web"
JOB = "tl1a_tri_px4_c03v_L78"
JOB_DIR = PX_ROOT / "acc4" / "design_outputs" / JOB
SUMMARY_CSV = PX_ROOT / "c03v_L78_summary.csv"
RFD3 = (
    TRACK
    / "runs/01_generation/asterfire/rfd3_176271/rfd3_176271_mpnn_0cys.fasta"
)
WAVE1_CSV = TRACK / "runs/02_esmfold2_official/esmfold2_trimer_wave1.csv"
REMOTE = TRACK / "runs/02_esmfold2_official/remote_wave2"
OUT = TRACK / "runs/02_esmfold2_official/local_wave2"
FASTA = OUT / "local_wave2.fasta"
SCORE_CSV = OUT / "esmfold2_trimer_local_wave2.csv"

_prep = importlib.util.spec_from_file_location(
    "tl1a_wave2_prep",
    TRACK / "scripts" / "03e_prepare_wave2_fastas.py",
)
prep = importlib.util.module_from_spec(_prep)
_prep.loader.exec_module(prep)


def blocked_sequences() -> set[str]:
    found: set[str] = set()
    if WAVE1_CSV.is_file():
        with WAVE1_CSV.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                seq = "".join((row.get("sequence") or "").split()).upper()
                if seq:
                    found.add(seq)
    for path in sorted(REMOTE.glob("*.fasta")):
        for _header, seq in prep.read_fasta(path):
            found.add("".join(seq.split()).upper())
    return found


def collect_c03v(known, blocked: set[str]) -> tuple[list[dict], list[dict]]:
    summary = prep.load_summary(JOB_DIR / "summary.csv")
    cifs = sorted(
        (JOB_DIR / "orig_designed").glob("rank_*.cif"),
        key=lambda path: int(path.stem.split("_")[-1]),
    )
    if not cifs:
        raise SystemExit(f"no rank_*.cif under {JOB_DIR / 'orig_designed'}")
    rows: list[dict] = []
    selected: list[dict] = []
    seen: set[str] = set()
    for cif in cifs:
        rank = cif.stem.split("_")[-1]
        chains = prep.cif_entity_seqs(cif)
        if "C0" not in chains:
            raise SystemExit(f"{cif.name} has no binder chain C0; chains={sorted(chains)}")
        seq = chains["C0"]
        meta = summary.get(rank, {})
        summary_seq = "".join((meta.get("sequence") or "").split()).upper()
        rec = {
            "design_id": f"{JOB}_rank{rank}",
            "sequence": seq,
            "origin": "pxdesign_c03v_L78",
            "task_name": JOB,
            "rank": int(rank),
            "length": len(seq),
            "n_cys": seq.count("C"),
            "ptx_iptm": meta.get("ptx_iptm", ""),
            "af2_iptm": meta.get("af2_iptm", ""),
            "af2_ig_easy_success": meta.get("AF2-IG-easy-success", ""),
            "source_cif": str(cif.relative_to(TRACK)),
            "cif_summary_match": (not summary_seq) or summary_seq == seq,
        }
        reason = prep.gate(rec, known, blocked, seen)
        if reason == "" and seq in blocked:
            reason = "already_scored"
        rec["filter"] = reason or "pass"
        rec["selected_for_local_wave2"] = "1" if rec["filter"] == "pass" else "0"
        rows.append(rec)
        if rec["filter"] == "pass":
            seen.add(seq)
            selected.append(rec)
    return rows, selected


def collect_half2(blocked: set[str], px_seqs: set[str]) -> tuple[list[dict], dict]:
    items = prep.read_fasta(RFD3)
    if len(items) != 64:
        raise SystemExit(f"rfd3_176271_mpnn_0cys.fasta has {len(items)} records, expected 64")
    window = items[32:]
    stats = {
        "n_fasta": len(items),
        "index_start": 32,
        "index_end_exclusive": 64,
        "window": len(window),
        "first_token": window[0][0].split()[0],
        "last_token": window[-1][0].split()[0],
        "taken": 0,
        "skipped_blocked": 0,
        "skipped_px": 0,
        "bad": 0,
    }
    taken = []
    for offset, (header, seq) in enumerate(window):
        token = header.split()[0]
        seq = "".join(seq.split()).upper()
        fasta_index = 32 + offset
        if (
            any(aa not in prep.STANDARD for aa in seq)
            or seq.count("C")
            or not (prep.MIN_LEN <= len(seq) <= prep.MAX_LEN)
        ):
            stats["bad"] += 1
            continue
        if seq in blocked:
            stats["skipped_blocked"] += 1
            continue
        if seq in px_seqs:
            stats["skipped_px"] += 1
            continue
        taken.append({
            "design_id": f"rfd3_176271_{token}",
            "sequence": seq,
            "origin": "rfd3_176271_half2",
            "task_name": "rfd3_176271",
            "rank": fasta_index + 1,
            "length": len(seq),
            "n_cys": 0,
            "fasta_index0": fasta_index,
        })
    stats["taken"] = len(taken)
    if stats["bad"]:
        raise SystemExit(f"rfd3 half2 failed length/cys/alphabet: {stats}")
    if len(window) != 32:
        raise SystemExit(f"half2 window is {len(window)}, expected 32")
    return taken, stats


def write_c03v_summary(rows: list[dict]) -> None:
    fields = [
        "design_id", "task_name", "rank", "length", "n_cys",
        "ptx_iptm", "af2_iptm", "af2_ig_easy_success",
        "max_identity_pct_cov80", "matched_coverage", "closest_known",
        "seq_sha256_16", "source_cif", "cif_summary_match",
        "filter", "selected_for_local_wave2",
    ]
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rec in rows:
            writer.writerow({
                "design_id": rec["design_id"],
                "task_name": rec["task_name"],
                "rank": rec["rank"],
                "length": rec["length"],
                "n_cys": rec["n_cys"],
                "ptx_iptm": rec.get("ptx_iptm", ""),
                "af2_iptm": rec.get("af2_iptm", ""),
                "af2_ig_easy_success": rec.get("af2_ig_easy_success", ""),
                "max_identity_pct_cov80": rec.get("max_identity_pct_cov80", ""),
                "matched_coverage": rec.get("matched_coverage", ""),
                "closest_known": rec.get("closest_known", ""),
                "seq_sha256_16": prep.sha(rec["sequence"]),
                "source_cif": rec.get("source_cif", ""),
                "cif_summary_match": rec.get("cif_summary_match", ""),
                "filter": rec["filter"],
                "selected_for_local_wave2": rec["selected_for_local_wave2"],
            })


def prepare() -> list[dict]:
    known = prep.read_fasta(TRACK / "literature" / "known_binders_novelty_db.fasta")
    known.extend(prep.read_fasta(TRACK / "data" / "pdbs" / "tl1a_official_wt.fasta"))
    if len(known) < 2:
        raise SystemExit(f"novelty references incomplete: {len(known)}")
    blocked = blocked_sequences()
    c03v_rows, c03v_pass = collect_c03v(known, blocked)
    write_c03v_summary(c03v_rows)
    half2, half2_stats = collect_half2(blocked, {rec["sequence"] for rec in c03v_pass})
    panel = c03v_pass + half2
    if not panel:
        raise SystemExit("local wave2 panel is empty")
    if panel[0]["origin"] != "pxdesign_c03v_L78":
        raise SystemExit("panel must start with c03v_L78")
    OUT.mkdir(parents=True, exist_ok=True)
    prep.write_fasta(FASTA, panel)
    manifest = {
        "n_c03v_cif": len(c03v_rows),
        "n_c03v_pass": len(c03v_pass),
        "c03v_filters": {},
        "c03v_ids": [rec["design_id"] for rec in c03v_pass],
        "c03v_identity_pct": [
            rec.get("max_identity_pct_cov80", "") for rec in c03v_rows
        ],
        "cif_summary_mismatch": sum(not rec["cif_summary_match"] for rec in c03v_rows),
        "blocked_sequences": len(blocked),
        "novelty_refs": [ref_id for ref_id, _seq in known],
        "half2": {k: v for k, v in half2_stats.items()},
        "half2_ids": [rec["design_id"] for rec in half2],
        "n_panel": len(panel),
        "order": "c03v_L78 then rfd3_176271 indices 32:",
    }
    for rec in c03v_rows:
        manifest["c03v_filters"][rec["filter"]] = manifest["c03v_filters"].get(rec["filter"], 0) + 1
    (OUT / "local_wave2_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k not in {"c03v_ids", "half2_ids"}}, indent=2))
    print("c03v_first", c03v_pass[0]["design_id"] if c03v_pass else "NONE")
    print("c03v_last", c03v_pass[-1]["design_id"] if c03v_pass else "NONE")
    print("half2_first", half2[0]["design_id"] if half2 else "NONE", "rank", half2[0]["rank"] if half2 else "")
    print("half2_last", half2[-1]["design_id"] if half2 else "NONE", "rank", half2[-1]["rank"] if half2 else "")
    print("summary_csv", SUMMARY_CSV)
    print("fasta", FASTA)
    return panel


def read_tagged_fasta(path: Path) -> list[tuple[str, str, str]]:
    """Keep origin= tags. prep.read_fasta keeps only the first header token."""
    items: list[tuple[str, str, str]] = []
    header: str | None = None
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

    for line in path.read_text(encoding="utf-8").splitlines():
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


def panel_from_fasta(mod) -> list[dict]:
    dimer_table = mod.read_dimer_table(
        TRACK / "runs/02_esmfold2_official/esmfold2_official_scores.csv"
    )
    panel = []
    for token, seq, origin in read_tagged_fasta(FASTA):
        if not origin:
            raise SystemExit(f"{token} is missing an origin tag")
        panel.append({
            "design_id": token,
            "sequence": seq,
            "origin": origin,
            "dimer": mod.dimer_fields(dimer_table.get(token)),
        })
    return panel


def score(panel: list[dict] | None = None) -> None:
    _spec = importlib.util.spec_from_file_location(
        "tl1a_esmfold2_trimer",
        TRACK / "scripts" / "03b_score_tl1a_trimer_esmfold2.py",
    )
    mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(mod)
    if panel is None:
        panel = panel_from_fasta(mod)
    else:
        dimer_table = mod.read_dimer_table(
            TRACK / "runs/02_esmfold2_official/esmfold2_official_scores.csv"
        )
        panel = [
            {
                "design_id": rec["design_id"],
                "sequence": rec["sequence"],
                "origin": rec["origin"],
                "dimer": mod.dimer_fields(dimer_table.get(rec["design_id"])),
            }
            for rec in panel
        ]
    if any(not item.get("origin") for item in panel):
        raise SystemExit("refusing to score: a design is missing its origin tag")
    if mod.JSON_DIR != mod.OUT_ROOT / "trimer" / "metrics":
        raise SystemExit(f"refusing to score: JSON_DIR was retargeted to {mod.JSON_DIR}")
    if mod.STRUCT_DIR != mod.OUT_ROOT / "trimer" / "structures":
        raise SystemExit(f"refusing to score: STRUCT_DIR was retargeted to {mod.STRUCT_DIR}")
    print(f"[local-wave2] n={len(panel)} json_dir={mod.JSON_DIR}", flush=True)
    print(f"[local-wave2] struct_dir={mod.STRUCT_DIR}", flush=True)
    print(f"[local-wave2] csv={SCORE_CSV}", flush=True)
    print(
        f"[local-wave2] first={panel[0]['design_id']} origin={panel[0]['origin']} "
        f"last={panel[-1]['design_id']} origin={panel[-1]['origin']}",
        flush=True,
    )
    sys.exit(mod.score_panel(panel, SCORE_CSV, probe_gate=False))


def main() -> None:
    score_only = "--score-only" in sys.argv
    prepare_only = "--prepare-only" in sys.argv
    panel = None if score_only else prepare()
    if prepare_only:
        return
    score(panel)


if __name__ == "__main__":
    main()
