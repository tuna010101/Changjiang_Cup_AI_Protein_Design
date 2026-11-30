#!/usr/bin/env python3
"""Multi-process CPU developability and sequence-structure quality audit across Tracks 1-6."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from Bio.SeqUtils.ProtParam import ProteinAnalysis  # noqa: E402

ROOT = Path("/root/autodl-tmp/changjiang")
HYDROPHOBIC = set("ILVFWYM")
VALID_AA_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{30,300}$")
TRACKS = [
    ("track01_egfr", "VHH"),
    ("track02_tnfa", "VHH"),
    ("track03_glp1r", "VHH"),
    ("track04_tfr1", "VHH"),
    ("track05_tl1a", "minibinder"),
    ("track06_tnfr1", "VHH"),
]

_FRAMEWORKS: list[dict] = []


def _init_worker(frameworks: list[dict]) -> None:
    global _FRAMEWORKS
    _FRAMEWORKS = frameworks


def _match_framework(design_id: str, seq: str, fws: list[dict]) -> dict | None:
    for fw in fws:
        if fw["name"] in design_id and len(seq) == fw["length"]:
            return fw
    best = None
    best_matches = -1
    for fw in fws:
        if len(seq) != fw["length"]:
            continue
        cdr_set = set(fw["cdr_indices"])
        matches = sum(
            1
            for i, (a, b) in enumerate(zip(seq, fw["masked_sequence"]))
            if i not in cdr_set and a == b
        )
        if matches > best_matches:
            best_matches = matches
            best = fw
    if best is not None and best_matches >= 65:
        return best
    return None


def _extract_cdrs(seq: str, fw: dict | None) -> tuple[str, str, str]:
    if fw is not None:
        idx = fw["cdr_indices"]
        n1, n2 = fw["cdr1_len"], fw["cdr2_len"]
        cdr1 = "".join(seq[i] for i in idx[:n1])
        cdr2 = "".join(seq[i] for i in idx[n1 : n1 + n2])
        cdr3 = "".join(seq[i] for i in idx[n1 + n2 :])
        return cdr1, cdr2, cdr3
    if 100 <= len(seq) <= 150:
        return seq[25:34], seq[50:58], seq[96:-11]
    return "", "", ""


def _chem_liabilities(seq: str) -> tuple[int, int, int, int]:
    n_seq = len(seq)
    n_deamid = sum(seq.count(m) for m in ("NG", "NS", "NT"))
    n_isom = sum(seq.count(m) for m in ("DG", "DS"))
    n_nxst = sum(
        1
        for i in range(n_seq - 2)
        if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in ("S", "T")
    )
    n_ng_ns_dg_ds = sum(1 for i in range(n_seq - 1) if seq[i : i + 2] in ("NG", "NS", "DG", "DS"))
    return n_ng_ns_dg_ds + n_nxst, n_deamid, n_isom, n_nxst


def _max_runs(seq: str) -> tuple[int, int]:
    max_hydro = 0
    cur_h = 0
    max_homo = 1 if seq else 0
    cur_p = 1
    for i, aa in enumerate(seq):
        if aa in HYDROPHOBIC:
            cur_h += 1
            if cur_h > max_hydro:
                max_hydro = cur_h
        else:
            cur_h = 0
        if i > 0:
            if aa == seq[i - 1]:
                cur_p += 1
                if cur_p > max_homo:
                    max_homo = cur_p
            else:
                cur_p = 1
    return max_hydro, max_homo


def _inspect_structure_cif(struct_path: str) -> tuple[bool, int, str]:
    """Quick sequence-structure integrity check on mmCIF if available."""
    if not struct_path:
        return False, 0, ""
    p = Path(struct_path)
    if not p.exists():
        return False, 0, "missing"
    if p.suffix.lower() != ".cif":
        return True, 0, "non_cif"
    ca_chains: dict[str, int] = defaultdict(int)
    atom_cols: list[str] = []
    in_atom_loop = False
    try:
        with p.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if s == "loop_":
                    atom_cols = []
                    in_atom_loop = False
                elif s.startswith("_atom_site."):
                    in_atom_loop = True
                    atom_cols.append(s.split(".", 1)[1])
                elif in_atom_loop and (s.startswith("ATOM ") or s.startswith("HETATM ")):
                    parts = s.split()
                    if not atom_cols or len(parts) < len(atom_cols):
                        continue
                    idx_atom = atom_cols.index("label_atom_id") if "label_atom_id" in atom_cols else (
                        atom_cols.index("auth_atom_id") if "auth_atom_id" in atom_cols else 2
                    )
                    idx_chain = atom_cols.index("auth_asym_id") if "auth_asym_id" in atom_cols else (
                        atom_cols.index("label_asym_id") if "label_asym_id" in atom_cols else 5
                    )
                    if parts[idx_atom] == "CA":
                        ca_chains[parts[idx_chain]] += 1
                elif in_atom_loop and s and not s.startswith("_"):
                    in_atom_loop = False
        total_ca = sum(ca_chains.values())
        return True, total_ca, ",".join(f"{k}:{v}" for k, v in sorted(ca_chains.items()))
    except (OSError, ValueError):
        return False, 0, "read_error"


def _audit_one(rec: dict) -> dict:
    seq = rec["sequence"]
    pa = ProteinAnalysis(seq)
    chem_total, n_deamid, n_isom, n_nxst = _chem_liabilities(seq)
    max_hydro, max_homo = _max_runs(seq)
    net_ch_60 = pa.charge_at_pH(6.0)
    net_ch_74 = pa.charge_at_pH(7.4)
    net_ch_74_simple = seq.count("K") + seq.count("R") + 0.1 * seq.count("H") - seq.count("D") - seq.count("E")

    fw_name = ""
    cdr1_len = ""
    cdr2_len = ""
    cdr3_len = ""
    cdr_total_len = ""
    if rec["modality"] == "VHH":
        fw = _match_framework(rec["design_id"], seq, _FRAMEWORKS)
        fw_name = fw["name"] if fw else f"other_L{len(seq)}"
        c1, c2, c3 = _extract_cdrs(seq, fw)
        cdr1_len = len(c1)
        cdr2_len = len(c2)
        cdr3_len = len(c3)
        cdr_total_len = len(c1) + len(c2) + len(c3)
    else:
        fw_name = "minibinder"

    struct_ok = rec.get("structure_exists")
    struct_ca_total = rec.get("structure_ca_total")
    struct_chains = rec.get("structure_chains")
    if struct_ok is None:
        struct_ok, struct_ca_total, struct_chains = _inspect_structure_cif(rec["structure_path"])

    return {
        "track": rec["track"],
        "modality": rec["modality"],
        "design_id": rec["design_id"],
        "origin": rec["origin"],
        "in_portfolio_20": rec["in_portfolio_20"],
        "length": len(seq),
        "framework": fw_name,
        "cdr1_len": cdr1_len,
        "cdr2_len": cdr2_len,
        "cdr3_len": cdr3_len,
        "cdr_total_len": cdr_total_len,
        "pI": round(pa.isoelectric_point(), 3),
        "gravy": round(pa.gravy(), 4),
        "aromaticity": round(pa.aromaticity(), 4),
        "instability_index": round(pa.instability_index(), 2),
        "net_charge_pH60": round(net_ch_60, 2),
        "net_charge_pH74": round(net_ch_74, 2),
        "net_charge_pH74_simple": round(net_ch_74_simple, 2),
        "max_hydro_run": max_hydro,
        "max_homopolymer": max_homo,
        "n_cys": seq.count("C"),
        "n_met": seq.count("M"),
        "n_trp": seq.count("W"),
        "chem_liabilities": chem_total,
        "n_deamidation": n_deamid,
        "n_isomerization": n_isom,
        "n_nxst_sequon": n_nxst,
        "iptm": rec["iptm"],
        "ipsae": rec["ipsae"],
        "binder_plddt": rec["binder_plddt"],
        "structure_exists": int(bool(struct_ok)),
        "structure_ca_total": struct_ca_total or 0,
        "structure_chains": struct_chains or "",
        "structure_path": rec["structure_path"],
        "source_csv": rec["source_csv"],
        "sequence": seq,
    }


def _safe_float(val: object) -> str:
    if val is None or val == "":
        return ""
    try:
        return f"{float(val):.4f}"
    except (TypeError, ValueError):
        return ""


def _collect_candidates(other_tracks_dir: Path) -> list[dict]:
    records_by_key: dict[tuple[str, str], dict] = {}
    portfolio_seqs: dict[str, set[str]] = defaultdict(set)

    for track, _ in TRACKS:
        for pfile in sorted((other_tracks_dir / track / "runs" / "05_portfolio_drill").glob("portfolio_20*.csv")):
            with pfile.open(encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    s = (row.get("sequence") or "").strip().upper()
                    if s:
                        portfolio_seqs[track].add(s)

    for track, modality in TRACKS:
        tdir = other_tracks_dir / track / "runs"
        patterns = [
            "03_esmfold2_official/**/*.csv",
            "02_esmfold2_official/**/*.csv",
            "04_r1_evolution/**/*.csv",
            "05_portfolio_drill/**/*.csv",
            "02_esmfold2_vhh/**/candidates.csv",
        ]
        csv_files: list[Path] = []
        for pat in patterns:
            csv_files.extend(sorted(tdir.glob(pat)))

        # Pre-index existing CIFs by design_id stem for tracks whose CSV omits structure_path
        cif_by_id: dict[str, str] = {}
        for cif in tdir.glob("**/*.cif"):
            if "lit_controls" in str(cif) or "pos_controls" in str(cif):
                continue
            cif_by_id.setdefault(cif.stem, str(cif.resolve()))

        for csv_path in csv_files:
            rel_csv = str(csv_path.relative_to(other_tracks_dir))
            if "lit_controls" in rel_csv or "pos_controls" in rel_csv:
                continue
            priority = (
                4 if "05_portfolio_drill" in rel_csv
                else 3 if ("03_esmfold2_official" in rel_csv or "02_esmfold2_official" in rel_csv)
                else 2 if "04_r1_evolution" in rel_csv
                else 1
            )
            with csv_path.open(encoding="utf-8") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    seq = (row.get("sequence") or "").strip().upper()
                    if not seq or not VALID_AA_RE.match(seq):
                        continue
                    did = (row.get("design_id") or row.get("name") or f"{track}_seq").strip()
                    iptm = _safe_float(row.get("trimer_iptm") or row.get("iptm") or row.get("design_iptm"))
                    ipsae = _safe_float(
                        row.get("trimer_ipsae_max")
                        or row.get("ipsae_max")
                        or row.get("esm_5seed_mean")
                        or row.get("esmfold2_ipsae")
                    )
                    plddt = _safe_float(
                        row.get("trimer_plddt_binder")
                        or row.get("binder_plddt")
                        or row.get("design_plddt_binder")
                    )
                    sp = (row.get("structure_path") or row.get("cif_path") or "").strip()
                    if not sp or not Path(sp).exists():
                        sp = cif_by_id.get(did, "")
                    rec = {
                        "track": track,
                        "modality": modality,
                        "design_id": did,
                        "origin": (row.get("origin") or row.get("family") or csv_path.parent.name).strip(),
                        "in_portfolio_20": int(seq in portfolio_seqs[track]),
                        "iptm": iptm,
                        "ipsae": ipsae,
                        "binder_plddt": plddt,
                        "structure_path": sp,
                        "source_csv": rel_csv,
                        "sequence": seq,
                        "_priority": priority,
                        "_has_ipsae": 1 if ipsae != "" else 0,
                        "_has_struct": 1 if (sp and Path(sp).exists()) else 0,
                    }
                    key = (track, seq)
                    prev = records_by_key.get(key)
                    if prev is None or (
                        (rec["_has_ipsae"], rec["_has_struct"], rec["_priority"])
                        > (prev["_has_ipsae"], prev["_has_struct"], prev["_priority"])
                    ):
                        records_by_key[key] = rec

    records = sorted(records_by_key.values(), key=lambda r: (r["track"], r["design_id"]))
    return records


def _precheck_struct(rec: dict) -> dict:
    ok, ca_tot, chains = _inspect_structure_cif(rec["structure_path"])
    out = dict(rec)
    out["structure_exists"] = int(ok)
    out["structure_ca_total"] = ca_tot
    out["structure_chains"] = chains
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--other-tracks-dir", type=Path, default=ROOT / "other_tracks")
    ap.add_argument(
        "--frameworks-json",
        type=Path,
        default=ROOT / "other_tracks" / "track02_tnfa" / "data" / "vhh_frameworks.json",
    )
    ap.add_argument("--out-csv", type=Path, default=ROOT / "runs" / "cpu_developability_audit.csv")
    ap.add_argument("--export-manifest", type=Path, default=None, help="Collect candidates + structure metadata locally and write JSON.")
    ap.add_argument("--manifest-json", type=Path, default=None, help="Read pre-collected candidate manifest JSON.")
    ap.add_argument("--workers", type=int, default=64)
    args = ap.parse_args()

    frameworks = json.loads(args.frameworks_json.read_text(encoding="utf-8"))
    if args.manifest_json is not None:
        candidates = json.loads(args.manifest_json.read_text(encoding="utf-8"))
    else:
        candidates = _collect_candidates(args.other_tracks_dir)
    if not candidates:
        raise SystemExit("No candidate sequences discovered.")

    if args.export_manifest is not None:
        with mp.Pool(processes=min(args.workers, os.cpu_count() or 8)) as pool:
            enriched = pool.map(_precheck_struct, candidates, chunksize=max(1, len(candidates) // 16))
        args.export_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.export_manifest.write_text(json.dumps(enriched), encoding="utf-8")
        print(f"[cpu-audit] exported manifest with {len(enriched)} candidates -> {args.export_manifest}")
        return

    with mp.Pool(processes=args.workers, initializer=_init_worker, initargs=(frameworks,)) as pool:
        audited = pool.map(_audit_one, candidates, chunksize=max(1, len(candidates) // args.workers))

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(audited[0].keys())
    with args.out_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(audited)

    by_track = Counter(r["track"] for r in audited)
    struct_ok = sum(r["structure_exists"] for r in audited)
    print(f"[cpu-audit] wrote {len(audited)} unique candidates across Tracks 1-6 -> {args.out_csv}")
    print(f"[cpu-audit] by_track={dict(sorted(by_track.items()))} structures_verified={struct_ok}/{len(audited)}")


if __name__ == "__main__":
    main()
