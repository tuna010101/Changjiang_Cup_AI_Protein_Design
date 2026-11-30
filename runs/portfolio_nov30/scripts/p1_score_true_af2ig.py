#!/usr/bin/env python3
"""True AF2-IG (use_initial_guess=True, Bennett et al. 2023 / PXDesign protocol)
for all 53 P1 designs, seeded from each design's ESMFold2 complex CIF (cropped to target 193 aa + binder).
Computes true AF2-IG ipAE (Å), binder pLDDT, ipTM, binder CA RMSD vs ESM, and complex target-aligned binder CA RMSD.
NEVER prints raw sequences.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = pathlib.Path("/root/autodl-tmp/changjiang")
AF_PARAMS = ROOT / "tools/BindCraft/params"


def read_fasta(path: pathlib.Path) -> List[Tuple[str, str]]:
    items, cur, buf = [], None, []
    for ln in path.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            if cur is not None:
                items.append((cur, "".join(buf).upper()))
            cur = ln[1:].split()[0]
            buf = []
        else:
            buf.append(ln)
    if cur is not None:
        items.append((cur, "".join(buf).upper()))
    return items


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    diff = Pc @ R.T - Qc
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def target_aligned_binder_rmsd(t1: np.ndarray, b1: np.ndarray, t2: np.ndarray, b2: np.ndarray) -> float:
    t1m, t2m = t1.mean(axis=0), t2.mean(axis=0)
    P, Q = t1 - t1m, t2 - t2m
    U, _, Vt = np.linalg.svd(P.T @ Q)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    b1_al = (b1 - t1m) @ R.T + t2m
    diff = b1_al - b2
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def cif_to_cropped_pdb(cif_path: pathlib.Path, out_pdb: pathlib.Path) -> Tuple[np.ndarray, np.ndarray]:
    """Convert ESMFold2 complex CIF (chain A=219 target, chain B=binder) to clean 2-chain PDB
    cropped on chain A to author 17..209 (193 aa matching crystal core) + full chain B."""
    cols: List[str] = []
    in_atom = False
    atom_serial = 1
    lines = []
    t_ca, b_ca = [], []
    seen_ca = set()
    for raw in cif_path.read_text(errors="replace").splitlines():
        s = raw.strip()
        if s.startswith("_atom_site."):
            in_atom = True
            cols.append(s.split(".", 1)[1].strip())
            continue
        if in_atom and s.startswith("ATOM "):
            toks = s.split()
            if len(toks) < len(cols):
                continue
            r = dict(zip(cols, toks))
            alt = r.get("label_alt_id", ".")
            if alt not in (".", "?", "A"):
                continue
            ch = r.get("auth_asym_id", r.get("label_asym_id", "A"))
            if ch in (".", "?"):
                ch = r.get("label_asym_id", "A")
            resseq = int(r.get("label_seq_id", r.get("auth_seq_id", "0")))
            if ch == "A" and not (17 <= resseq <= 209):
                continue
            resname = r.get("label_comp_id", "ALA")[:3]
            aname = r.get("label_atom_id", "CA")
            elem = r.get("type_symbol", aname[0])[:2]
            x, y, z = float(r["Cartn_x"]), float(r["Cartn_y"]), float(r["Cartn_z"])
            new_resseq = (resseq - 16) if ch == "A" else resseq
            aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname:<4s}"
            lines.append(
                f"ATOM  {atom_serial:5d} {aname_fmt} {resname:>3s} {ch:1s}{new_resseq:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 50.00          {elem:>2s}\n"
            )
            atom_serial += 1
            if aname == "CA" and (ch, new_resseq) not in seen_ca:
                seen_ca.add((ch, new_resseq))
                if ch == "A":
                    t_ca.append([x, y, z])
                elif ch == "B":
                    b_ca.append([x, y, z])
        elif in_atom and s.startswith("#"):
            in_atom = False
    lines.append("END\n")
    out_pdb.write_text("".join(lines))
    return np.array(t_ca, dtype=np.float64), np.array(b_ca, dtype=np.float64)


def parse_pdb_ca(pdb_path: pathlib.Path) -> Tuple[np.ndarray, np.ndarray]:
    chains: Dict[str, List[np.ndarray]] = {"A": [], "B": []}
    seen = set()
    for ln in pdb_path.read_text().splitlines():
        if not ln.startswith("ATOM  ") or ln[12:16].strip() != "CA" or ln[16] not in (" ", "A"):
            continue
        ch = ln[21].strip() or "A"
        rnum = int(ln[22:26].strip())
        if (ch, rnum) in seen:
            continue
        seen.add((ch, rnum))
        if ch in chains:
            chains[ch].append(np.array([float(ln[30:38]), float(ln[38:46]), float(ln[46:54])], dtype=np.float64))
    return np.array(chains["A"], dtype=np.float64), np.array(chains["B"], dtype=np.float64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--num_recycles", type=int, default=3)
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    in_pdb_dir = out_dir / "seed_pdbs"
    pred_dir = out_dir / "pred_pdbs"
    json_dir = out_dir / "metrics"
    for d in (out_dir, in_pdb_dir, pred_dir, json_dir):
        d.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "af2ig_true_summary.csv"

    items = read_fasta(pathlib.Path(args.fasta))
    cif_dir = ROOT / "runs/portfolio_nov30/p1_esm_s0/esmfold2/structures"

    done: Dict[str, dict] = {}
    for jf in json_dir.glob("*.json"):
        try:
            r = json.loads(jf.read_text())
            if r.get("status") == "ok" and r.get("design_id"):
                done[r["design_id"]] = r
        except Exception:
            pass

    todo = [(did, seq) for did, seq in items if did not in done]
    print(f"[TRUE-AF2-IG] Total={len(items)}, cached={len(done)}, todo={len(todo)}", flush=True)

    if todo:
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.80")
        from colabdesign import mk_afdesign_model, clear_mem

        by_len: Dict[int, List[Tuple[str, str]]] = {}
        for did, seq in todo:
            by_len.setdefault(len(seq), []).append((did, seq))

        for b_len in sorted(by_len.keys()):
            group = by_len[b_len]
            print(f"[TRUE-AF2-IG] Length={b_len} ({len(group)} designs)...", flush=True)
            clear_mem()
            af_model = mk_afdesign_model(
                protocol="binder",
                num_recycles=args.num_recycles,
                data_dir=str(AF_PARAMS),
                use_multimer=False,
                use_initial_guess=True,
                use_initial_atom_pos=False,
            )
            for did, seq in group:
                t0 = time.time()
                try:
                    cif_p = cif_dir / f"{did}.cif"
                    seed_pdb = in_pdb_dir / f"{did}.pdb"
                    ref_t, ref_b = cif_to_cropped_pdb(cif_p, seed_pdb)
                    af_model.prep_inputs(
                        pdb_filename=str(seed_pdb),
                        chain="A",
                        binder_chain="B",
                        binder_len=b_len,
                        use_binder_template=True,
                        rm_target_seq=False,
                        rm_target_sc=False,
                        rm_template_ic=True,
                    )
                    iptms, ipaes, b_plddts, b_rmsds, c_rmsds = [], [], [], [], []
                    for m_idx in (0, 1):
                        af_model.predict(seq=seq, models=[m_idx], num_recycles=args.num_recycles, verbose=False)
                        log = af_model.aux["log"]
                        pp = pred_dir / f"{did}_ig_m{m_idx+1}.pdb"
                        af_model.save_pdb(str(pp))
                        plddt_all = np.asarray(af_model.aux["plddt"], dtype=np.float64)
                        b_plddts.append(float(plddt_all[-b_len:].mean()))
                        iptms.append(float(log["i_ptm"]))
                        ipaes.append(float(log["i_pae"]) * 31.0)
                        pt, pb = parse_pdb_ca(pp)
                        if len(pt) == len(ref_t) and len(pb) == len(ref_b):
                            b_rmsds.append(kabsch_rmsd(pb, ref_b))
                            c_rmsds.append(target_aligned_binder_rmsd(pt, pb, ref_t, ref_b))
                    rec = {
                        "design_id": did,
                        "length": b_len,
                        "status": "ok",
                        "elapsed_sec": round(time.time() - t0, 1),
                        "true_ig_iptm_mean": round(float(np.mean(iptms)), 4),
                        "true_ig_ipae_A_mean": round(float(np.mean(ipaes)), 3),
                        "true_ig_ipae_A_min": round(float(np.min(ipaes)), 3),
                        "true_ig_binder_plddt_mean": round(float(np.mean(b_plddts)), 4),
                        "true_ig_binder_rmsd_A": round(float(np.mean(b_rmsds)), 3) if b_rmsds else np.nan,
                        "true_ig_complex_rmsd_A": round(float(np.mean(c_rmsds)), 3) if c_rmsds else np.nan,
                        "pass_pxd_af2ig_5gates": bool(
                            float(np.mean(ipaes)) < 7.0
                            and float(np.mean(b_plddts)) > 0.90
                            and (float(np.mean(b_rmsds)) < 1.5 if b_rmsds else False)
                            and (float(np.mean(c_rmsds)) < 2.5 if c_rmsds else False)
                        ),
                    }
                    (json_dir / f"{did}.json").write_text(json.dumps(rec, indent=2))
                    done[did] = rec
                    print(
                        f"  [{len(done)}/{len(items)}] {did} | ipTM={rec['true_ig_iptm_mean']:.3f} "
                        f"ipAE={rec['true_ig_ipae_A_mean']:.2f}Å b_pLDDT={rec['true_ig_binder_plddt_mean']:.3f} "
                        f"bRMSD={rec['true_ig_binder_rmsd_A']}Å cRMSD={rec['true_ig_complex_rmsd_A']}Å ({rec['elapsed_sec']}s)",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"  [ERR] {did}: {exc}", flush=True)
                    rec = {"design_id": did, "length": b_len, "status": f"error: {exc}"}
                    (json_dir / f"{did}.json").write_text(json.dumps(rec, indent=2))
                    done[did] = rec
                pd.DataFrame([done[d] for d, _ in items if d in done]).to_csv(out_csv, index=False)

    df_out = pd.DataFrame([done[d] for d, _ in items if d in done])
    df_out.to_csv(out_csv, index=False)
    print(f"[TRUE-AF2-IG] DONE: {len(df_out)} rows written to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
