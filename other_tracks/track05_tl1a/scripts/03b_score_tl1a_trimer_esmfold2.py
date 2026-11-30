#!/usr/bin/env python3
"""Official single-run ESMFold2 ipSAE on the 2RE9 biological homotrimer.

Complex input is four chains, not a fused peptide:
  A, B, C = O95150 Leu72–Leu251 (180 aa each) with the prefetched monomer target.a3m
  D       = binder, single sequence, no MSA, no template

Inference matches scripts/03_score_tl1a_esmfold2.py: seed 0, 1 diffusion sample,
num_loops=20, num_sampling_steps=200, esmc bf16, triangle/OPM chunk size 64.
ipSAE treats A+B+C (540 aa) as the target and D as the binder.

The first design (tl1a_floor_l87_s519071, 540+87=627 aa) is a VRAM probe.
An OOM on that probe stops the process before any further sequences are folded.
Dimer ipSAE from esmfold2_official_scores.csv is joined for comparison.
Structures go under runs/02_esmfold2_official/trimer/ so dimer metrics are left intact.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
HF_CACHE = ROOT / "cache" / "mosaic" / "huggingface"
os.environ.setdefault("HF_HOME", str(HF_CACHE))
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np

from ipsae_utils import compute_ipsae_from_pae, compute_sequence_developability

_spec = importlib.util.spec_from_file_location(
    "tl1a_dimer_score",
    TRACK / "scripts" / "03_score_tl1a_esmfold2.py",
)
dimer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dimer)

UNIPROT_START = 72
CHAIN_LEN = 180
TARGET_CHAINS = ("A", "B", "C")
BINDER_CHAIN = "D"
PROBE_ID = "tl1a_floor_l87_s519071"
CHUNK_SIZE = 64
SEED = 0
# DR3 DE-loop + cleft floor used by the full-trimer BindCraft campaign.
HOTSPOT = {"A": (207, 208, 209, 241), "B": (175, 187, 188, 190, 192)}
HOTSPOT_AA = {
    207: "N", 208: "W", 209: "F", 241: "E",
    175: "D", 187: "S", 188: "Y", 190: "E", 192: "T",
    176: "S",
}

OUT_ROOT = TRACK / "runs" / "02_esmfold2_official"
PILOT_CSV = OUT_ROOT / "esmfold2_trimer_pilot.csv"
BINDCRAFT_CSV = OUT_ROOT / "esmfold2_trimer_bindcraft.csv"
PROBE_JSON = OUT_ROOT / "esmfold2_trimer_probe.json"
STRUCT_DIR = OUT_ROOT / "trimer" / "structures"
JSON_DIR = OUT_ROOT / "trimer" / "metrics"

CSV_FIELDS = [
    "design_id", "origin", "length", "n_cys", "complex_aa", "sequence",
    "dimer_ipsae_max", "dimer_iptm", "dimer_ptm", "dimer_plddt_binder",
    "dimer_min_chainC_heavy_A", "dimer_n_chainC_clash_2p2", "dimer_elapsed_sec",
    "trimer_ipsae_max", "trimer_ipsae_b2t", "trimer_ipsae_t2b", "trimer_ipsae_d0chn_max",
    "trimer_iptm", "trimer_ptm", "trimer_pae_inter", "trimer_pae_top50",
    "trimer_plddt_target", "trimer_plddt_binder", "trimer_elapsed_sec",
    "delta_ipsae_trimer_minus_dimer",
    "n_hotspot_ca_10A", "n_floor_legacy_ca_10A", "n_rim_ca_10A",
    "align_rmsd_ABC",
    "min_pred_chainA_heavy_A", "min_pred_chainB_heavy_A", "min_pred_chainC_heavy_A",
    "n_pred_chainC_clash_2p2", "n_pred_target_clash_2p2",
    "min_crystal_chainC_heavy_A", "n_crystal_chainC_clash_2p2",
    "min_glycan_heavy_model_A", "min_glycan_heavy_crystal_A",
    "chunk_size", "precision",
    "torch_peak_alloc_gb", "torch_peak_reserved_gb", "nvidia_smi_peak_mib",
    "status",
]


def read_dimer_table(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    rows = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rows[row["design_id"]] = row
    return rows


def top_from_dimer(table: dict[str, dict], n: int = 8) -> list[dict]:
    ranked = sorted(table.values(), key=lambda r: float(r["esmfold2_ipsae_max"]), reverse=True)
    return ranked[:n]


def fasta_items(path: Path, origin: str) -> list[tuple[str, str, str]]:
    if not path.is_file():
        return []
    return [(name, seq, origin) for name, seq in dimer.read_fasta(path)]


def assert_hotspots(wt: str) -> None:
    for uniprot, aa in HOTSPOT_AA.items():
        got = wt[uniprot - UNIPROT_START]
        if got != aa:
            raise RuntimeError(f"WT UniProt {uniprot} is {got}, expected {aa}")
    print(
        "[hotspot] WT check passed: "
        + " ".join(f"{u}{HOTSPOT_AA[u]}" for u in (207, 208, 209, 241, 175, 187, 188, 190, 192)),
        flush=True,
    )


def self_check_trimer(crystal) -> None:
    ca = np.concatenate([crystal[name]["ca"] for name in TARGET_CHAINS], axis=0)
    apply = dimer.kabsch_apply(ca, ca)
    moved = apply(ca)
    rmsd = float(np.sqrt(np.mean(np.sum((moved - ca) ** 2, axis=-1))))
    if rmsd > 1e-4:
        raise RuntimeError(f"Trimer crystal self-alignment RMSD {rmsd}")
    print(
        f"[geometry] trimer crystal self-check RMSD={rmsd:.2e} "
        f"chains=A,B,C CA={ca.shape[0]}",
        flush=True,
    )


def parse_prediction(pred_st, wt: str):
    parsed = {}
    for chain in pred_st[0]:
        residues = dimer.polymer_residues(chain)
        if not residues:
            continue
        seq = "".join(dimer.AA3[res.name] for res in residues)
        ca, heavy, _uniprot = dimer.ca_and_heavy(residues)
        if seq == wt:
            uniprot = [UNIPROT_START + i for i in range(len(residues))]
            ca_u = {u: ca[i] for i, u in enumerate(uniprot)}
        else:
            uniprot = [UNIPROT_START + i for i in range(len(residues))]
            ca_u = {u: ca[i] for i, u in enumerate(uniprot)}
        parsed[chain.name] = {
            "seq": seq,
            "ca": ca,
            "heavy": heavy,
            "ca_u": ca_u,
            "uniprot": uniprot,
            "residues": residues,
        }
    return parsed


def glycan_heavy(chain, residues) -> list[np.ndarray]:
    blocks = []
    for i, res in enumerate(residues):
        if UNIPROT_START + i not in dimer.GLYCANS:
            continue
        atoms = np.array(
            [[atom.pos.x, atom.pos.y, atom.pos.z] for atom in res if atom.element.name != "H"],
            dtype=np.float64,
        )
        if atoms.size:
            blocks.append(atoms)
    return blocks


def geometry_vs_trimer_abc(pred_st, binder_len: int, crystal, wt: str) -> dict:
    parsed = parse_prediction(pred_st, wt)
    out = {
        "n_hotspot_ca_10A": 0,
        "n_floor_legacy_ca_10A": 0,
        "n_rim_ca_10A": 0,
        "align_rmsd_ABC": None,
        "min_pred_chainA_heavy_A": None,
        "min_pred_chainB_heavy_A": None,
        "min_pred_chainC_heavy_A": None,
        "n_pred_chainC_clash_2p2": 0,
        "n_pred_target_clash_2p2": 0,
        "min_crystal_chainC_heavy_A": None,
        "n_crystal_chainC_clash_2p2": 0,
        "min_glycan_heavy_model_A": None,
        "min_glycan_heavy_crystal_A": None,
        "geometry_note": "",
    }
    targets = []
    binder = None
    for name in TARGET_CHAINS:
        rec = parsed.get(name)
        if rec is None or rec["seq"] != wt:
            out["geometry_note"] = f"missing WT chain {name}; saw {sorted(parsed)}"
            return out
        targets.append((name, rec))
    binder_rec = parsed.get(BINDER_CHAIN)
    if binder_rec is None or binder_rec["seq"] == wt:
        others = [(name, rec) for name, rec in parsed.items() if rec["seq"] != wt]
        if len(others) == 1:
            binder_rec = others[0][1]
            out["geometry_note"] = f"binder chain name {others[0][0]} (expected {BINDER_CHAIN})"
        else:
            out["geometry_note"] = f"binder parse failed; chains={sorted(parsed)}"
            return out
    binder = binder_rec
    if binder["ca"].shape[0] != binder_len:
        note = f"binder CA {binder['ca'].shape[0]} != {binder_len}"
        out["geometry_note"] = (out["geometry_note"] + "; " + note).strip("; ")

    hotspot_n = 0
    for name, sites in HOTSPOT.items():
        hotspot_n += dimer.contacts_10a(parsed[name]["ca_u"], binder["ca"], sites)
    legacy_n = 0
    for name, sites in dimer.FLOOR.items():
        legacy_n += dimer.contacts_10a(parsed[name]["ca_u"], binder["ca"], sites)
    rim_n = 0
    for name, sites in dimer.RIM.items():
        rim_n += dimer.contacts_10a(parsed[name]["ca_u"], binder["ca"], sites)
    out["n_hotspot_ca_10A"] = hotspot_n
    out["n_floor_legacy_ca_10A"] = legacy_n
    out["n_rim_ca_10A"] = rim_n

    pred_mins = []
    for name in TARGET_CHAINS:
        dist = dimer.min_dist(binder["heavy"], parsed[name]["heavy"])
        key = f"min_pred_chain{name}_heavy_A"
        out[key] = round(dist, 2) if np.isfinite(dist) else None
        if np.isfinite(dist):
            pred_mins.append(dist)
    out["n_pred_chainC_clash_2p2"] = dimer.n_close(binder["heavy"], parsed["C"]["heavy"], 2.2)
    target_heavy = np.concatenate([parsed[name]["heavy"] for name in TARGET_CHAINS], axis=0)
    out["n_pred_target_clash_2p2"] = dimer.n_close(binder["heavy"], target_heavy, 2.2)

    gly_model = []
    for name in TARGET_CHAINS:
        chain = pred_st[0][name]
        residues = dimer.polymer_residues(chain)
        for block in glycan_heavy(chain, residues):
            gly_model.append(dimer.min_dist(binder["heavy"], block))
    if gly_model:
        out["min_glycan_heavy_model_A"] = round(min(gly_model), 2)

    def common_ca(rec, crystal_chain):
        pred_pts = []
        xtal_pts = []
        for uniprot, xyz in rec["ca_u"].items():
            if uniprot in crystal_chain["ca_u"]:
                pred_pts.append(xyz)
                xtal_pts.append(crystal_chain["ca_u"][uniprot])
        return np.asarray(pred_pts, dtype=np.float64), np.asarray(xtal_pts, dtype=np.float64)

    mobile_parts = []
    target_parts = []
    for name in TARGET_CHAINS:
        pred_pts, xtal_pts = common_ca(parsed[name], crystal[name])
        if pred_pts.shape[0] < 50:
            out["geometry_note"] = (out["geometry_note"] + f"; chain {name} common CA {pred_pts.shape[0]}").strip("; ")
            return out
        mobile_parts.append(pred_pts)
        target_parts.append(xtal_pts)
    mobile = np.concatenate(mobile_parts, axis=0)
    target = np.concatenate(target_parts, axis=0)
    apply = dimer.kabsch_apply(mobile, target)
    aligned = apply(mobile)
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=-1))))
    binder_h = apply(binder["heavy"])
    out["align_rmsd_ABC"] = round(rmsd, 3)
    xtal_c = crystal["C"]["heavy"]
    dist_c = dimer.min_dist(binder_h, xtal_c)
    out["min_crystal_chainC_heavy_A"] = round(dist_c, 2) if np.isfinite(dist_c) else None
    out["n_crystal_chainC_clash_2p2"] = dimer.n_close(binder_h, xtal_c, 2.2)
    gly_xtal = []
    for name in TARGET_CHAINS:
        for gly in dimer.GLYCANS:
            atoms = crystal[name]["heavy_u"].get(gly)
            if atoms is not None and len(atoms):
                gly_xtal.append(dimer.min_dist(binder_h, atoms))
    if gly_xtal:
        out["min_glycan_heavy_crystal_A"] = round(min(gly_xtal), 2)
    return out


class VramPoller:
    def __init__(self) -> None:
        self.peak_mib = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> int:
        self._stop.set()
        self._thread.join(timeout=2)
        return self.peak_mib

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=5,
                )
                used = int(out.strip().splitlines()[0])
                if used > self.peak_mib:
                    self.peak_mib = used
            except Exception:
                pass
            self._stop.wait(0.4)


def torch_peaks_gb(torch) -> tuple[float, float]:
    alloc = torch.cuda.max_memory_allocated() / 1e9
    reserved = torch.cuda.max_memory_reserved() / 1e9
    return alloc, reserved


def is_oom(exc: BaseException) -> bool:
    name = type(exc).__name__
    if name == "OutOfMemoryError":
        return True
    text = str(exc).lower()
    return "out of memory" in text or "cuda oom" in text


def load_model(torch):
    from esm.models.esmfold2 import EsmFold2Model

    t0 = time.time()
    model = EsmFold2Model.from_pretrained(
        "biohub/ESMFold2",
        cache_dir=str(HF_CACHE),
        device="cuda",
        esmc_precision="bf16",
        local_files_only=True,
    ).eval()
    try:
        model.set_kernel_backend("fused")
        backend = "fused"
    except Exception as exc:
        print(f"[esmfold2-trimer] fused backend unavailable ({exc}); reference kernels", flush=True)
        model.set_kernel_backend(None)
        backend = "reference"
    model.set_chunk_size(CHUNK_SIZE)
    alloc, reserved = torch_peaks_gb(torch)
    print(
        f"[esmfold2-trimer] Loaded in {time.time() - t0:.1f}s | backend={backend} "
        f"chunk={CHUNK_SIZE} precision=bf16 | torch_alloc={torch.cuda.memory_allocated() / 1e9:.2f} GB "
        f"torch_peak_alloc={alloc:.2f} GB torch_peak_reserved={reserved:.2f} GB",
        flush=True,
    )
    return model


def fold_one(model, builder, torch, wt, target_msa, design_id, bseq, origin, crystal, poller: VramPoller) -> dict:
    from esm.models.esmfold2 import ProteinInput, StructurePredictionInput

    ts = time.time()
    b_len = len(bseq)
    complex_aa = 3 * CHAIN_LEN + b_len
    spi = StructurePredictionInput(
        sequences=[
            ProteinInput(id="A", sequence=wt, msa=target_msa),
            ProteinInput(id="B", sequence=wt, msa=target_msa),
            ProteinInput(id="C", sequence=wt, msa=target_msa),
            ProteinInput(id=BINDER_CHAIN, sequence=bseq, msa=None),
        ]
    )
    res = builder.fold(
        model,
        spi,
        num_loops=20,
        num_sampling_steps=200,
        num_diffusion_samples=1,
        seed=SEED,
        complex_id=design_id,
    )
    pae = res.pae.detach().cpu().float().numpy()
    if pae.ndim == 3:
        pae = pae[0]
    plddt = res.plddt.detach().cpu().float().numpy()
    if plddt.ndim == 2:
        plddt = plddt[0]
    if float(plddt.max()) <= 1.5:
        plddt = plddt * 100.0
    target_len = 3 * CHAIN_LEN
    if pae.shape != (complex_aa, complex_aa):
        raise RuntimeError(f"{design_id} PAE shape {pae.shape} != {(complex_aa, complex_aa)}")
    if plddt.shape[0] != complex_aa:
        raise RuntimeError(f"{design_id} pLDDT length {plddt.shape[0]} != {complex_aa}")
    iptm = float(res.iptm) if res.iptm is not None else 0.0
    ptm = float(res.ptm) if res.ptm is not None else 0.0
    ipsae = compute_ipsae_from_pae(pae, target_len=target_len, binder_len=b_len, target_first=True)

    STRUCT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_DIR.mkdir(parents=True, exist_ok=True)
    cif_path = STRUCT_DIR / f"{design_id}.cif"
    pdb_path = STRUCT_DIR / f"{design_id}.pdb"
    cif_str = res.complex.to_mmcif_string() if hasattr(res.complex, "to_mmcif_string") else res.complex.to_mmcif()
    cif_path.write_text(cif_str)
    import gemmi

    pred_st = gemmi.read_structure(str(cif_path))
    pred_st.write_pdb(str(pdb_path))
    geom = geometry_vs_trimer_abc(pred_st, b_len, crystal, wt)
    alloc, reserved = torch_peaks_gb(torch)
    rec = {
        "design_id": design_id,
        "origin": origin,
        "model": "esmfold2",
        "target_chains": "A+B+C",
        "binder_chain": BINDER_CHAIN,
        "protocol": "seed=0,samples=1,no_template,target_msa_only,binder_msa=none,chunk=64,bf16",
        "complex_aa": complex_aa,
        "elapsed_sec": round(time.time() - ts, 2),
        "iptm": round(iptm, 4),
        "ptm": round(ptm, 4),
        "ipsae_max": round(ipsae["ipsae_max"], 4),
        "ipsae_b2t": round(ipsae["ipsae_binder_to_target"], 4),
        "ipsae_t2b": round(ipsae["ipsae_target_to_binder"], 4),
        "ipsae_d0chn_max": round(ipsae["ipsae_d0chn_max"], 4),
        "pae_inter": round(ipsae["pae_interaction"], 3),
        "pae_top50": round(ipsae["pae_interface_top50"], 3),
        "plddt_target": round(float(plddt[:target_len].mean()), 2),
        "plddt_binder": round(float(plddt[target_len:].mean()), 2),
        "torch_peak_alloc_gb": round(alloc, 2),
        "torch_peak_reserved_gb": round(reserved, 2),
        "nvidia_smi_peak_mib": poller.peak_mib,
        "status": "ok",
        **{k: v for k, v in geom.items() if k != "geometry_note"},
        "geometry_note": geom.get("geometry_note") or "",
    }
    (JSON_DIR / f"{design_id}.json").write_text(json.dumps(rec, indent=2))
    print(
        f"[esmfold2-trimer] {design_id} L={b_len} complex={complex_aa} origin={origin} | "
        f"ipSAE={rec['ipsae_max']:.3f} ipTM={rec['iptm']:.3f} pLDDT_b={rec['plddt_binder']:.1f} | "
        f"hotspot10A={rec['n_hotspot_ca_10A']} predC={rec['min_pred_chainC_heavy_A']} "
        f"xtalC={rec['min_crystal_chainC_heavy_A']} clashC={rec['n_pred_chainC_clash_2p2']} | "
        f"{rec['elapsed_sec']:.1f}s peak_alloc={alloc:.2f}GB nvidia={poller.peak_mib}MiB",
        flush=True,
    )
    return rec


def blank_dimer() -> dict:
    return {
        "dimer_ipsae_max": "",
        "dimer_iptm": "",
        "dimer_ptm": "",
        "dimer_plddt_binder": "",
        "dimer_min_chainC_heavy_A": "",
        "dimer_n_chainC_clash_2p2": "",
        "dimer_elapsed_sec": "",
        "delta_ipsae_trimer_minus_dimer": "",
    }


def row_from(item: dict, rec: dict | None, status: str) -> dict:
    seq = item["sequence"]
    dev = compute_sequence_developability(seq)
    row = {key: "" for key in CSV_FIELDS}
    row.update({
        "design_id": item["design_id"],
        "origin": item["origin"],
        "length": len(seq),
        "n_cys": dev["n_cys"],
        "complex_aa": 3 * CHAIN_LEN + len(seq),
        "sequence": seq,
        "chunk_size": CHUNK_SIZE,
        "precision": "bf16",
        "status": status,
    })
    row.update(item.get("dimer") or blank_dimer())
    if rec:
        row.update({
            "trimer_ipsae_max": rec["ipsae_max"],
            "trimer_ipsae_b2t": rec["ipsae_b2t"],
            "trimer_ipsae_t2b": rec["ipsae_t2b"],
            "trimer_ipsae_d0chn_max": rec["ipsae_d0chn_max"],
            "trimer_iptm": rec["iptm"],
            "trimer_ptm": rec["ptm"],
            "trimer_pae_inter": rec["pae_inter"],
            "trimer_pae_top50": rec["pae_top50"],
            "trimer_plddt_target": rec["plddt_target"],
            "trimer_plddt_binder": rec["plddt_binder"],
            "trimer_elapsed_sec": rec["elapsed_sec"],
            "n_hotspot_ca_10A": rec.get("n_hotspot_ca_10A", ""),
            "n_floor_legacy_ca_10A": rec.get("n_floor_legacy_ca_10A", ""),
            "n_rim_ca_10A": rec.get("n_rim_ca_10A", ""),
            "align_rmsd_ABC": rec.get("align_rmsd_ABC", ""),
            "min_pred_chainA_heavy_A": rec.get("min_pred_chainA_heavy_A", ""),
            "min_pred_chainB_heavy_A": rec.get("min_pred_chainB_heavy_A", ""),
            "min_pred_chainC_heavy_A": rec.get("min_pred_chainC_heavy_A", ""),
            "n_pred_chainC_clash_2p2": rec.get("n_pred_chainC_clash_2p2", ""),
            "n_pred_target_clash_2p2": rec.get("n_pred_target_clash_2p2", ""),
            "min_crystal_chainC_heavy_A": rec.get("min_crystal_chainC_heavy_A", ""),
            "n_crystal_chainC_clash_2p2": rec.get("n_crystal_chainC_clash_2p2", ""),
            "min_glycan_heavy_model_A": rec.get("min_glycan_heavy_model_A", ""),
            "min_glycan_heavy_crystal_A": rec.get("min_glycan_heavy_crystal_A", ""),
            "torch_peak_alloc_gb": rec.get("torch_peak_alloc_gb", ""),
            "torch_peak_reserved_gb": rec.get("torch_peak_reserved_gb", ""),
            "nvidia_smi_peak_mib": rec.get("nvidia_smi_peak_mib", ""),
            "status": rec.get("status", status),
        })
        if row["dimer_ipsae_max"] != "":
            row["delta_ipsae_trimer_minus_dimer"] = round(float(rec["ipsae_max"]) - float(row["dimer_ipsae_max"]), 4)
    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def dimer_fields(src: dict | None) -> dict:
    if not src:
        return blank_dimer()
    return {
        "dimer_ipsae_max": src.get("esmfold2_ipsae_max", ""),
        "dimer_iptm": src.get("esmfold2_iptm", ""),
        "dimer_ptm": src.get("esmfold2_ptm", ""),
        "dimer_plddt_binder": src.get("esmfold2_plddt_binder", ""),
        "dimer_min_chainC_heavy_A": src.get("esmfold2_min_chainC_heavy_A", ""),
        "dimer_n_chainC_clash_2p2": src.get("esmfold2_n_chainC_clash_2p2", ""),
        "dimer_elapsed_sec": src.get("esmfold2_elapsed_sec", ""),
        "delta_ipsae_trimer_minus_dimer": "",
    }


def build_pilot_panel(dimer_table: dict[str, dict]) -> list[dict]:
    top = top_from_dimer(dimer_table, 8)
    by_id = {row["design_id"]: row for row in top}
    if PROBE_ID not in by_id:
        raise SystemExit(f"Probe design {PROBE_ID} is not in the top 8 of esmfold2_official_scores.csv")
    ordered = [by_id[PROBE_ID]] + [row for row in top if row["design_id"] != PROBE_ID]
    panel = []
    seen = set()

    def add(design_id: str, seq: str, origin: str, src: dict | None):
        design_id = design_id.strip().split()[0]
        seq = "".join(seq.split()).upper()
        if not design_id or design_id in seen:
            return
        if any(aa not in "ARNDCQEGHILKMFPSTWYV" for aa in seq):
            print(f"[panel] skip {design_id}: nonstandard residue", flush=True)
            return
        seen.add(design_id)
        panel.append({
            "design_id": design_id,
            "sequence": seq,
            "origin": origin,
            "dimer": dimer_fields(src),
        })

    for row in ordered:
        add(row["design_id"], row["sequence"], row["origin"], row)
    colab = TRACK / "runs" / "01_generation" / "colab_a100" / "designs_colab.fasta"
    for design_id, seq, origin in fasta_items(colab, "colab_a100"):
        add(design_id, seq, origin, dimer_table.get(design_id))
    harvested = TRACK / "runs" / "01_generation" / "pxdesign_web" / "harvested_designs.fasta"
    if harvested.is_file():
        n_before = len(panel)
        for design_id, seq, origin in fasta_items(harvested, "pxdesign_harvested"):
            add(design_id, seq, origin, dimer_table.get(design_id))
        print(f"[panel] harvested designs added: {len(panel) - n_before}", flush=True)
    else:
        print(f"[panel] no harvested FASTA at {harvested}", flush=True)
    print(
        "[panel] "
        + ", ".join(f"{item['design_id']}({len(item['sequence'])})" for item in panel),
        flush=True,
    )
    return panel


def collect_finished_bindcraft(bindcraft_dir: Path, dimer_table: dict[str, dict]) -> list[dict]:
    """Sequences that reached MPNN or the accepted-filter table. Raw trajectories are not scored."""
    panel = []
    seen = set()

    def add(design_id: str, seq: str, origin: str):
        design_id = design_id.strip().split()[0].replace("/", "_")
        seq = "".join(seq.split()).upper()
        if not design_id or design_id in seen or not seq:
            return
        if any(aa not in "ARNDCQEGHILKMFPSTWYV" for aa in seq):
            print(f"[bindcraft] skip {design_id}: nonstandard residue", flush=True)
            return
        seen.add(design_id)
        panel.append({
            "design_id": design_id,
            "sequence": seq,
            "origin": origin,
            "dimer": dimer_fields(dimer_table.get(design_id)),
        })

    for csv_name, origin in (
        ("mpnn_design_stats.csv", "bindcraft_trimer_mpnn"),
        ("final_design_stats.csv", "bindcraft_trimer_accepted"),
    ):
        path = bindcraft_dir / csv_name
        if not path.is_file():
            continue
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                add(row.get("Design") or "", row.get("Sequence") or "", origin)
    seq_dir = bindcraft_dir / "MPNN" / "Sequences"
    if seq_dir.is_dir():
        for path in sorted(seq_dir.glob("*.fasta")):
            for design_id, seq in dimer.read_fasta(path):
                add(design_id, seq, "bindcraft_trimer_mpnn_fasta")
    return panel


def score_panel(panel: list[dict], csv_path: Path, probe_gate: bool) -> int:
    import torch
    from esm.models.esmfold2 import ESMFold2InputBuilder
    from esm.utils.msa import MSA

    assert torch.cuda.is_available(), "CUDA is not available in esmfold2_uv"
    print(
        f"[esmfold2-trimer] Device: {torch.cuda.get_device_name(0)} | torch {torch.__version__}",
        flush=True,
    )
    wt = dimer.read_wt()
    assert_hotspots(wt)
    _crystal_path, crystal = dimer.load_crystal()
    self_check_trimer(crystal)

    a3m = TRACK / "data" / "pdbs" / "target.a3m"
    target_msa = MSA.from_a3m(path=str(a3m), remove_insertions=True, max_sequences=8192)
    query = target_msa.sequences[0].replace("-", "")
    if query != wt:
        raise RuntimeError(f"target.a3m query length {len(query)} does not match WT {len(wt)}")
    print(
        f"[esmfold2-trimer] MSA seqs={len(target_msa.sequences)} "
        f"target_chain={CHAIN_LEN} trimer={3 * CHAIN_LEN} panel={len(panel)}",
        flush=True,
    )

    results = {}
    todo = []
    for item in panel:
        jf = JSON_DIR / f"{item['design_id']}.json"
        if jf.is_file():
            results[item["design_id"]] = json.loads(jf.read_text())
            print(f"[esmfold2-trimer] cached {item['design_id']}", flush=True)
        else:
            todo.append(item)

    rows = [row_from(item, results.get(item["design_id"]), "cached" if item["design_id"] in results else "pending") for item in panel]
    write_csv(csv_path, rows)

    if not todo:
        print(f"[DONE] all {len(panel)} designs were cached | csv={csv_path}", flush=True)
        print_comparison(rows)
        return 0

    torch.cuda.reset_peak_memory_stats()
    poller = VramPoller()
    poller.start()
    model = load_model(torch)
    ccd_candidates = sorted((HF_CACHE / "models--biohub--ESMFold2" / "snapshots").glob("*/ccd.pkl"))
    ccd_dir = ccd_candidates[0].parent if ccd_candidates else None
    builder = ESMFold2InputBuilder(ccd_cache=ccd_dir)

    exit_code = 0
    for idx, item in enumerate(todo):
        design_id = item["design_id"]
        is_probe = probe_gate and idx == 0
        if is_probe:
            print(
                f"[probe] START {design_id} binder={len(item['sequence'])} "
                f"complex={3 * CHAIN_LEN + len(item['sequence'])} "
                f"chunk={CHUNK_SIZE} precision=bf16 seed=0 samples=1",
                flush=True,
            )
        try:
            rec = fold_one(
                model, builder, torch, wt, target_msa,
                design_id, item["sequence"], item["origin"], crystal, poller,
            )
        except Exception as exc:
            if not is_oom(exc):
                poller.stop()
                raise
            alloc, reserved = torch_peaks_gb(torch)
            smi = poller.peak_mib
            payload = {
                "design_id": design_id,
                "status": "oom",
                "complex_aa": 3 * CHAIN_LEN + len(item["sequence"]),
                "chunk_size": CHUNK_SIZE,
                "precision": "bf16",
                "torch_peak_alloc_gb": round(alloc, 3),
                "torch_peak_reserved_gb": round(reserved, 3),
                "nvidia_smi_peak_mib": smi,
                "error": str(exc).splitlines()[-1][:500],
            }
            oom_path = PROBE_JSON if is_probe else (OUT_ROOT / "esmfold2_trimer_oom.json")
            oom_path.write_text(json.dumps(payload, indent=2))
            print(
                f"[OOM] STOP {design_id} complex={payload['complex_aa']} "
                f"torch_peak_alloc={alloc:.2f} GB torch_peak_reserved={reserved:.2f} GB "
                f"nvidia_smi_peak={smi} MiB",
                flush=True,
            )
            print(f"[OOM] {payload['error']}", flush=True)
            # Keep rows already scored. Do not fold anything else.
            rows = [row_from(it, results.get(it["design_id"]), "ok" if it["design_id"] in results else "not_scored_after_oom") for it in panel]
            oom_row = row_from(item, None, "oom")
            oom_row["torch_peak_alloc_gb"] = round(alloc, 2)
            oom_row["torch_peak_reserved_gb"] = round(reserved, 2)
            oom_row["nvidia_smi_peak_mib"] = smi
            rows = [oom_row if r["design_id"] == design_id else r for r in rows]
            write_csv(csv_path, rows)
            exit_code = 2
            break
        results[design_id] = rec
        if is_probe:
            payload = {
                "design_id": design_id,
                "status": "fit",
                "complex_aa": rec["complex_aa"],
                "elapsed_sec": rec["elapsed_sec"],
                "ipsae_max": rec["ipsae_max"],
                "iptm": rec["iptm"],
                "plddt_binder": rec["plddt_binder"],
                "chunk_size": CHUNK_SIZE,
                "precision": "bf16",
                "torch_peak_alloc_gb": rec["torch_peak_alloc_gb"],
                "torch_peak_reserved_gb": rec["torch_peak_reserved_gb"],
                "nvidia_smi_peak_mib": rec["nvidia_smi_peak_mib"],
            }
            PROBE_JSON.write_text(json.dumps(payload, indent=2))
            print(
                f"[probe] FIT {design_id} complex={rec['complex_aa']} "
                f"runtime={rec['elapsed_sec']:.1f}s "
                f"torch_peak_alloc={rec['torch_peak_alloc_gb']:.2f} GB "
                f"torch_peak_reserved={rec['torch_peak_reserved_gb']:.2f} GB "
                f"nvidia_smi_peak={rec['nvidia_smi_peak_mib']} MiB "
                f"ipSAE={rec['ipsae_max']:.4f}",
                flush=True,
            )
        rows = []
        for it in panel:
            if it["design_id"] in results:
                rows.append(row_from(it, results[it["design_id"]], "ok"))
            elif it["design_id"] == design_id:
                rows.append(row_from(it, rec, "ok"))
            else:
                rows.append(row_from(it, None, "pending"))
        write_csv(csv_path, rows)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    poller.stop()
    scored = [row for row in rows if row["status"] == "ok"]
    print(f"[DONE] scored={len(scored)}/{len(panel)} csv={csv_path} exit={exit_code}", flush=True)
    print_comparison(scored)
    return exit_code


def print_comparison(rows: list[dict]) -> None:
    ranked = sorted(
        [row for row in rows if row.get("trimer_ipsae_max") != ""],
        key=lambda row: float(row["trimer_ipsae_max"]),
        reverse=True,
    )
    print("[compare] design_id dimer_ipSAE trimer_ipSAE delta predC_A xtalC_A hotspot10 clashC", flush=True)
    n_pass = 0
    for row in ranked:
        dimer_s = row["dimer_ipsae_max"] if row["dimer_ipsae_max"] != "" else "NA"
        delta = row["delta_ipsae_trimer_minus_dimer"] if row["delta_ipsae_trimer_minus_dimer"] != "" else "NA"
        ipsae = float(row["trimer_ipsae_max"])
        if ipsae >= 0.50:
            n_pass += 1
        print(
            f"[compare] {row['design_id']} dimer={dimer_s} trimer={row['trimer_ipsae_max']} "
            f"delta={delta} predC={row['min_pred_chainC_heavy_A']} "
            f"xtalC={row['min_crystal_chainC_heavy_A']} hotspot={row['n_hotspot_ca_10A']} "
            f"clashC={row['n_pred_chainC_clash_2p2']}",
            flush=True,
        )
    print(f"[pass] trimer ipSAE>=0.50: {n_pass}/{len(ranked)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score_bindcraft", action="store_true",
                    help="Score MPNN/accepted sequences from the full-trimer BindCraft directory.")
    ap.add_argument("--bindcraft_dir",
                    default=str(TRACK / "runs/01_generation/bindcraft_trimer"))
    args = ap.parse_args()

    dimer_table = read_dimer_table(OUT_ROOT / "esmfold2_official_scores.csv")
    if args.score_bindcraft:
        panel = collect_finished_bindcraft(Path(args.bindcraft_dir), dimer_table)
        print(f"[bindcraft] MPNN/accepted sequences: {len(panel)}", flush=True)
        if not panel:
            print("[bindcraft] none reached MPNN or Accepted; ESMFold2 scoring skipped", flush=True)
            return
        sys.exit(score_panel(panel, BINDCRAFT_CSV, probe_gate=False))

    panel = build_pilot_panel(dimer_table)
    if not panel or panel[0]["design_id"] != PROBE_ID:
        raise SystemExit("Pilot panel must start with the 627 aa VRAM probe")
    sys.exit(score_panel(panel, PILOT_CSV, probe_gate=True))


if __name__ == "__main__":
    main()
