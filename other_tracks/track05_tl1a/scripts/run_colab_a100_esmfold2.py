#!/usr/bin/env python3
"""Score 20 PXDesign + 3 Colab-A100 TL1A binders with official full-trimer ESMFold2 ipSAE.

Protocol matches scripts/03b_score_tl1a_trimer_esmfold2.py exactly:
  chains A,B,C = O95150 Leu72-Leu251, shared target.a3m, no template
  chain D     = binder, no MSA, no template
  seed=0, 1 diffusion sample, num_loops=20, num_sampling_steps=200
  esmc bf16, triangle/OPM chunk size 64
  ipSAE target = A+B+C (540 aa), binder = D

The Colab VM is always released in a finally block.
Stdout and the local log never contain raw amino-acid sequences, emails, or tokens.
"""

from __future__ import annotations

import atexit
import os
import re
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
OUT = TRACK / "runs" / "02_esmfold2_official" / "colab_pxdesign_scores"
COLAB = ROOT / "envs" / "colab_cli" / "bin" / "colab"
ADC = Path("/root/.config/colab-cli/colab_adc.json")
SESSION = "t5_esm_a100"

SRC_A3M = TRACK / "data" / "pdbs" / "target.a3m"
SRC_FASTA = TRACK / "data" / "pdbs" / "tl1a_official_wt.fasta"
SRC_PDB = TRACK / "data" / "pdbs" / "tl1a_2re9_trimer_clean.pdb"
SRC_PX = TRACK / "runs" / "01_generation" / "pxdesign_web" / "harvested_designs.fasta"
SRC_COLAB = TRACK / "runs" / "01_generation" / "colab_a100" / "designs_colab.fasta"
SRC_IPSAE = ROOT / "scripts" / "ipsae_utils.py"

EXEC_TIMEOUT_S = 4 * 60 * 60
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_TOKEN = re.compile(r"(ya29\.[0-9A-Za-z\-_]+|Bearer\s+[A-Za-z0-9\-_.]+)")
_AA_RUN = re.compile(r"(?<![A-Za-z])([ACDEFGHIKLMNPQRSTVWY]{30,})(?![A-Za-z])")

_STATE = {"started": False, "stopped": False, "log": None}


def redact(text: str) -> str:
    text = _EMAIL.sub("[redacted-email]", text)
    text = _TOKEN.sub("[redacted-token]", text)
    text = _AA_RUN.sub("[redacted-sequence]", text)
    return text


def colab_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("ALL_PROXY", None)
    env.pop("all_proxy", None)
    env.pop("HTTP_PROXY", None)
    env.pop("HTTPS_PROXY", None)
    env.pop("http_proxy", None)
    env.pop("https_proxy", None)
    env["GOOGLE_APPLICATION_CREDENTIALS"] = str(ADC)
    env["PYTHONUNBUFFERED"] = "1"
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    return env


def log_line(handle, text: str) -> None:
    clean = redact(text)
    if not clean.endswith("\n"):
        clean += "\n"
    sys.stdout.write(clean)
    sys.stdout.flush()
    if handle is not None:
        handle.write(clean)
        handle.flush()


def run_colab(args: list[str], log, timeout: float, stdin: str | None = None) -> int:
    cmd = [str(COLAB), "--auth=adc", *args]
    log_line(log, f"\n[local] $ colab {' '.join(args)}  (timeout {timeout:.0f}s)")
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE if stdin is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=colab_env(),
        start_new_session=True,
    )
    if stdin is not None and proc.stdin is not None:
        proc.stdin.write(stdin)
        proc.stdin.close()
    deadline = time.time() + timeout
    assert proc.stdout is not None
    while True:
        line = proc.stdout.readline()
        if line:
            log_line(log, line.rstrip("\n"))
        elif proc.poll() is not None:
            break
        if time.time() > deadline:
            log_line(log, f"[local] timeout after {timeout:.0f}s; killing colab client")
            try:
                os.killpg(proc.pid, 15)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, 9)
            return 124
        if not line:
            time.sleep(0.2)
    return int(proc.returncode or 0)


def capture_colab(args: list[str], log, timeout: float = 90) -> tuple[int, str]:
    proc = subprocess.run(
        [str(COLAB), "--auth=adc", *args],
        capture_output=True,
        text=True,
        env=colab_env(),
        timeout=timeout,
    )
    text = redact((proc.stdout or "") + (proc.stderr or ""))
    log_line(log, text)
    return int(proc.returncode or 0), text


def usage_snapshot(log) -> dict[str, float]:
    _rc, text = capture_colab(["usage"], log, timeout=60)
    bal = re.search(r"Current balance:\s*([0-9.]+)", text)
    rate = re.search(r"Usage rate:\s*([0-9.]+)/hr", text)
    active = re.search(r"Active assignments:\s*([0-9.]+)", text)
    return {
        "balance": float(bal.group(1)) if bal else float("nan"),
        "rate_per_hr": float(rate.group(1)) if rate else float("nan"),
        "active": float(active.group(1)) if active else float("nan"),
    }


def sessions_text(log) -> str:
    _rc, text = capture_colab(["sessions"], log, timeout=60)
    return text


def session_is_active(text: str) -> bool:
    if "No active sessions" in text:
        return False
    return SESSION in text


def stop_session(log) -> None:
    if _STATE["stopped"] or not _STATE["started"]:
        return
    try:
        rc = run_colab(["stop", "-s", SESSION], log, timeout=180)
    except Exception as exc:  # noqa: BLE001
        log_line(log, f"[local] stop failed: {type(exc).__name__}: {exc}")
        return
    if rc == 0:
        _STATE["stopped"] = True
    else:
        log_line(log, f"[local] stop rc={rc}")


def verify_released(log) -> None:
    """Stop until `colab sessions` no longer lists this VM."""
    stop_session(log)
    text = ""
    for attempt in range(1, 4):
        try:
            text = sessions_text(log)
        except Exception as exc:  # noqa: BLE001
            log_line(log, f"[local] sessions check failed: {exc}")
            time.sleep(5)
            continue
        if not session_is_active(text):
            log_line(log, "[local] verified: t5_esm_a100 is not active")
            _STATE["stopped"] = True
            return
        log_line(log, f"[local] session still listed (attempt {attempt}); stopping again")
        _STATE["stopped"] = False
        _STATE["started"] = True
        stop_session(log)
        time.sleep(3)
    log_line(log, "[local] WARNING: session listing after retries:\n" + text)


def build_payload(dest: Path, worker_text: str) -> None:
    missing = [p for p in (SRC_A3M, SRC_FASTA, SRC_PDB, SRC_PX, SRC_COLAB, SRC_IPSAE) if not p.is_file()]
    if missing:
        raise FileNotFoundError("missing inputs: " + ", ".join(str(p) for p in missing))
    staging = dest.parent / "payload_src"
    staging.mkdir(parents=True, exist_ok=True)
    worker = staging / "score_worker.py"
    worker.write_text(worker_text)
    py = subprocess.run([sys.executable, "-m", "py_compile", str(worker)], capture_output=True, text=True)
    if py.returncode != 0:
        raise RuntimeError("worker failed to compile: " + redact(py.stderr))
    if dest.exists():
        dest.unlink()
    with tarfile.open(dest, "w:gz") as tar:
        tar.add(worker, arcname="score_worker.py")
        tar.add(SRC_IPSAE, arcname="ipsae_utils.py")
        tar.add(SRC_A3M, arcname="target.a3m")
        tar.add(SRC_FASTA, arcname="tl1a_official_wt.fasta")
        tar.add(SRC_PDB, arcname="tl1a_2re9_trimer_clean.pdb")
        tar.add(SRC_PX, arcname="harvested_designs.fasta")
        tar.add(SRC_COLAB, arcname="designs_colab.fasta")


def count_fasta(path: Path) -> int:
    return sum(1 for line in path.read_text().splitlines() if line.startswith(">"))


PROBE = r"""
import shutil
name = "unknown"
mem = "0"
try:
    import subprocess
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        text=True, timeout=30,
    ).strip()
    print("[probe]", out)
except Exception as exc:
    print("[probe] nvidia-smi failed", type(exc).__name__)
mem_kib = 0
for line in open("/proc/meminfo"):
    if line.startswith("MemTotal:"):
        mem_kib = int(line.split()[1])
        break
free = shutil.disk_usage("/content").free
print(f"[probe] RAM_GB {mem_kib/1024/1024:.1f} DISK_FREE_GB {free/1e9:.1f}")
print(f"[probe] PYTHON {__import__('sys').version.split()[0]}")
"""


LAUNCHER = r"""
import subprocess, sys
cmd = [sys.executable, "-u", "/content/t5_esm/score_worker.py"]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    print(line, end="", flush=True)
raise SystemExit(proc.wait())
"""


WORKER = r'''#!/usr/bin/env python3
"""Remote official full-trimer ESMFold2 ipSAE worker. No sequence stdout."""

from __future__ import annotations

import csv
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path

ROOT = Path("/content/t5_esm")
VENV = Path("/content/esm_venv")
HF = Path("/content/hf")
OUT = ROOT / "out"
STRUCT = OUT / "structures"
METRICS = OUT / "metrics"
TAR_PATH = Path("/content/t5_esm_results.tar.gz")

os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HOME", str(HF))
os.environ.setdefault("HF_HUB_CACHE", str(HF))
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

UNIPROT_START = 72
CHAIN_LEN = 180
TARGET_CHAINS = ("A", "B", "C")
BINDER_CHAIN = "D"
CHUNK_SIZE = 64
# BindCraft full-trimer DR3 DE-loop + cleft floor (03b HOTSPOT).
HOTSPOT = {"A": (207, 208, 209, 241), "B": (175, 187, 188, 190, 192)}
HOTSPOT_AA = {
    207: "N", 208: "W", 209: "F", 241: "E",
    175: "D", 187: "S", 188: "Y", 190: "E", 192: "T",
    176: "S",
}
FLOOR = {"A": (207, 208, 209, 241), "B": (175, 176, 192)}
RIM = {"A": (124, 156, 157, 158, 207, 208, 209, 239, 240, 241), "B": (175, 176, 192)}
GLYCANS = (133, 229)
AA3 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E",
    "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F",
    "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}
AA_OK = set("ARNDCQEGHILKMFPSTWYV")

CSV_FIELDS = [
    "design_id", "origin", "length", "n_cys", "complex_aa", "file_stem",
    "trimer_ipsae_max", "trimer_ipsae_b2t", "trimer_ipsae_t2b", "trimer_ipsae_d0chn_max",
    "trimer_iptm", "trimer_ptm", "trimer_pae_inter", "trimer_pae_top50",
    "trimer_plddt_target", "trimer_plddt_binder", "trimer_elapsed_sec",
    "n_dr3_de_contacts", "n_hotspot_ca_10A", "n_floor_legacy_ca_10A", "n_rim_ca_10A",
    "align_rmsd_ABC",
    "min_pred_chainA_heavy_A", "min_pred_chainB_heavy_A", "min_pred_chainC_heavy_A",
    "n_pred_chainC_clash_2p2", "n_pred_target_clash_2p2",
    "min_crystal_chainC_heavy_A", "n_crystal_chainC_clash_2p2",
    "min_glycan_heavy_A", "min_glycan_heavy_model_A", "min_glycan_heavy_crystal_A",
    "chunk_size", "precision", "backend",
    "torch_peak_alloc_gb", "torch_peak_reserved_gb", "nvidia_smi_peak_mib",
    "status", "geometry_note",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def in_venv() -> bool:
    try:
        return Path(sys.prefix).resolve() == VENV.resolve()
    except OSError:
        return False


def run(cmd: list[str]) -> None:
    log("[cmd] " + " ".join(cmd))
    subprocess.check_call(cmd)


def bootstrap() -> None:
    py = sys.executable
    if sys.version_info < (3, 12):
        run([py, "-m", "pip", "install", "-q", "uv"])
        run([py, "-m", "uv", "python", "install", "3.12"])
        py = subprocess.check_output([py, "-m", "uv", "python", "find", "3.12"], text=True).strip()
        log(f"[env] using {py}")
    if not VENV.exists():
        run([py, "-m", "venv", str(VENV)])
    vpy = str(VENV / "bin" / "python")
    run([vpy, "-m", "pip", "install", "-q", "--upgrade", "pip"])
    run([
        vpy, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed",
        "torch==2.11.0",
        "--index-url", "https://download.pytorch.org/whl/cu128",
    ])
    run([
        vpy, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed",
        "esm==3.5.0", "gemmi==0.7.5", "hf_transfer",
    ])
    # esm's dependency resolver can swap the CUDA wheel for a default build. Put cu128 back.
    run([
        vpy, "-m", "pip", "install", "--force-reinstall", "--no-deps",
        "torch==2.11.0",
        "--index-url", "https://download.pytorch.org/whl/cu128",
    ])
    probe = subprocess.run(
        [vpy, "-c", "import torch,esm,gemmi; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"],
        capture_output=True, text=True,
    )
    log((probe.stdout or "") + (probe.stderr or ""))
    if probe.returncode != 0:
        raise SystemExit(f"venv import failed rc={probe.returncode}")


def read_fasta(path: Path) -> list[tuple[str, str]]:
    items = []
    name = None
    buf: list[str] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                items.append((name, "".join(buf).upper()))
            name = line[1:].split()[0]
            buf = []
        else:
            buf.append(line)
    if name is not None:
        items.append((name, "".join(buf).upper()))
    return items


def read_wt() -> str:
    seq = "".join(
        ln.strip() for ln in (ROOT / "tl1a_official_wt.fasta").read_text().splitlines()
        if ln.strip() and not ln.startswith(">")
    )
    if len(seq) != CHAIN_LEN:
        raise RuntimeError(f"WT length {len(seq)}")
    return seq


def safe_stem(design_id: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", design_id).strip("_")
    return (stem or "design")[:160]


def polymer_residues(chain):
    return [res for res in chain if res.name in AA3]


def ca_and_heavy(residues):
    import numpy as np
    ca, heavy, uniprot = [], [], []
    for i, res in enumerate(residues):
        atom_ca = res.find_atom("CA", "\0")
        if atom_ca is None:
            continue
        uniprot.append(res.seqid.num if res.seqid.num >= UNIPROT_START else UNIPROT_START + i)
        ca.append([atom_ca.pos.x, atom_ca.pos.y, atom_ca.pos.z])
        for atom in res:
            if atom.element.name != "H":
                heavy.append([atom.pos.x, atom.pos.y, atom.pos.z])
    return np.asarray(ca, dtype=np.float64), np.asarray(heavy, dtype=np.float64), uniprot


def kabsch_apply(mobile, target):
    import numpy as np
    c_m = mobile.mean(axis=0)
    c_t = target.mean(axis=0)
    p = mobile - c_m
    q = target - c_t
    h = p.T @ q
    u, _, vt = np.linalg.svd(h)
    d = np.linalg.det(vt.T @ u.T)
    rot = vt.T @ np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]) @ u.T

    def apply(pts):
        return (pts - c_m) @ rot.T + c_t

    return apply


def min_dist(a, b) -> float:
    import numpy as np
    if a.size == 0 or b.size == 0:
        return float("nan")
    d = a[:, None, :] - b[None, :, :]
    return float(np.sqrt(np.sum(d * d, axis=-1)).min())


def n_close(a, b, cutoff: float) -> int:
    import numpy as np
    if a.size == 0 or b.size == 0:
        return 0
    d = np.sqrt(np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1))
    return int((d.min(axis=1) < cutoff).sum())


def contacts_10a(target_ca_by_u, binder_ca, sites) -> int:
    import numpy as np
    if binder_ca.size == 0:
        return 0
    n = 0
    for u in sites:
        if u not in target_ca_by_u:
            continue
        dist = np.linalg.norm(binder_ca - target_ca_by_u[u], axis=-1).min()
        if dist <= 10.0:
            n += 1
    return n


def load_crystal():
    import gemmi
    import numpy as np
    path = ROOT / "tl1a_2re9_trimer_clean.pdb"
    st = gemmi.read_structure(str(path))
    st.remove_ligands_and_waters()
    model = st[0]
    parsed = {}
    for name in ("A", "B", "C"):
        residues = polymer_residues(model[name])
        ca, heavy, uniprot = ca_and_heavy(residues)
        by_u, heavy_by_u = {}, {}
        cursor = 0
        for res, u in zip(residues, uniprot):
            n_heavy = sum(1 for atom in res if atom.element.name != "H")
            atom_ca = res.find_atom("CA", "\0")
            by_u[u] = np.array([atom_ca.pos.x, atom_ca.pos.y, atom_ca.pos.z], dtype=np.float64)
            heavy_by_u[u] = heavy[cursor:cursor + n_heavy]
            cursor += n_heavy
        parsed[name] = {"ca": ca, "heavy": heavy, "uniprot": uniprot, "ca_u": by_u, "heavy_u": heavy_by_u}
        for g in GLYCANS:
            if g not in by_u:
                raise RuntimeError(f"Crystal chain {name} is missing Asn{g}")
    return parsed


def assert_hotspots(wt: str) -> None:
    for uniprot, aa in HOTSPOT_AA.items():
        got = wt[uniprot - UNIPROT_START]
        if got != aa:
            raise RuntimeError(f"WT UniProt {uniprot} mismatch")
    log("[hotspot] WT check passed for DR3 DE-loop + cleft floor")


def self_check_trimer(crystal) -> None:
    import numpy as np
    ca = np.concatenate([crystal[name]["ca"] for name in TARGET_CHAINS], axis=0)
    apply = kabsch_apply(ca, ca)
    moved = apply(ca)
    rmsd = float(np.sqrt(np.mean(np.sum((moved - ca) ** 2, axis=-1))))
    if rmsd > 1e-4:
        raise RuntimeError(f"Trimer crystal self-alignment RMSD {rmsd}")
    log(f"[geometry] trimer crystal self-check RMSD={rmsd:.2e} CA={ca.shape[0]}")


def parse_prediction(pred_st, wt: str):
    parsed = {}
    for chain in pred_st[0]:
        residues = polymer_residues(chain)
        if not residues:
            continue
        seq = "".join(AA3[res.name] for res in residues)
        ca, heavy, _uniprot = ca_and_heavy(residues)
        uniprot = [UNIPROT_START + i for i in range(len(residues))]
        ca_u = {u: ca[i] for i, u in enumerate(uniprot)}
        parsed[chain.name] = {
            "seq": seq, "ca": ca, "heavy": heavy, "ca_u": ca_u,
            "uniprot": uniprot, "residues": residues,
        }
    return parsed


def glycan_heavy(residues):
    import numpy as np
    blocks = []
    for i, res in enumerate(residues):
        if UNIPROT_START + i not in GLYCANS:
            continue
        atoms = np.array(
            [[atom.pos.x, atom.pos.y, atom.pos.z] for atom in res if atom.element.name != "H"],
            dtype=np.float64,
        )
        if atoms.size:
            blocks.append(atoms)
    return blocks


def geometry_vs_trimer_abc(pred_st, binder_len: int, crystal, wt: str) -> dict:
    import numpy as np
    parsed = parse_prediction(pred_st, wt)
    out = {
        "n_hotspot_ca_10A": 0,
        "n_dr3_de_contacts": 0,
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
        "min_glycan_heavy_A": None,
        "min_glycan_heavy_model_A": None,
        "min_glycan_heavy_crystal_A": None,
        "geometry_note": "",
    }
    for name in TARGET_CHAINS:
        rec = parsed.get(name)
        if rec is None or rec["seq"] != wt:
            out["geometry_note"] = f"missing WT chain {name}; saw {sorted(parsed)}"
            return out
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
        hotspot_n += contacts_10a(parsed[name]["ca_u"], binder["ca"], sites)
    legacy_n = 0
    for name, sites in FLOOR.items():
        legacy_n += contacts_10a(parsed[name]["ca_u"], binder["ca"], sites)
    rim_n = 0
    for name, sites in RIM.items():
        rim_n += contacts_10a(parsed[name]["ca_u"], binder["ca"], sites)
    out["n_hotspot_ca_10A"] = hotspot_n
    out["n_dr3_de_contacts"] = hotspot_n
    out["n_floor_legacy_ca_10A"] = legacy_n
    out["n_rim_ca_10A"] = rim_n

    for name in TARGET_CHAINS:
        dist = min_dist(binder["heavy"], parsed[name]["heavy"])
        out[f"min_pred_chain{name}_heavy_A"] = round(dist, 2) if dist == dist else None
    out["n_pred_chainC_clash_2p2"] = n_close(binder["heavy"], parsed["C"]["heavy"], 2.2)
    target_heavy = np.concatenate([parsed[name]["heavy"] for name in TARGET_CHAINS], axis=0)
    out["n_pred_target_clash_2p2"] = n_close(binder["heavy"], target_heavy, 2.2)

    gly_model = []
    for name in TARGET_CHAINS:
        residues = polymer_residues(pred_st[0][name])
        for block in glycan_heavy(residues):
            gly_model.append(min_dist(binder["heavy"], block))
    finite = [v for v in gly_model if v == v]
    if finite:
        gly = round(min(finite), 2)
        out["min_glycan_heavy_model_A"] = gly
        out["min_glycan_heavy_A"] = gly

    def common_ca(rec, crystal_chain):
        import numpy as np
        pred_pts, xtal_pts = [], []
        for uniprot, xyz in rec["ca_u"].items():
            if uniprot in crystal_chain["ca_u"]:
                pred_pts.append(xyz)
                xtal_pts.append(crystal_chain["ca_u"][uniprot])
        return np.asarray(pred_pts, dtype=np.float64), np.asarray(xtal_pts, dtype=np.float64)

    mobile_parts, target_parts = [], []
    for name in TARGET_CHAINS:
        pred_pts, xtal_pts = common_ca(parsed[name], crystal[name])
        if pred_pts.shape[0] < 50:
            out["geometry_note"] = (out["geometry_note"] + f"; chain {name} common CA {pred_pts.shape[0]}").strip("; ")
            return out
        mobile_parts.append(pred_pts)
        target_parts.append(xtal_pts)
    mobile = np.concatenate(mobile_parts, axis=0)
    target = np.concatenate(target_parts, axis=0)
    apply = kabsch_apply(mobile, target)
    aligned = apply(mobile)
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=-1))))
    binder_h = apply(binder["heavy"])
    out["align_rmsd_ABC"] = round(rmsd, 3)
    xtal_c = crystal["C"]["heavy"]
    dist_c = min_dist(binder_h, xtal_c)
    out["min_crystal_chainC_heavy_A"] = round(dist_c, 2) if dist_c == dist_c else None
    out["n_crystal_chainC_clash_2p2"] = n_close(binder_h, xtal_c, 2.2)
    gly_xtal = []
    for name in TARGET_CHAINS:
        for gly in GLYCANS:
            atoms = crystal[name]["heavy_u"].get(gly)
            if atoms is not None and len(atoms):
                gly_xtal.append(min_dist(binder_h, atoms))
    finite_x = [v for v in gly_xtal if v == v]
    if finite_x:
        out["min_glycan_heavy_crystal_A"] = round(min(finite_x), 2)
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
                    text=True, timeout=5,
                )
                used = int(out.strip().splitlines()[0])
                if used > self.peak_mib:
                    self.peak_mib = used
            except Exception:
                pass
            self._stop.wait(0.5)


def is_oom(exc: BaseException) -> bool:
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    text = str(exc).lower()
    return "out of memory" in text or "cuda oom" in text


def panel() -> list[dict]:
    rows = []
    seen = set()
    stems = set()
    for path, origin in (
        (ROOT / "harvested_designs.fasta", "pxdesign_harvested"),
        (ROOT / "designs_colab.fasta", "colab_a100"),
    ):
        for design_id, seq in read_fasta(path):
            if design_id in seen:
                log(f"[panel] skip duplicate id stem={safe_stem(design_id)}")
                continue
            if any(aa not in AA_OK for aa in seq):
                log(f"[panel] skip nonstandard stem={safe_stem(design_id)}")
                continue
            stem = safe_stem(design_id)
            if stem in stems:
                stem = f"{stem}_{len(stems)}"
            stems.add(stem)
            seen.add(design_id)
            rows.append({"design_id": design_id, "sequence": seq, "origin": origin, "file_stem": stem})
    log("[panel] " + ", ".join(f"{r['file_stem']}(L={len(r['sequence'])},{r['origin']})" for r in rows))
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def make_tar() -> None:
    if not OUT.exists():
        return
    if TAR_PATH.exists():
        TAR_PATH.unlink()
    with tarfile.open(TAR_PATH, "w:gz") as tar:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                tar.add(path, arcname=str(path.relative_to(OUT)))
    log(f"[tar] {TAR_PATH} bytes={TAR_PATH.stat().st_size}")


def download_weights() -> Path:
    from huggingface_hub import snapshot_download
    free = shutil.disk_usage("/content").free
    log(f"[disk] free_gb={free/1e9:.1f}")
    if free < 45e9:
        raise RuntimeError(f"disk free {free/1e9:.1f} GB is below 45 GB")
    last = None
    for attempt in range(1, 4):
        try:
            log(f"[weights] snapshot_download attempt {attempt}/3")
            path = snapshot_download(repo_id="biohub/ESMFold2", cache_dir=str(HF), max_workers=8)
            snap = Path(path)
            if not (snap / "config.json").is_file():
                raise RuntimeError("snapshot missing config.json")
            if not (snap / "ccd.pkl").is_file():
                raise RuntimeError("snapshot missing ccd.pkl")
            log(f"[weights] ready files={len(list(snap.iterdir()))}")
            return snap
        except Exception as exc:  # noqa: BLE001
            last = exc
            log(f"[weights] attempt {attempt} failed: {type(exc).__name__}")
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
            time.sleep(10)
    raise RuntimeError(f"weight download failed: {type(last).__name__}")


def load_model(torch, snap: Path):
    from esm.models.esmfold2 import EsmFold2Model
    t0 = time.time()
    log(f"[esmfold2] loading bf16 chunk={CHUNK_SIZE} from local snapshot")
    model = EsmFold2Model.from_pretrained(
        str(snap),
        device="cuda",
        esmc_precision="bf16",
        local_files_only=True,
    ).eval()
    try:
        model.set_kernel_backend("fused")
        backend = "fused"
    except Exception as exc:
        log(f"[esmfold2] fused backend unavailable ({type(exc).__name__}); reference kernels")
        model.set_kernel_backend(None)
        backend = "reference"
    model.set_chunk_size(CHUNK_SIZE)
    alloc = torch.cuda.max_memory_allocated() / 1e9
    log(
        f"[esmfold2] loaded in {time.time()-t0:.1f}s backend={backend} "
        f"alloc={torch.cuda.memory_allocated()/1e9:.2f}GB peak_alloc={alloc:.2f}GB"
    )
    return model, backend


def fold_one(model, builder, torch, wt, target_msa, item, crystal, poller, backend: str) -> dict:
    from esm.models.esmfold2 import ProteinInput, StructurePredictionInput
    import gemmi
    sys.path.insert(0, str(ROOT))
    from ipsae_utils import compute_ipsae_from_pae

    design_id = item["design_id"]
    bseq = item["sequence"]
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
    stop_hb = threading.Event()

    def heartbeat() -> None:
        while not stop_hb.wait(20):
            log(f"[fold] still {item['file_stem']} elapsed={time.time()-ts:.0f}s")

    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        res = builder.fold(
            model,
            spi,
            num_loops=20,
            num_sampling_steps=200,
            num_diffusion_samples=1,
            seed=0,
            complex_id=design_id,
        )
    finally:
        stop_hb.set()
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
        raise RuntimeError(f"PAE shape {pae.shape} != {(complex_aa, complex_aa)}")
    if plddt.shape[0] != complex_aa:
        raise RuntimeError(f"pLDDT length {plddt.shape[0]} != {complex_aa}")
    iptm = float(res.iptm) if res.iptm is not None else 0.0
    ptm = float(res.ptm) if res.ptm is not None else 0.0
    ipsae = compute_ipsae_from_pae(pae, target_len=target_len, binder_len=b_len, target_first=True)
    STRUCT.mkdir(parents=True, exist_ok=True)
    METRICS.mkdir(parents=True, exist_ok=True)
    stem = item["file_stem"]
    cif_path = STRUCT / f"{stem}.cif"
    pdb_path = STRUCT / f"{stem}.pdb"
    cif_str = res.complex.to_mmcif_string() if hasattr(res.complex, "to_mmcif_string") else res.complex.to_mmcif()
    cif_path.write_text(cif_str)
    pred_st = gemmi.read_structure(str(cif_path))
    pred_st.write_pdb(str(pdb_path))
    geom = geometry_vs_trimer_abc(pred_st, b_len, crystal, wt)
    alloc = torch.cuda.max_memory_allocated() / 1e9
    reserved = torch.cuda.max_memory_reserved() / 1e9
    rec = {
        "design_id": design_id,
        "origin": item["origin"],
        "file_stem": stem,
        "length": b_len,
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
        "backend": backend,
        "torch_peak_alloc_gb": round(alloc, 2),
        "torch_peak_reserved_gb": round(reserved, 2),
        "nvidia_smi_peak_mib": poller.peak_mib,
        "status": "ok",
        **geom,
    }
    public = {k: v for k, v in rec.items() if k != "sequence"}
    (METRICS / f"{stem}.json").write_text(json.dumps(public, indent=2))
    log(
        f"[esmfold2-trimer] {stem} L={b_len} complex={complex_aa} origin={item['origin']} | "
        f"ipSAE={rec['ipsae_max']:.3f} ipTM={rec['iptm']:.3f} pLDDT_b={rec['plddt_binder']:.1f} | "
        f"dr3={rec['n_dr3_de_contacts']} predC={rec['min_pred_chainC_heavy_A']} "
        f"clashC={rec['n_pred_chainC_clash_2p2']} gly={rec['min_glycan_heavy_A']} "
        f"glyX={rec['min_glycan_heavy_crystal_A']} | "
        f"{rec['elapsed_sec']:.1f}s peak_alloc={alloc:.2f}GB nvidia={poller.peak_mib}MiB"
    )
    return rec


def row_from(item: dict, rec: dict | None, status: str, backend: str) -> dict:
    sys.path.insert(0, str(ROOT))
    from ipsae_utils import compute_sequence_developability
    seq = item["sequence"]
    dev = compute_sequence_developability(seq)
    row = {key: "" for key in CSV_FIELDS}
    row.update({
        "design_id": item["design_id"],
        "origin": item["origin"],
        "length": len(seq),
        "n_cys": dev["n_cys"],
        "complex_aa": 3 * CHAIN_LEN + len(seq),
        "file_stem": item["file_stem"],
        "chunk_size": CHUNK_SIZE,
        "precision": "bf16",
        "backend": backend,
        "status": status,
    })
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
            "n_dr3_de_contacts": rec.get("n_dr3_de_contacts", ""),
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
            "min_glycan_heavy_A": rec.get("min_glycan_heavy_A", ""),
            "min_glycan_heavy_model_A": rec.get("min_glycan_heavy_model_A", ""),
            "min_glycan_heavy_crystal_A": rec.get("min_glycan_heavy_crystal_A", ""),
            "torch_peak_alloc_gb": rec.get("torch_peak_alloc_gb", ""),
            "torch_peak_reserved_gb": rec.get("torch_peak_reserved_gb", ""),
            "nvidia_smi_peak_mib": rec.get("nvidia_smi_peak_mib", ""),
            "backend": rec.get("backend", backend),
            "status": rec.get("status", status),
            "geometry_note": rec.get("geometry_note", ""),
        })
    return row


def score() -> int:
    import torch
    from esm.models.esmfold2 import ESMFold2InputBuilder
    from esm.utils.msa import MSA

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    name = torch.cuda.get_device_name(0)
    log(f"[esmfold2-trimer] Device: {name} | torch {torch.__version__} cuda {torch.version.cuda}")
    if "A100" not in name:
        raise RuntimeError(f"expected an A100, got {name}")
    mem_kib = 0
    for line in open("/proc/meminfo"):
        if line.startswith("MemTotal:"):
            mem_kib = int(line.split()[1])
    log(f"[ram] MemTotal_GB={mem_kib/1024/1024:.1f}")
    if mem_kib < 40 * 1024 * 1024:
        log("[ram] host RAM below 40 GB; fp32 ESMFold2 checkpoint will not load")
        return 42

    wt = read_wt()
    assert_hotspots(wt)
    crystal = load_crystal()
    self_check_trimer(crystal)
    items = panel()
    if len(items) != 23:
        raise RuntimeError(f"expected 23 candidates, got {len(items)}")

    a3m = ROOT / "target.a3m"
    target_msa = MSA.from_a3m(path=str(a3m), remove_insertions=True, max_sequences=8192)
    query = target_msa.sequences[0].replace("-", "")
    if query != wt:
        raise RuntimeError(f"target.a3m query length {len(query)} does not match WT {len(wt)}")
    log(f"[esmfold2-trimer] MSA seqs={len(target_msa.sequences)} target_chain={CHAIN_LEN} trimer={3*CHAIN_LEN} panel={len(items)}")

    snap = download_weights()
    os.environ["ESMCFOLD_CCD_PATH"] = str(snap / "ccd.pkl")
    torch.cuda.reset_peak_memory_stats()
    poller = VramPoller()
    poller.start()
    model, backend = load_model(torch, snap)
    builder = ESMFold2InputBuilder(ccd_cache=snap)
    csv_path = OUT / "esmfold2_trimer_pxdesign_and_colab.csv"
    results: dict[str, dict] = {}
    exit_code = 0
    try:
        for idx, item in enumerate(items):
            design_id = item["design_id"]
            log(
                f"[fold] START {idx+1}/{len(items)} {item['file_stem']} "
                f"L={len(item['sequence'])} complex={3*CHAIN_LEN+len(item['sequence'])} "
                f"chunk={CHUNK_SIZE} bf16 seed=0 samples=1 loops=20 steps=200"
            )
            try:
                rec = fold_one(model, builder, torch, wt, target_msa, item, crystal, poller, backend)
            except Exception as exc:
                if not is_oom(exc):
                    log(f"[error] {item['file_stem']} {type(exc).__name__}")
                    log(traceback.format_exc().splitlines()[-1][:400])
                    raise
                log(
                    f"[OOM] STOP {item['file_stem']} complex={3*CHAIN_LEN+len(item['sequence'])} "
                    f"nvidia={poller.peak_mib}MiB"
                )
                exit_code = 2
                rows = []
                for it in items:
                    if it["design_id"] in results:
                        rows.append(row_from(it, results[it["design_id"]], "ok", backend))
                    elif it["design_id"] == design_id:
                        rows.append(row_from(it, None, "oom", backend))
                    else:
                        rows.append(row_from(it, None, "not_scored_after_oom", backend))
                write_csv(csv_path, rows)
                break
            results[design_id] = rec
            rows = []
            for it in items:
                if it["design_id"] in results:
                    rows.append(row_from(it, results[it["design_id"]], "ok", backend))
                else:
                    rows.append(row_from(it, None, "pending", backend))
            write_csv(csv_path, rows)
            make_tar()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
    finally:
        poller.stop()
        make_tar()

    ranked = sorted(results.values(), key=lambda r: float(r["ipsae_max"]), reverse=True)
    summary = []
    log("[rank] stem origin L ipSAE ipTM pLDDT_b predC clashC gly_model gly_crystal dr3 rmsd")
    for rec in ranked:
        log(
            f"[rank] {rec['file_stem']} {rec['origin']} L={rec['length']} "
            f"ipSAE={rec['ipsae_max']:.4f} ipTM={rec['iptm']:.4f} pLDDT_b={rec['plddt_binder']:.2f} "
            f"predC={rec['min_pred_chainC_heavy_A']} clashC={rec['n_pred_chainC_clash_2p2']} "
            f"gly={rec['min_glycan_heavy_A']} glyX={rec['min_glycan_heavy_crystal_A']} "
            f"dr3={rec['n_dr3_de_contacts']} rmsd={rec['align_rmsd_ABC']}"
        )
        summary.append({
            "file_stem": rec["file_stem"],
            "origin": rec["origin"],
            "length": rec["length"],
            "trimer_ipsae_max": rec["ipsae_max"],
            "trimer_iptm": rec["iptm"],
            "trimer_plddt_binder": rec["plddt_binder"],
            "min_pred_chainC_heavy_A": rec["min_pred_chainC_heavy_A"],
            "n_pred_chainC_clash_2p2": rec["n_pred_chainC_clash_2p2"],
            "min_glycan_heavy_A": rec["min_glycan_heavy_A"],
            "min_glycan_heavy_crystal_A": rec["min_glycan_heavy_crystal_A"],
            "n_dr3_de_contacts": rec["n_dr3_de_contacts"],
            "align_rmsd_ABC": rec["align_rmsd_ABC"],
            "elapsed_sec": rec["elapsed_sec"],
            "status": "ok",
        })
    meta = {
        "device": name,
        "torch": torch.__version__,
        "backend": backend,
        "chunk_size": CHUNK_SIZE,
        "precision": "bf16",
        "protocol": "seed=0,samples=1,num_loops=20,num_sampling_steps=200,no_template,target_msa_only,binder_msa=none,chunk=64,bf16",
        "msa_seqs_loaded": len(target_msa.sequences),
        "n_panel": len(items),
        "n_ok": len(results),
        "exit_code": exit_code,
        "dr3_definition": "CA<=10A on A207,A208,A209,A241,B175,B187,B188,B190,B192 (03b HOTSPOT / BindCraft trimer)",
        "min_glycan_heavy_A": "predicted Asn133/Asn229 heavy-atom minimum on chains A,B,C (same as min_glycan_heavy_model_A)",
        "ranked": summary,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    make_tar()
    n_pass = sum(1 for rec in ranked if rec["ipsae_max"] >= 0.50)
    log(f"[DONE] scored={len(results)}/{len(items)} ipSAE>=0.50 {n_pass}/{len(ranked)} exit={exit_code}")
    return exit_code


def main() -> int:
    log(f"[boot] python={sys.version.split()[0]} prefix={sys.prefix}")
    if not in_venv():
        log("[boot] creating isolated ESMFold2 venv")
        bootstrap()
        vpy = str(VENV / "bin" / "python")
        os.execv(vpy, [vpy, "-u", str(Path(__file__).resolve())])
    try:
        return score()
    except Exception:
        traceback.print_exc()
        make_tar()
        return 1
    finally:
        make_tar()


if __name__ == "__main__":
    raise SystemExit(main())
'''


def ensure_session(log, high_mem: bool) -> None:
    args = ["new", "-s", SESSION, "--gpu", "A100"]
    if high_mem:
        args.append("--high-mem")
    rc = 1
    for attempt in range(1, 41):
        text = ""
        try:
            text = sessions_text(log)
        except Exception as exc:  # noqa: BLE001
            log_line(log, f"[local] sessions probe failed: {exc}")
        if session_is_active(text):
            log_line(log, "[local] t5_esm_a100 already active; reusing it")
            _STATE["started"] = True
            return
        rc = run_colab(args, log, timeout=180)
        if rc == 0:
            _STATE["started"] = True
            return
        try:
            text = sessions_text(log)
        except Exception:
            text = ""
        if session_is_active(text):
            log_line(log, "[local] new returned nonzero but session is listed; reusing it")
            _STATE["started"] = True
            return
        log_line(log, f"[local] colab new attempt {attempt}/40 failed rc={rc}. Sleeping 15s.")
        time.sleep(15)
    raise RuntimeError(f"colab new failed rc={rc}")


def probe_machine(log) -> dict[str, float | str]:
    rc = run_colab(["exec", "-s", SESSION, "--timeout", "60"], log, timeout=120, stdin=PROBE)
    if rc != 0:
        raise RuntimeError(f"probe failed rc={rc}")
    # The probe lines are already in the log file. Re-read the tail.
    text = ""
    log_path = OUT / "colab_esmfold2.log"
    if log_path.is_file():
        text = log_path.read_text(errors="replace")[-4000:]
    ram = re.findall(r"RAM_GB\s+([0-9.]+)", text)
    disk = re.findall(r"DISK_FREE_GB\s+([0-9.]+)", text)
    gpu = re.findall(r"\[probe\]\s+(NVIDIA[^\n]*)", text)
    return {
        "ram_gb": float(ram[-1]) if ram else float("nan"),
        "disk_gb": float(disk[-1]) if disk else float("nan"),
        "gpu": gpu[-1] if gpu else "",
    }


def download_results(log) -> bool:
    dl = OUT / "t5_esm_results.tar.gz"
    rc = run_colab(
        ["download", "-s", SESSION, "/content/t5_esm_results.tar.gz", str(dl)],
        log,
        timeout=600,
    )
    if rc != 0 or not dl.is_file() or dl.stat().st_size < 100:
        log_line(log, f"[local] download rc={rc}")
        return False
    with tarfile.open(dl, "r:gz") as tar:
        tar.extractall(OUT, filter="data")
    log_line(log, f"[local] extracted results bytes={dl.stat().st_size}")
    return True


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "colab_esmfold2.log"
    log = log_path.open("a")
    _STATE["log"] = log

    def _stop_on_exit() -> None:
        if _STATE["stopped"] or not _STATE["started"]:
            return
        sink = _STATE["log"]
        if sink is None or sink.closed:
            sink = log_path.open("a")
        verify_released(sink)

    atexit.register(_stop_on_exit)

    def _on_signal(signum, _frame):
        log_line(log, f"[local] signal {signum}; stopping Colab session")
        _stop_on_exit()
        raise SystemExit(128 + int(signum))

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    n_px = count_fasta(SRC_PX)
    n_colab = count_fasta(SRC_COLAB)
    if n_px != 20 or n_colab != 3:
        raise SystemExit(f"expected 20 PXDesign + 3 Colab designs, got {n_px}+{n_colab}")

    t0 = time.time()
    before = None
    mid = None
    exit_code = 1
    try:
        log_line(log, f"[local] start {time.strftime('%Y-%m-%dT%H:%M:%S%z')}")
        log_line(log, f"[local] panel pxdesign={n_px} colab_a100={n_colab}")
        before = usage_snapshot(log)
        payload = OUT / "t5_esm_payload.tar.gz"
        log_line(log, "[local] building payload")
        build_payload(payload, WORKER)
        log_line(log, f"[local] payload {payload.stat().st_size/1e6:.2f} MB")

        ensure_session(log, high_mem=False)
        mid = usage_snapshot(log)
        info = probe_machine(log)
        log_line(log, f"[local] probe ram={info['ram_gb']} disk={info['disk_gb']} gpu={info['gpu']}")
        if info["gpu"] and "A100" not in str(info["gpu"]):
            raise RuntimeError(f"assigned GPU is not A100: {info['gpu']}")
        if info["ram_gb"] == info["ram_gb"] and info["ram_gb"] < 40:
            log_line(log, "[local] host RAM under 40 GB; recreating A100 with --high-mem")
            verify_released(log)
            _STATE["stopped"] = False
            _STATE["started"] = False
            ensure_session(log, high_mem=True)
            info = probe_machine(log)
            log_line(log, f"[local] high-mem probe ram={info['ram_gb']} gpu={info['gpu']}")
            if info["gpu"] and "A100-SXM4-40GB" not in str(info["gpu"]) and "A100" not in str(info["gpu"]):
                raise RuntimeError(f"high-mem GPU is not A100: {info['gpu']}")

        rc = run_colab(
            ["upload", "-s", SESSION, str(payload), "/content/t5_esm_payload.tar.gz"],
            log, timeout=180,
        )
        if rc != 0:
            raise RuntimeError(f"upload failed rc={rc}")
        extract = (
            "import tarfile\n"
            "from pathlib import Path\n"
            "Path('/content/t5_esm').mkdir(parents=True, exist_ok=True)\n"
            "with tarfile.open('/content/t5_esm_payload.tar.gz') as tar:\n"
            "    try:\n"
            "        tar.extractall('/content/t5_esm', filter='data')\n"
            "    except TypeError:\n"
            "        tar.extractall('/content/t5_esm')\n"
            "names = sorted(p.name for p in Path('/content/t5_esm').iterdir())\n"
            "print('[extract]', ', '.join(names))\n"
        )
        rc = run_colab(["exec", "-s", SESSION, "--timeout", "120"], log, timeout=180, stdin=extract)
        if rc != 0:
            raise RuntimeError(f"extract failed rc={rc}")
        rc = run_colab(
            ["exec", "-s", SESSION, "--timeout", "0"],
            log,
            timeout=EXEC_TIMEOUT_S,
            stdin=LAUNCHER,
        )
        log_line(log, f"[local] remote exec rc={rc}")
        exit_code = 0 if rc == 0 else int(rc)
        if not download_results(log) and exit_code == 0:
            exit_code = 3
    except Exception as exc:
        log_line(log, f"[local] ERROR {type(exc).__name__}: {exc}")
        try:
            download_results(log)
        except Exception as exc2:  # noqa: BLE001
            log_line(log, f"[local] download after error failed: {exc2}")
        exit_code = 1
    finally:
        try:
            verify_released(log)
        except Exception as exc:  # noqa: BLE001
            log_line(log, f"[local] release failed: {exc}")
        after = None
        try:
            after = usage_snapshot(log)
        except Exception as exc:  # noqa: BLE001
            log_line(log, f"[local] usage after stop failed: {exc}")
        used = None
        if before and after and before["balance"] == before["balance"] and after["balance"] == after["balance"]:
            used = round(before["balance"] - after["balance"], 2)
        report = {
            "balance_before": None if not before else before["balance"],
            "balance_after": None if not after else after["balance"],
            "compute_units_used": used,
            "rate_while_active": None if not mid else mid.get("rate_per_hr"),
            "wall_min": round((time.time() - t0) / 60.0, 2),
            "exit_code": exit_code,
        }
        (OUT / "compute_units.json").write_text(json_dumps(report))
        log_line(log, "[local] compute " + json_dumps(report).rstrip())
        csv_path = OUT / "esmfold2_trimer_pxdesign_and_colab.csv"
        n_pdb = len(list((OUT / "structures").glob("*.pdb"))) if (OUT / "structures").is_dir() else 0
        log_line(log, f"[local] csv_exists={csv_path.is_file()} pdb={n_pdb}")
        log.close()
        _STATE["log"] = None
    return exit_code


def json_dumps(obj) -> str:
    import json
    return json.dumps(obj, indent=2) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
