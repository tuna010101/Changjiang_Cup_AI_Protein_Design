#!/usr/bin/env python3
"""Offload a short Track-5 TL1A Mosaic-Boltz2 batch to a Colab A100, then stop the VM.

Local RTX 5090 is already on lengths 68/76/84/92. This job is the orthogonal
long-length set 86/94/98. Step counts are deliberately small so the rented
A100 stays inside a ~12–20 min wall clock. The VM is stopped in ``finally``.
"""

from __future__ import annotations

import atexit
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track05_tl1a"
OUT = TRACK / "runs" / "01_generation" / "colab_a100"
COLAB = ROOT / "envs" / "colab_cli" / "bin" / "colab"
ADC = Path("/root/.config/colab-cli/colab_adc.json")
SESSION = "t5_a100"

SRC_MOSAIC = ROOT / "tools" / "mosaic" / "src" / "mosaic"
SRC_BOLTZ = ROOT / "tools" / "mosaic" / ".venv" / "lib" / "python3.12" / "site-packages" / "boltz"
SRC_JOLTZ = ROOT / "tools" / "mosaic" / ".venv" / "lib" / "python3.12" / "site-packages" / "joltz"
SRC_IPSAE = ROOT / "scripts" / "ipsae_utils.py"
SRC_PDB = TRACK / "data" / "pdbs" / "tl1a_2re9_dimerAB_clean.pdb"
SRC_FASTA = TRACK / "data" / "pdbs" / "tl1a_official_wt.fasta"
SRC_A3M = TRACK / "runs" / "01_generation" / "mosaic_boltz2" / "target_msa256.a3m"

EXEC_TIMEOUT_S = 20 * 60
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_TOKEN = re.compile(r"(ya29\.[0-9A-Za-z\-_]+|Bearer\s+[A-Za-z0-9\-_.]+)")

_STATE = {"started": False, "stopped": False}


def redact(text: str) -> str:
    text = _EMAIL.sub("[redacted-email]", text)
    text = _TOKEN.sub("[redacted-token]", text)
    return text


def colab_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("ALL_PROXY", None)
    env.pop("all_proxy", None)
    env["GOOGLE_APPLICATION_CREDENTIALS"] = str(ADC)
    env["PYTHONUNBUFFERED"] = "1"
    # One POST per attempt. A100 capacity misses return HTTP 503; internal retries just repeat that.
    env["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    return env


def log_line(handle, text: str) -> None:
    clean = redact(text)
    sys.stdout.write(clean)
    sys.stdout.flush()
    handle.write(clean)
    handle.flush()


def run_colab(args: list[str], log, timeout: float, stdin: str | None = None) -> int:
    cmd = [str(COLAB), "--auth=adc", *args]
    log_line(log, f"\n[local] $ colab {' '.join(args)}  (timeout {timeout:.0f}s)\n")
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
            log_line(log, line)
        elif proc.poll() is not None:
            break
        if time.time() > deadline:
            log_line(log, f"[local] timeout after {timeout:.0f}s; killing colab client\n")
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


def usage_snapshot(log) -> dict[str, float]:
    proc = subprocess.run(
        [str(COLAB), "--auth=adc", "usage"],
        capture_output=True,
        text=True,
        env=colab_env(),
        timeout=60,
    )
    text = redact((proc.stdout or "") + (proc.stderr or ""))
    log_line(log, text if text.endswith("\n") else text + "\n")
    bal = re.search(r"Current balance:\s*([0-9.]+)", text)
    rate = re.search(r"Usage rate:\s*([0-9.]+)/hr", text)
    active = re.search(r"Active assignments:\s*([0-9.]+)", text)
    return {
        "balance": float(bal.group(1)) if bal else float("nan"),
        "rate_per_hr": float(rate.group(1)) if rate else float("nan"),
        "active": float(active.group(1)) if active else float("nan"),
    }


def stop_session(log) -> None:
    if _STATE["stopped"] or not _STATE["started"]:
        return
    try:
        rc = run_colab(["stop", "-s", SESSION], log, timeout=120)
    except Exception as exc:  # noqa: BLE001
        log_line(log, f"[local] stop failed: {exc}\n")
        return
    if rc == 0:
        _STATE["stopped"] = True
    else:
        log_line(log, f"[local] stop rc={rc}; will retry once on exit\n")


def add_tree(tar: tarfile.TarFile, src: Path, arc_root: str) -> None:
    for path in src.rglob("*"):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if "proteinmpnn" in path.parts and "weights" in path.parts:
            continue
        rel = path.relative_to(src)
        tar.add(path, arcname=str(Path(arc_root) / rel))


def build_payload(dest: Path) -> None:
    missing = [p for p in (SRC_MOSAIC, SRC_BOLTZ, SRC_JOLTZ, SRC_IPSAE, SRC_PDB, SRC_FASTA, SRC_A3M) if not p.exists()]
    if missing:
        raise FileNotFoundError("missing inputs: " + ", ".join(str(p) for p in missing))
    if dest.exists():
        dest.unlink()
    with tarfile.open(dest, "w:gz") as tar:
        add_tree(tar, SRC_MOSAIC, "vendor/mosaic")
        add_tree(tar, SRC_BOLTZ, "vendor/boltz")
        add_tree(tar, SRC_JOLTZ, "vendor/joltz")
        tar.add(SRC_IPSAE, arcname="ipsae_utils.py")
        tar.add(SRC_PDB, arcname="tl1a_2re9_dimerAB_clean.pdb")
        tar.add(SRC_FASTA, arcname="tl1a_official_wt.fasta")
        tar.add(SRC_A3M, arcname="target_msa256.a3m")


REMOTE = r'''
import gc
import json
import os
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request
from pathlib import Path

# Env must be set before the first JAX import.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.90"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"
os.environ["MOSAIC_CACHE_DIR"] = "/content/t5/cache"
os.environ["HF_HOME"] = "/content/t5/cache/huggingface"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
os.environ["PIP_ROOT_USER_ACTION"] = "ignore"

sys.path[:0] = ["/content/t5/vendor", "/content/t5"]

BASE = Path("/content/t5")
OUT = BASE / "out"
CACHE = BASE / "cache" / "boltz"
PDB_PATH = BASE / "tl1a_2re9_dimerAB_clean.pdb"
FASTA_PATH = BASE / "tl1a_official_wt.fasta"
A3M_PATH = BASE / "target_msa256.a3m"
TAR_PATH = Path("/content/t5_colab_results.tar.gz")

LENGTHS = (86, 94, 98)
MSA_KEEP = 48
APGM_STEPS = 2
SHARP_STEPS = 1
SAMPLER_STEPS = 5
BUDGET_S = 18 * 60
UNIPROT_START = 72
CHAIN_LEN = 180
PDB_FIRST = 88
PDB_LAST = 251
FLOOR_SITES = (
    ("A", 207, "N"),
    ("A", 208, "W"),
    ("A", 209, "F"),
    ("A", 241, "E"),
    ("B", 175, "D"),
    ("B", 176, "S"),
    ("B", 192, "T"),
)

STATE = {
    "t0": time.time(),
    "sequences": 0,
    "structures": 0,
    "lengths_done": [],
    "per_length": [],
    "error": None,
    "gpu_name": None,
    "gpu_peak_util": 0,
    "gpu_peak_mem_mib": 0,
    "install_s": None,
    "weights_s": None,
}


def gpu_query():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=20,
        ).strip().splitlines()[0]
    except Exception as exc:
        return {"error": str(exc)}
    parts = [p.strip() for p in out.split(",")]
    if len(parts) < 4:
        return {"raw": out}
    name, util, used, total = parts[0], parts[1], parts[2], parts[3]
    rec = {
        "name": name,
        "util": int(float(util)),
        "mem_used_mib": int(float(used)),
        "mem_total_mib": int(float(total)),
    }
    STATE["gpu_name"] = name
    STATE["gpu_peak_util"] = max(STATE["gpu_peak_util"], rec["util"])
    STATE["gpu_peak_mem_mib"] = max(STATE["gpu_peak_mem_mib"], rec["mem_used_mib"])
    return rec


def gpu_logger(stop_evt):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "gpu_samples.csv"
    if not path.exists():
        path.write_text("t_s,util_pct,mem_used_mib,mem_total_mib,name\n")
    while not stop_evt.is_set():
        rec = gpu_query()
        if "util" in rec:
            with path.open("a") as handle:
                handle.write(
                    f"{time.time() - STATE['t0']:.1f},{rec['util']},{rec['mem_used_mib']},{rec['mem_total_mib']},{rec['name']}\n"
                )
            print(
                f"[gpu] {rec['name']} util={rec['util']}% mem={rec['mem_used_mib']}/{rec['mem_total_mib']} MiB",
                flush=True,
            )
        stop_evt.wait(25)


def pip_install(packages):
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed", *packages]
    print("[pip]", " ".join(packages), flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    last = time.time()
    assert proc.stdout is not None
    for line in proc.stdout:
        tail.append(line)
        if len(tail) > 40:
            tail.pop(0)
        if time.time() - last > 20:
            print(f"[pip] still running {time.time() - STATE['t0']:.0f}s", flush=True)
            last = time.time()
    rc = proc.wait()
    if rc != 0:
        sys.stdout.write("".join(tail))
        raise RuntimeError(f"pip failed rc={rc}")


def ensure_deps():
    t0 = time.time()
    import importlib.util

    torch_spec = importlib.util.find_spec("torch")
    if torch_spec is None:
        raise RuntimeError("Colab image has no torch")
    import torch

    print(
        f"[env] python={sys.version.split()[0]} torch={torch.__version__} cuda={torch.version.cuda} avail={torch.cuda.is_available()}",
        flush=True,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda is not available on this VM")
    needed = []
    for mod, pkg in (
        ("gemmi", "gemmi"),
        ("equinox", "equinox"),
        ("jaxtyping", "jaxtyping"),
        ("einops", "einops"),
        ("einx", "einx"),
        ("fairscale", "fairscale"),
        ("rdkit", "rdkit"),
        ("numba", "numba"),
        ("chembl_structure_pipeline", "chembl-structure-pipeline"),
        ("mashumaro", "mashumaro"),
        ("modelcif", "modelcif"),
        ("pytorch_lightning", "pytorch-lightning==2.5.0"),
        ("Bio", "biopython"),
    ):
        if importlib.util.find_spec(mod) is None:
            needed.append(pkg)
    if needed:
        pip_install(needed)
    # Colab already ships a CUDA 13 JAX. Reinstalling jax[cuda12] clashes with that plugin.
    import jax

    devs = [str(d) for d in jax.devices()]
    print("[jax]", jax.__version__, devs, flush=True)
    if not any("cuda" in d.lower() or "gpu" in d.lower() for d in devs):
        try:
            pip_install(["jax[cuda12_local]"])
        except RuntimeError as exc:
            print(f"[jax] cuda12_local install failed ({exc}); trying jax[cuda12]", flush=True)
            pip_install(["jax[cuda12]"])
        devs = [str(d) for d in jax.devices()]
        print("[jax] after install", jax.__version__, devs, flush=True)
        if not any("cuda" in d.lower() or "gpu" in d.lower() for d in devs):
            raise RuntimeError(f"JAX did not see the GPU: {devs}")
    import torch as torch2

    if not torch2.cuda.is_available():
        raise RuntimeError("pip replaced Colab CUDA torch with a CPU build")
    pkg_for = {
        "einx": "einx",
        "einops": "einops",
        "yaml": "pyyaml",
        "sklearn": "scikit-learn",
        "Bio": "biopython",
        "numba": "numba",
        "fairscale": "fairscale",
        "gemmi": "gemmi",
        "rdkit": "rdkit",
        "mashumaro": "mashumaro",
        "modelcif": "modelcif",
        "chembl_structure_pipeline": "chembl-structure-pipeline",
        "pytorch_lightning": "pytorch-lightning==2.5.0",
        "ihm": "ihm",
    }
    for _attempt in range(6):
        try:
            import boltz.main  # noqa: F401
            import joltz  # noqa: F401
            import mosaic.models.boltz2  # noqa: F401
            print("[import] mosaic boltz2 stack ok", flush=True)
            break
        except ModuleNotFoundError as exc:
            mod = (exc.name or "missing").split(".")[0]
            pkg = pkg_for.get(mod, mod)
            print(f"[import] missing {exc.name}; installing {pkg}", flush=True)
            pip_install([pkg])
            for key in list(sys.modules):
                if key == mod or key.startswith(mod + ".") or key.startswith(("boltz", "joltz", "mosaic")):
                    del sys.modules[key]
    else:
        raise RuntimeError("mosaic boltz2 stack still missing imports")
    STATE["install_s"] = round(time.time() - t0, 1)
    print(f"[env] deps ready in {STATE['install_s']:.1f}s", flush=True)


def download(url, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[dl] reuse {dest.name} ({dest.stat().st_size / 1e6:.0f} MB)", flush=True)
        return
    print(f"[dl] {url} -> {dest.name}", flush=True)
    last = {"pct": -10}

    def hook(block, block_size, total):
        if total <= 0:
            return
        pct = int(100 * block * block_size / total)
        if pct >= last["pct"] + 10:
            last["pct"] = pct
            print(f"[dl] {dest.name} {min(pct, 100)}%", flush=True)

    urllib.request.urlretrieve(url, dest, hook)
    print(f"[dl] {dest.name} {dest.stat().st_size / 1e6:.1f} MB", flush=True)


def prepare_weights():
    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    download(
        "https://huggingface.co/boltz-community/boltz-2/resolve/main/boltz2_conf.ckpt",
        CACHE / "boltz2_conf.ckpt",
    )
    download(
        "https://huggingface.co/boltz-community/boltz-1/resolve/main/ccd.pkl",
        CACHE / "ccd.pkl",
    )
    mols_tar = CACHE / "mols.tar"
    download(
        "https://huggingface.co/boltz-community/boltz-2/resolve/main/mols.tar",
        mols_tar,
    )
    mols = CACHE / "mols"
    if not mols.exists():
        print("[dl] extracting mols.tar", flush=True)
        with tarfile.open(mols_tar, "r") as tar:
            tar.extractall(CACHE)
    # Affinity weights are unused. A placeholder skips the extra 2 GB download inside download_boltz2.
    aff = CACHE / "boltz2_aff.ckpt"
    if not aff.exists():
        aff.write_bytes(b"")
    STATE["weights_s"] = round(time.time() - t0, 1)
    print(f"[dl] weights ready in {STATE['weights_s']:.1f}s", flush=True)


def read_wt():
    seq = "".join(ln.strip() for ln in FASTA_PATH.read_text().splitlines() if ln.strip() and not ln.startswith(">"))
    if len(seq) != CHAIN_LEN or seq[0] != "L" or seq[-1] != "L":
        raise RuntimeError(f"WT is not Leu72-Leu251: len={len(seq)}")
    return seq


def epitope_index(chain, resseq):
    offset = 0 if chain == "A" else CHAIN_LEN
    return offset + (int(resseq) - UNIPROT_START)


def assert_hotspots(wt, chains):
    import gemmi

    neighbor = wt[206 - UNIPROT_START]
    if neighbor != "S" or wt[207 - UNIPROT_START] != "N":
        raise RuntimeError(f"expected S206/N207, got {neighbor}/{wt[207 - UNIPROT_START]}")
    idxs = []
    for chain_name, resseq, aa in FLOOR_SITES:
        idx = epitope_index(chain_name, resseq)
        if wt[resseq - UNIPROT_START] != aa:
            raise RuntimeError(f"WT {chain_name}{resseq} is not {aa}")
        pdb_chain, pdb_seq = chains[chain_name]
        pdb_local = resseq - PDB_FIRST
        pdb_aa = pdb_seq[pdb_local]
        if pdb_aa != aa or pdb_chain[pdb_local].seqid.num != resseq:
            raise RuntimeError(f"PDB {chain_name}{resseq} is {pdb_aa}")
        idxs.append(idx)
        print(f"[index] floor {chain_name}{resseq}{aa} -> target_idx {idx}", flush=True)
    print("[index] S206 is not a hotspot. N207 is target_idx 135. JAX has not started.", flush=True)
    return idxs


def load_chains():
    import gemmi

    st = gemmi.read_structure(str(PDB_PATH))
    st.remove_ligands_and_waters()
    chains = {}
    for name in ("A", "B"):
        chain = st[0][name]
        seq = gemmi.one_letter_code([res.name for res in chain])
        ids = [(res.seqid.num, res.seqid.icode.strip()) for res in chain]
        expected = [(i, "") for i in range(PDB_FIRST, PDB_LAST + 1)]
        if ids != expected:
            raise RuntimeError(f"chain {name} resseq is not {PDB_FIRST}..{PDB_LAST}")
        chains[name] = (chain, seq)
    return chains


def cap_a3m(src: Path, dest: Path, nkeep: int) -> Path:
    lines = [ln for ln in src.read_text().splitlines() if ln.strip()]
    out = []
    n = 0
    i = 0
    while i + 1 < len(lines) and n < nkeep:
        if not lines[i].startswith(">"):
            raise RuntimeError("a3m out of register")
        out.append(lines[i])
        out.append(lines[i + 1])
        n += 1
        i += 2
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(out) + "\n")
    print(f"[msa] {src.name} -> {dest.name} seqs={n}", flush=True)
    return dest


def pack():
    if not OUT.exists():
        return
    with tarfile.open(TAR_PATH, "w:gz") as tar:
        for path in OUT.rglob("*"):
            if path.is_file():
                tar.add(path, arcname=str(path.relative_to(OUT)))
    print(f"[pack] {TAR_PATH} {TAR_PATH.stat().st_size / 1e6:.2f} MB", flush=True)


def write_summary(extra=None):
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "engine": "mosaic-boltz2",
        "session": "t5_a100",
        "lengths_requested": list(LENGTHS),
        "lengths_completed": STATE["lengths_done"],
        "n_sequences": STATE["sequences"],
        "n_structures": STATE["structures"],
        "apgm_steps": APGM_STEPS,
        "sharp_steps": SHARP_STEPS,
        "sampler_steps": SAMPLER_STEPS,
        "greedy_steps": 0,
        "mpnn_variants": 0,
        "msa_keep": MSA_KEEP,
        "recycling_steps": 1,
        "inverse_folding_in_loss": False,
        "gpu_name": STATE["gpu_name"],
        "gpu_peak_util_pct": STATE["gpu_peak_util"],
        "gpu_peak_mem_mib": STATE["gpu_peak_mem_mib"],
        "install_s": STATE["install_s"],
        "weights_s": STATE["weights_s"],
        "per_length": STATE["per_length"],
        "wall_min": round((time.time() - STATE["t0"]) / 60.0, 2),
        "error": STATE["error"],
        "note": "Tight A100 batch. Orthogonal to the local 68/76/84/92 run. Structure loss only; no ProteinMPNN term.",
    }
    if extra:
        summary.update(extra)
    (OUT / "generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[T5_SUMMARY] " + json.dumps(summary), flush=True)
    return summary


def elapsed():
    return time.time() - STATE["t0"]


def run_design():
    import gemmi
    import jax
    import jax.numpy as jnp
    import numpy as np
    from Bio.Align import PairwiseAligner

    import mosaic.losses.structure_prediction as sp
    import mosaic.models.boltz2 as boltz2_module
    from mosaic.common import TOKENS
    from mosaic.losses.transformations import NoCys
    from mosaic.models.boltz2 import Boltz2
    from mosaic.optimizers import batched_eval, batched_simplex_APGM
    from mosaic.structure_prediction import TargetChain
    from ipsae_utils import compute_ipsae_from_pae, compute_sequence_developability

    gpu = gpu_query()
    print("[gpu] startup", gpu, flush=True)
    if "name" not in gpu or "A100" not in gpu["name"] or gpu["mem_total_mib"] < 35000:
        raise RuntimeError(f"refusing non-A100-40GB runtime: {gpu}")

    wt = read_wt()
    chains = load_chains()
    for name, (_chain, pdb_seq) in chains.items():
        if pdb_seq != wt[PDB_FIRST - UNIPROT_START :]:
            raise RuntimeError(f"chain {name} sequence is not the WT crystal slice")
        aligner = PairwiseAligner(scoring="blastp", mode="local")
        aligner.open_gap_score = -1000
        aligner.extend_gap_score = -1000
        hit = None
        for aln in aligner.align(wt, pdb_seq):
            q0, q1 = int(aln.coordinates[0][0]), int(aln.coordinates[0][1])
            t0, t1 = int(aln.coordinates[1][0]), int(aln.coordinates[1][1])
            if t0 == 0 and (t1 - t0) == len(pdb_seq) and (q1 - q0) == len(pdb_seq):
                hit = q0
                break
        if hit != PDB_FIRST - UNIPROT_START:
            raise RuntimeError(f"template alignment start {hit}")
    floor_idx = assert_hotspots(wt, chains)
    a3m = cap_a3m(A3M_PATH, OUT / "target_msa48.a3m", MSA_KEEP)
    query = a3m.read_text().splitlines()[1].strip()
    if query != wt:
        raise RuntimeError("capped a3m query is not Leu72-Leu251")

    print(f"[boltz2] loading weights after {elapsed() / 60:.1f} min", flush=True)
    t_model = time.time()
    model = Boltz2()
    sampler = model.sampler(SAMPLER_STEPS)
    print(f"[boltz2] model ready in {time.time() - t_model:.1f}s", flush=True)
    cys_idx = TOKENS.index("C")
    tokens_19 = TOKENS[:cys_idx] + TOKENS[cys_idx + 1 :]
    target_len = 2 * CHAIN_LEN
    fasta_path = OUT / "designs_colab.fasta"
    jsonl_path = OUT / "designs.jsonl"
    struct_dir = OUT / "structures"
    struct_dir.mkdir(parents=True, exist_ok=True)

    def features_for(length):
        tmpl_a = chains["A"][0].clone()
        tmpl_b = chains["B"][0].clone()
        chain_objs = [
            TargetChain(sequence="X" * length, use_msa=False),
            TargetChain(sequence=wt, use_msa=True, template_chain=tmpl_a),
            TargetChain(sequence=wt, use_msa=True, template_chain=tmpl_b),
        ]
        tf, template_yaml = boltz2_module.build_template_yaml("ABC", chain_objs)
        if tf is None or not template_yaml:
            raise RuntimeError("template CIF was not built")
        yaml = "\n".join(
            [
                "version: 1",
                "sequences:",
                f"  - protein:\n      id: [A]\n      sequence: {'X' * length}\n      msa: empty",
                f"  - protein:\n      id: [B]\n      sequence: {wt}\n      msa: {a3m}",
                f"  - protein:\n      id: [C]\n      sequence: {wt}\n      msa: {a3m}",
                template_yaml.rstrip(),
                "",
            ]
        )
        features, writer = boltz2_module.load_features_and_structure_writer(yaml)
        writer._tl1a_template_handle = tf
        import boltz.data.const as const

        rt = np.asarray(features["res_type"])
        while rt.ndim > 2:
            rt = rt[0]
        letters = []
        for row in rt:
            token = const.tokens[int(np.argmax(row))]
            letters.append(const.prot_token_to_letter.get(token, "?"))
        seq = "".join(letters)
        if len(seq) != length + target_len or seq[length:] != wt + wt or any(aa != "X" for aa in seq[:length]):
            raise RuntimeError(f"feature order failed L={length}: {seq[:24]}...{seq[length:length+8]}")
        if seq[length + 135] != "N" or seq[length + 134] != "S":
            raise RuntimeError("N207/S206 check failed on featurized target")
        print(f"[features] L={length} tokens={len(seq)} msa={np.asarray(features['msa']).shape}", flush=True)
        return features, writer

    for length in LENGTHS:
        if elapsed() > BUDGET_S:
            print(f"[stop] budget {BUDGET_S / 60:.0f} min hit before L={length}", flush=True)
            break
        print(f"\n=== [boltz2] L={length} epitope=floor sites={len(floor_idx)} t={elapsed() / 60:.1f} min ===", flush=True)
        tb = time.time()
        try:
            features, writer = features_for(length)
            contact = sp.BinderTargetContact(epitope_idx=floor_idx, contact_distance=16.0)
            structure_loss = (
                1.5 * contact
                + 1.0 * sp.WithinBinderContact()
                + 0.05 * sp.TargetBinderPAE()
                + 0.05 * sp.BinderTargetPAE()
                + 0.04 * sp.IPTMLoss()
                + 0.4 * sp.WithinBinderPAE()
                + 0.025 * sp.pTMEnergy()
                + 0.1 * sp.PLDDTLoss()
            )
            loss = NoCys(
                model.build_loss(
                    loss=structure_loss,
                    features=features,
                    recycling_steps=1,
                    sampler=sampler,
                    num_samples=1,
                )
            )
            seed = (42 + 10007 * int(length)) % (2**31 - 1)
            gumbel = jax.random.gumbel(key=jax.random.key(seed), shape=(length, 19))
            init = jax.nn.softmax(0.5 * gumbel)[None, :, :]
            _, best = batched_simplex_APGM(
                loss_function=loss,
                x=init,
                n_steps=APGM_STEPS,
                stepsize=0.15 * np.sqrt(length),
                momentum=0.2,
                scale=1.0,
                max_gradient_norm=1.0,
            )
            sharp, _ = batched_simplex_APGM(
                loss_function=loss,
                x=jnp.log(best + 1e-5),
                n_steps=SHARP_STEPS,
                stepsize=0.5 * np.sqrt(length),
                momentum=0.0,
                scale=1.3,
                logspace=True,
                max_gradient_norm=1.0,
            )
            seq = "".join(tokens_19[int(t)] for t in np.asarray(jnp.argmax(sharp[0], axis=-1)))
            if len(seq) != length or "C" in seq:
                raise RuntimeError(f"sequence failed length/NoCys check: {seq}")
            pred = model.predict(
                PSSM=jax.nn.one_hot(jnp.array([TOKENS.index(aa) for aa in seq]), 20),
                features=features,
                recycling_steps=1,
                sampler=sampler,
                key=jax.random.key(0),
                writer=writer,
            )
            pae = np.asarray(pred.pae, dtype=np.float64)
            if pae.ndim == 3:
                pae = pae[0]
            plddt = np.asarray(pred.plddt, dtype=np.float64).reshape(-1)
            if plddt.max() <= 1.5:
                plddt = plddt * 100.0
            ipsae = compute_ipsae_from_pae(pae, target_len=target_len, binder_len=length, target_first=False)
            iptm = float(np.asarray(pred.iptm))
            plddt_b = float(plddt[:length].mean())
            dev = compute_sequence_developability(seq)
            design_id = f"colab_a100_floor_L{length}_b000_r0"
            rec = {
                "design_id": design_id,
                "engine": "mosaic-boltz2",
                "source": "colab_a100",
                "epitope_mode": "floor",
                "epitope_idx": floor_idx,
                "sequence": seq,
                "length": length,
                "gen_iptm": round(iptm, 4),
                "gen_ipsae_max": round(float(ipsae["ipsae_max"]), 4),
                "gen_plddt_binder": round(plddt_b, 2),
                "high_quality": bool(ipsae["ipsae_max"] >= 0.40 and plddt_b >= 70.0 and dev["n_cys"] == 0),
                "elapsed_length_s": round(time.time() - tb, 1),
                **dev,
            }
            cif_path = struct_dir / f"{design_id}.cif"
            pdb_out = struct_dir / f"{design_id}.pdb"
            pred.st.make_mmcif_document().write_file(str(cif_path))
            pred.st.write_pdb(str(pdb_out))
            with jsonl_path.open("a") as handle:
                handle.write(json.dumps(rec) + "\n")
            with fasta_path.open("a") as handle:
                handle.write(f">{design_id}\n{seq}\n")
            STATE["sequences"] += 1
            STATE["structures"] += 1
            STATE["lengths_done"].append(length)
            STATE["per_length"].append(rec)
            print(
                f"[+] {design_id} ipSAE={rec['gen_ipsae_max']:.3f} ipTM={rec['gen_iptm']:.3f} "
                f"pLDDT={rec['gen_plddt_binder']:.1f} {time.time() - tb:.1f}s",
                flush=True,
            )
        except Exception as exc:
            print(f"[fail] L={length} {exc}", flush=True)
            traceback.print_exc()
            STATE["per_length"].append({"length": length, "error": str(exc), "elapsed_length_s": round(time.time() - tb, 1)})
            if "RESOURCE_EXHAUSTED" in str(exc) or "Out of memory" in str(exc):
                print("[stop] GPU OOM; not attempting a longer chain", flush=True)
                break
        finally:
            write_summary()
            pack()
            gc.collect()
        if elapsed() > BUDGET_S:
            print("[stop] budget reached after this length", flush=True)
            break


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stop_evt = threading.Event()
    threading.Thread(target=gpu_logger, args=(stop_evt,), daemon=True).start()
    try:
        gpu = gpu_query()
        print("[boot]", gpu, flush=True)
        ensure_deps()
        prepare_weights()
        run_design()
    except Exception:
        STATE["error"] = traceback.format_exc()
        print(STATE["error"], flush=True)
    finally:
        stop_evt.set()
        write_summary()
        pack()
        gpu_query()
        print(
            f"[DONE] sequences={STATE['sequences']} structures={STATE['structures']} "
            f"wall_min={elapsed() / 60:.2f} gpu={STATE['gpu_name']}",
            flush=True,
        )
    if STATE["sequences"] <= 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
'''


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "launch.log"
    remote_path = OUT / "remote_design.py"
    payload = OUT / "payload.tar.gz"
    remote_path.write_text(REMOTE)
    log = log_path.open("a")

    def _stop_on_exit() -> None:
        if _STATE["stopped"] or not _STATE["started"]:
            return
        with log_path.open("a") as handle:
            stop_session(handle)

    atexit.register(_stop_on_exit)

    import signal

    def _on_signal(signum, _frame):
        log_line(log, f"[local] signal {signum}; stopping Colab session\n")
        _stop_on_exit()
        raise SystemExit(128 + int(signum))

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)
    t0 = time.time()
    before = None
    mid = None
    before_stop = None
    try:
        log_line(log, f"[local] start {time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
        before = usage_snapshot(log)
        log_line(log, "[local] building payload\n")
        build_payload(payload)
        log_line(log, f"[local] payload {payload.stat().st_size / 1e6:.1f} MB\n")
        if os.environ.get("T5_SKIP_NEW") == "1":
            log_line(log, "[local] reusing existing session t5_a100\n")
            _STATE["started"] = True
            mid = usage_snapshot(log)
        else:
            rc = 1
            attempts = 8
            for attempt in range(1, attempts + 1):
                rc = run_colab(["new", "-s", SESSION, "--gpu", "A100"], log, timeout=120)
                if rc == 0:
                    break
                log_line(
                    log,
                    f"[local] colab new attempt {attempt}/{attempts} failed rc={rc}. "
                    "No VM is held. Sleeping 30s before retry.\n",
                )
                time.sleep(30)
            if rc != 0:
                raise RuntimeError(f"colab new failed rc={rc}")
            _STATE["started"] = True
            mid = usage_snapshot(log)
        rc = run_colab(
            ["upload", "-s", SESSION, str(payload), "/content/t5_payload.tar.gz"],
            log,
            timeout=180,
        )
        if rc != 0:
            raise RuntimeError(f"upload failed rc={rc}")
        rc = run_colab(
            ["exec", "-s", SESSION, "--timeout", "120"],
            log,
            timeout=180,
            stdin=(
                "import tarfile\n"
                "from pathlib import Path\n"
                "Path('/content/t5').mkdir(parents=True, exist_ok=True)\n"
                "with tarfile.open('/content/t5_payload.tar.gz') as tar:\n"
                "    tar.extractall('/content/t5')\n"
                "print('extracted', len(list(Path('/content/t5').rglob('*'))))\n"
            ),
        )
        if rc != 0:
            raise RuntimeError(f"extract failed rc={rc}")
        rc = run_colab(
            ["exec", "-s", SESSION, "--timeout", "0", "-f", str(remote_path)],
            log,
            timeout=EXEC_TIMEOUT_S,
        )
        log_line(log, f"[local] remote exec rc={rc}\n")
        dl = OUT / "t5_colab_results.tar.gz"
        dl_rc = run_colab(
            ["download", "-s", SESSION, "/content/t5_colab_results.tar.gz", str(dl)],
            log,
            timeout=180,
        )
        if dl_rc == 0 and dl.exists():
            with tarfile.open(dl, "r:gz") as tar:
                tar.extractall(OUT)
            log_line(log, "[local] results extracted\n")
        else:
            log_line(log, f"[local] download rc={dl_rc}\n")
        before_stop = usage_snapshot(log)
    except Exception as exc:
        log_line(log, f"[local] ERROR {exc}\n")
        raise
    finally:
        stop_session(log)
        after = None
        try:
            after = usage_snapshot(log)
        except Exception as exc:  # noqa: BLE001
            log_line(log, f"[local] usage after stop failed: {exc}\n")
        used = None
        if before and after and before["balance"] == before["balance"] and after["balance"] == after["balance"]:
            used = round(before["balance"] - after["balance"], 2)
        report = {
            "balance_before": None if not before else before["balance"],
            "balance_after": None if not after else after["balance"],
            "compute_units_used": used,
            "rate_while_active": None if not mid else mid.get("rate_per_hr"),
            "rate_before_stop": None if not before_stop else before_stop.get("rate_per_hr"),
            "wall_min": round((time.time() - t0) / 60.0, 2),
        }
        (OUT / "compute_units.json").write_text(__import__("json").dumps(report, indent=2) + "\n")
        log_line(log, "[local] compute " + __import__("json").dumps(report) + "\n")
        n_seq = n_struct = None
        fasta = OUT / "designs_colab.fasta"
        if fasta.exists():
            n_seq = sum(1 for ln in fasta.read_text().splitlines() if ln.startswith(">"))
        struct = OUT / "structures"
        if struct.exists():
            n_struct = len(list(struct.glob("*.pdb")))
        log_line(log, f"[local] sequences={n_seq} structures={n_struct}\n")
        log.close()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        raise
