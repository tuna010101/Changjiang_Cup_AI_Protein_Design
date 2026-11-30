#!/usr/bin/env python3
"""Fetch a ColabFold MMseqs2 a3m for TL1A Leu72–Leu251.

Uses curl so the local proxy CA is the same one that already reaches RCSB.
The monomer alignment is target.a3m. Homodimer and homotrimer a3m files repeat
each aligned sequence once per chain: the three chains are the same sequence,
so a paired search of identical copies does not add homologs.
"""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
import time
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang/other_tracks/track05_tl1a")
FASTA = ROOT / "data" / "pdbs" / "tl1a_official_wt.fasta"
OUT_DIR = ROOT / "data" / "pdbs"
RAW = OUT_DIR / "msa_raw"
HOST = "https://api.colabfold.com"


def curl(args: list[str], timeout: int) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["curl", "-sS", "--max-time", str(timeout), *args],
        capture_output=True,
        check=False,
    )


def read_fasta(path: Path) -> tuple[str, str]:
    header = "target"
    seq = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            header = line[1:].strip()
        else:
            seq.append(line.strip())
    return header, "".join(seq)


def combine_a3m(raw: Path) -> tuple[str, int]:
    combined: list[str] = []
    seen = False
    for fname in ("uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m"):
        path = raw / fname
        if not path.exists():
            continue
        lines = [ln.replace("\x00", "") for ln in path.read_text(errors="replace").splitlines()]
        lines = [ln for ln in lines if ln.strip()]
        if not seen:
            combined.extend(lines)
            seen = True
        else:
            combined.extend(lines[2:])
    text = "\n".join(combined) + "\n"
    n = sum(1 for ln in combined if ln.startswith(">"))
    return text, n


def expand_homooligomer(monomer_text: str, copies: int) -> str:
    lines = [ln for ln in monomer_text.splitlines() if ln.strip()]
    out = []
    i = 0
    while i < len(lines):
        if not lines[i].startswith(">"):
            raise RuntimeError(f"a3m alignment out of register near: {lines[i][:40]}")
        header = lines[i]
        seq = lines[i + 1] if i + 1 < len(lines) else ""
        out.append(header)
        out.append(seq * copies)
        i += 2
    return "\n".join(out) + "\n"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    header, seq = read_fasta(FASTA)
    if len(seq) != 180 or seq[0] != "L" or seq[-1] != "L":
        raise SystemExit(f"unexpected target sequence len={len(seq)} ends={seq[:1]}{seq[-1:]}")
    query = f">101\n{seq}\n"
    print(f"Submitting ColabFold MSA for {header} len={len(seq)}", flush=True)
    post = curl(
        [
            "-H", "User-Agent: changjiang-track05-tl1a",
            "--data-urlencode", f"q={query}",
            "--data-urlencode", "mode=env",
            f"{HOST}/ticket/msa",
        ],
        timeout=90,
    )
    if post.returncode != 0:
        raise SystemExit(post.stderr.decode()[:500])
    raw = post.stdout.decode(errors="replace")
    if not raw.strip().startswith("{"):
        raise SystemExit(f"ticket response was not JSON: {raw[:400]!r} stderr={post.stderr.decode()[:300]!r}")
    ticket = json.loads(raw)
    job_id = ticket.get("id")
    if not job_id:
        raise SystemExit(f"no ticket id: {post.stdout[:400]!r}")
    print(f"Ticket {job_id} status={ticket.get('status')}", flush=True)
    status = None
    for attempt in range(180):
        poll = curl(
            ["-H", "User-Agent: changjiang-track05-tl1a", f"{HOST}/ticket/{job_id}"],
            timeout=60,
        )
        if poll.returncode != 0:
            time.sleep(5)
            continue
        body = json.loads(poll.stdout.decode() or "{}")
        status = body.get("status")
        if status == "COMPLETE":
            print(f"COMPLETE after {attempt} polls", flush=True)
            break
        if status in ("ERROR", "MAINTENANCE"):
            raise SystemExit(f"server status {status}: {body}")
        if attempt % 6 == 0:
            print(f"poll {attempt} status={status}", flush=True)
        time.sleep(5)
    else:
        raise SystemExit("timed out waiting for ColabFold MSA")

    dl = curl(
        ["-H", "User-Agent: changjiang-track05-tl1a", f"{HOST}/result/download/{job_id}"],
        timeout=180,
    )
    if dl.returncode != 0 or not dl.stdout:
        raise SystemExit(f"download failed: {dl.stderr.decode()[:400]}")
    tar_path = RAW / "tl1a_msa.tar.gz"
    tar_path.write_bytes(dl.stdout)
    with tarfile.open(fileobj=io.BytesIO(dl.stdout), mode="r:gz") as tf:
        tf.extractall(RAW)
        names = tf.getnames()
    print("extracted", names, flush=True)
    monomer, n_seq = combine_a3m(RAW)
    (OUT_DIR / "target.a3m").write_text(monomer)
    (OUT_DIR / "target_dimerAB.a3m").write_text(expand_homooligomer(monomer, 2))
    (OUT_DIR / "target_trimer.a3m").write_text(expand_homooligomer(monomer, 3))
    meta = {
        "query_header": header,
        "query_length": len(seq),
        "job_id": job_id,
        "mode": "env",
        "n_sequences_monomer": n_seq,
        "files": {
            "monomer": str(OUT_DIR / "target.a3m"),
            "dimer": str(OUT_DIR / "target_dimerAB.a3m"),
            "trimer": str(OUT_DIR / "target_trimer.a3m"),
        },
        "homooligomer_note": "dimer and trimer a3m repeat each monomer alignment row; chains are identical O95150 Leu72-Leu251",
    }
    (OUT_DIR / "msa_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
