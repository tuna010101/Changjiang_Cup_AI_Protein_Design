#!/usr/bin/env python3
"""Fetch and cache MMseqs2 MSA (a3m) for IL-7Ra (P16871-1 Glu21-Asp239)
via the official ColabFold MMseqs2 API (https://api.colabfold.com).
"""

from __future__ import annotations

import io
import os
import tarfile
import time
from pathlib import Path

import requests

ROOT = Path("/root/autodl-tmp/changjiang")
FASTA = ROOT / "data" / "target" / "IL7Ra_21_239.fasta"
OUT_DIR = ROOT / "data" / "target" / "msa"
HOST_URL = "https://api.colabfold.com"


def read_single_fasta(path: Path) -> tuple[str, str]:
    header = "target"
    seq = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            header = line[1:].strip()
        else:
            seq.append(line.strip())
    return header, "".join(seq)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    header, seq = read_single_fasta(FASTA)
    print(f"Submitting MMseqs2 MSA job for {header} (len={len(seq)}) to {HOST_URL}...")

    headers = {"User-Agent": "changjiang-cup-2026-il7ra"}
    mode = "env"  # standard ColabFold uniref30 + colabfold_envdb
    r = requests.post(
        f"{HOST_URL}/ticket/msa",
        data={"q": f">101\n{seq}\n", "mode": mode},
        headers=headers,
        timeout=60,
    )
    r.raise_for_status()
    ticket = r.json()
    job_id = ticket["id"]
    print(f"Ticket ID: {job_id}, initial status: {ticket.get('status')}")

    for attempt in range(120):
        st = requests.get(f"{HOST_URL}/ticket/{job_id}", headers=headers, timeout=60)
        st.raise_for_status()
        status = st.json().get("status")
        if status == "COMPLETE":
            print(f"MSA job COMPLETE after {attempt} polls.")
            break
        if status in ("ERROR", "MAINTENANCE"):
            raise RuntimeError(f"MMseqs2 server returned status={status}: {st.text}")
        time.sleep(5)
    else:
        raise TimeoutError("Timed out waiting for MMseqs2 MSA")

    dl = requests.get(f"{HOST_URL}/result/download/{job_id}", headers=headers, timeout=180)
    dl.raise_for_status()
    tar_path = OUT_DIR / "il7ra_msa.tar.gz"
    tar_path.write_bytes(dl.content)

    with tarfile.open(fileobj=io.BytesIO(dl.content), mode="r:gz") as tf:
        tf.extractall(OUT_DIR)
        names = tf.getnames()
    print("Extracted MSA files:", names)

    # Combine uniref.a3m + bfd.mgnify30.metaeuk30.smag30.a3m into a single clean a3m (standard ColabFold)
    combined_lines = []
    seen_header = False
    for fname in ["uniref.a3m", "bfd.mgnify30.metaeuk30.smag30.a3m"]:
        p = OUT_DIR / fname
        if not p.exists():
            continue
        lines = p.read_text().splitlines()
        # Strip null bytes if any
        lines = [ln.replace("\x00", "") for ln in lines if ln.replace("\x00", "").strip()]
        if not seen_header:
            combined_lines.extend(lines)
            seen_header = True
        else:
            # skip query header+seq (first 2 lines)
            combined_lines.extend(lines[2:])
    combined_path = OUT_DIR / "IL7Ra_21_239_combined.a3m"
    combined_path.write_text("\n".join(combined_lines) + "\n")
    n_seqs = sum(1 for ln in combined_lines if ln.startswith(">"))
    print(f"Wrote {combined_path} ({n_seqs} sequences)")


if __name__ == "__main__":
    main()
