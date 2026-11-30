#!/usr/bin/env python3
"""Extract chain H sequences from AsterFire RFantibody 179594 PDBs, sort by RF2 interaction_pae, and scrub liabilities."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
RUN_DIR = ROOT / "other_tracks" / "track02_tnfa" / "runs" / "rfantibody_179594"
SC_PATH = RUN_DIR / "design-run" / "3_rf2.sc"
PDB_DIR = RUN_DIR / "design-run" / "final_designs"
OUT_FASTA = RUN_DIR / "rfantibody_179594_vhh.fasta"

AA3 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}


def count_liabilities(seq: str) -> int:
    n_nx = sum(1 for i in range(len(seq) - 2) if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in "ST")
    return seq.count("NG") + seq.count("NS") + seq.count("DG") + seq.count("DS") + n_nx


def scrub_sequence(seq: str) -> tuple[str, int]:
    chars = list(seq)
    edits = 0
    for _ in range(64):
        s = "".join(chars)
        if count_liabilities(s) == 0:
            break
        changed = False
        for i in range(len(s) - 2):
            if s[i] == "N" and s[i + 1] != "P" and s[i + 2] in "ST":
                chars[i] = "Q"
                edits += 1
                changed = True
                break
        if changed:
            continue
        for i in range(len(s) - 1):
            pair = s[i : i + 2]
            if pair in ("NG", "NS"):
                chars[i] = "Q"
                edits += 1
                changed = True
                break
            if pair in ("DG", "DS"):
                chars[i] = "E"
                edits += 1
                changed = True
                break
        if not changed:
            break
    return "".join(chars), edits


def parse_chain_h(pdb_path: Path) -> str:
    res: dict[str, str] = {}
    for line in pdb_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("ATOM  ") and line[21] == "H" and line[12:16].strip() == "CA":
            res.setdefault(line[22:27], AA3[line[17:20].strip()])
    return "".join(res.values())


def main() -> None:
    lines = [ln.split() for ln in SC_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    header, body = lines[0], lines[1:]
    sc_map = {row[header.index("tag")]: dict(zip(header, row)) for row in body}

    records = []
    for pdb_path in sorted(PDB_DIR.glob("*.pdb")):
        tag = pdb_path.stem
        seq = parse_chain_h(pdb_path)
        meta = sc_map[tag]
        ipae = float(meta["interaction_pae"])
        cdr_rmsd = float(meta["target_aligned_cdr_rmsd"])
        clean_seq, edits = scrub_sequence(seq)
        assert count_liabilities(clean_seq) == 0, f"failed scrub for {tag}"
        assert clean_seq.count("C") == 2, f"unexpected cys for {tag}"
        records.append((ipae, cdr_rmsd, tag, seq, clean_seq, edits))

    records.sort(key=lambda x: x[0])
    fasta_lines: list[str] = []
    for rank, (ipae, cdr_rmsd, tag, seq, clean_seq, edits) in enumerate(records, 1):
        short_tag = tag.replace("samples_", "").replace("_best", "")
        clean_id = f"rfa179594_{short_tag}_clean"
        fasta_lines.append(f">{clean_id} rank={rank} rf2_ipae={ipae:.2f} cdr_rmsd={cdr_rmsd:.2f} edits={edits}")
        fasta_lines.append(clean_seq)
        if rank <= 4:
            raw_id = f"rfa179594_{short_tag}_raw"
            fasta_lines.append(f">{raw_id} rank={rank} rf2_ipae={ipae:.2f} cdr_rmsd={cdr_rmsd:.2f} raw_liab={count_liabilities(seq)}")
            fasta_lines.append(seq)

    OUT_FASTA.write_text("\n".join(fasta_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(fasta_lines)//2} sequences ({len(records)} clean + top 4 raw) to {OUT_FASTA}")
    for rank, (ipae, cdr_rmsd, tag, seq, _, edits) in enumerate(records[:10], 1):
        print(f"  #{rank}: {tag} L={len(seq)} cys={seq.count('C')} raw_liab={count_liabilities(seq)} scrub_edits={edits} rf2_ipae={ipae:.2f} cdr_rmsd={cdr_rmsd:.2f}")


if __name__ == "__main__":
    main()
