#!/usr/bin/env python3
"""Parse UniProt P16871-1 (Glu21-Asp239) and PDB 3DI3 (IL-7 / IL-7Ra complex).

Outputs:
  - data/target/IL7Ra_21_239.fasta
  - data/target/3DI3_B_clean.pdb
  - data/target/target_analysis.json
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path("/root/autodl-tmp/changjiang")
TARGET_DIR = ROOT / "data" / "target"

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
}


def parse_fasta(path: Path) -> tuple[str, str]:
    header = ""
    seq_lines = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            header = line[1:].strip()
        else:
            seq_lines.append(line.strip())
    return header, "".join(seq_lines)


def parse_pdb_atoms(path: Path):
    chains: dict[str, dict[int, list[tuple[str, str, float, float, float]]]] = {}
    raw_lines_b: list[str] = []
    for line in path.read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        altloc = line[16]
        if altloc not in (" ", "A"):
            continue
        atom_name = line[12:16].strip()
        resname = line[17:20].strip()
        if resname not in AA3_TO_1:
            continue
        chain = line[21]
        resseq = int(line[22:26])
        icode = line[26].strip()
        if icode:
            continue
        x = float(line[30:38])
        y = float(line[38:46])
        z = float(line[46:54])
        chains.setdefault(chain, {}).setdefault(resseq, []).append(
            (atom_name, resname, x, y, z)
        )
        if chain == "B":
            # Normalize altloc to space
            clean_line = line[:16] + " " + line[17:]
            raw_lines_b.append(clean_line)
    return chains, raw_lines_b


def min_atom_dist(atoms1, atoms2) -> float:
    best = float("inf")
    for _, _, x1, y1, z1 in atoms1:
        for _, _, x2, y2, z2 in atoms2:
            d2 = (x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2
            if d2 < best:
                best = d2
    return math.sqrt(best)


def ca_coord(atoms):
    for name, _, x, y, z in atoms:
        if name == "CA":
            return (x, y, z)
    return None


def main():
    header, full_seq = parse_fasta(TARGET_DIR / "P16871.fasta")
    # Official Changjiang Cup 2026 spec: UniProt P16871-1, Glu21-Asp239 (1-indexed inclusive)
    start_pos, end_pos = 21, 239
    target_seq = full_seq[start_pos - 1 : end_pos]
    assert target_seq[0] == "E", f"Expected E at pos 21, got {target_seq[0]}"
    assert target_seq[-1] == "D", f"Expected D at pos 239, got {target_seq[-1]}"
    assert len(target_seq) == 219, f"Expected length 219, got {len(target_seq)}"

    # Write official target FASTA
    fasta_out = TARGET_DIR / "IL7Ra_21_239.fasta"
    fasta_out.write_text(f">IL7Ra_P16871_21_239\n{target_seq}\n")

    # Parse UniProt JSON features
    uni = json.loads((TARGET_DIR / "P16871.json").read_text())
    glycosylation = []
    disulfides = []
    domains = []
    for feat in uni.get("features", []):
        ftype = feat.get("type")
        loc = feat.get("location", {})
        s = loc.get("start", {}).get("value")
        e = loc.get("end", {}).get("value")
        desc = feat.get("description", "")
        if s is None or e is None:
            continue
        if ftype == "Glycosylation" and start_pos <= s <= end_pos:
            glycosylation.append({
                "uniprot_pos": s,
                "local_pos": s - start_pos + 1,
                "aa": full_seq[s - 1],
                "motif": full_seq[s - 1 : s + 2],
                "description": desc,
            })
        elif ftype == "Disulfide bond" and start_pos <= s <= end_pos and start_pos <= e <= end_pos:
            disulfides.append({
                "uniprot_pair": [s, e],
                "local_pair": [s - start_pos + 1, e - start_pos + 1],
            })
        elif ftype in ("Domain", "Signal", "Topological domain", "Transmembrane"):
            domains.append({"type": ftype, "start": s, "end": e, "description": desc})

    # Also scan sequence for all N-X-[ST] sequons (X != P) inside 21..239
    sequons = []
    for m in re.finditer(r"N[^P][ST]", target_seq):
        local_pos = m.start() + 1
        uni_pos = start_pos + m.start()
        sequons.append({
            "uniprot_pos": uni_pos,
            "local_pos": local_pos,
            "motif": m.group(0),
        })

    # Parse 3DI3.pdb
    chains, raw_lines_b = parse_pdb_atoms(TARGET_DIR / "3DI3.pdb")
    chain_summary = {}
    for ch, res_map in sorted(chains.items()):
        res_nums = sorted(res_map.keys())
        seq_str = "".join(AA3_TO_1[res_map[r][0][1]] for r in res_nums)
        chain_summary[ch] = {
            "num_residues": len(res_nums),
            "min_res": res_nums[0],
            "max_res": res_nums[-1],
            "seq_preview": seq_str[:40] + "...",
        }

    # Check alignment of 3DI3 chain B to P16871 21..239
    res_b = chains["B"]
    b_nums = sorted(res_b.keys())
    # Map PDB numbering to UniProt numbering by checking offset
    matches_by_offset = {}
    for offset in range(-50, 50):
        m = 0
        total = 0
        for r in b_nums:
            uni_r = r + offset
            if 1 <= uni_r <= len(full_seq):
                total += 1
                if AA3_TO_1[res_b[r][0][1]] == full_seq[uni_r - 1]:
                    m += 1
        if total > 0:
            matches_by_offset[offset] = (m, total)
    best_offset = max(matches_by_offset, key=lambda k: matches_by_offset[k][0])
    best_matches, best_total = matches_by_offset[best_offset]

    # Identify mutations/mismatches and missing residues in 3DI3 chain B vs P16871 21..239
    mismatches = []
    resolved_uni = set()
    for r in b_nums:
        uni_r = r + best_offset
        resolved_uni.add(uni_r)
        pdb_aa = AA3_TO_1[res_b[r][0][1]]
        if start_pos <= uni_r <= end_pos:
            uni_aa = full_seq[uni_r - 1]
            if pdb_aa != uni_aa:
                mismatches.append({
                    "pdb_res": r,
                    "uniprot_pos": uni_r,
                    "local_pos": uni_r - start_pos + 1,
                    "pdb_aa": pdb_aa,
                    "uniprot_aa": uni_aa,
                })
    missing_uni = [p for p in range(start_pos, end_pos + 1) if p not in resolved_uni]

    # Find IL-7 (chain A) <-> IL-7Ra (chain B) interface contacts (<4.5 A)
    res_a = chains["A"]
    interface_b = []
    for r_b in b_nums:
        best_d = float("inf")
        for r_a in res_a:
            d = min_atom_dist(res_b[r_b], res_a[r_a])
            if d < best_d:
                best_d = d
        if best_d <= 4.5:
            uni_r = r_b + best_offset
            interface_b.append({
                "pdb_res": r_b,
                "uniprot_pos": uni_r,
                "local_pos": uni_r - start_pos + 1,
                "aa": full_seq[uni_r - 1] if 1 <= uni_r <= len(full_seq) else "?",
                "pdb_aa": AA3_TO_1[res_b[r_b][0][1]],
                "min_dist_to_IL7": round(best_d, 2),
            })

    # Compute distance of each interface residue to nearest resolved glycosylation Asn CA and C-terminus CA
    glyc_cas = {}
    for g in glycosylation:
        pdb_r = g["uniprot_pos"] - best_offset
        if pdb_r in res_b:
            c = ca_coord(res_b[pdb_r])
            if c:
                glyc_cas[g["uniprot_pos"]] = c

    cterm_pdb_r = max(b_nums)
    cterm_ca = ca_coord(res_b[cterm_pdb_r])
    for item in interface_b:
        c = ca_coord(res_b[item["pdb_res"]])
        if c and glyc_cas:
            dists = {
                gp: math.dist(c, gc) for gp, gc in glyc_cas.items()
            }
            nearest_g = min(dists, key=dists.get)
            item["nearest_glycan_uniprot"] = nearest_g
            item["dist_to_nearest_glycan_CA"] = round(dists[nearest_g], 2)
        if c and cterm_ca:
            item["dist_to_cterm_CA"] = round(math.dist(c, cterm_ca), 2)

    # Save cleaned 3DI3 chain B PDB
    clean_pdb = TARGET_DIR / "3DI3_B_clean.pdb"
    clean_pdb.write_text("\n".join(raw_lines_b) + "\nEND\n")

    summary = {
        "uniprot_accession": "P16871-1",
        "official_range_uniprot": [start_pos, end_pos],
        "target_length": len(target_seq),
        "target_sequence": target_seq,
        "pdb_chains": chain_summary,
        "chain_B_pdb_to_uniprot_offset": best_offset,
        "chain_B_alignment_matches": f"{best_matches}/{best_total}",
        "chain_B_mismatches_in_target_range": mismatches,
        "chain_B_missing_uniprot_residues": missing_uni,
        "uniprot_glycosylation_sites": glycosylation,
        "all_NXST_sequons": sequons,
        "disulfide_bonds": disulfides,
        "domains": domains,
        "il7_interface_residues_4.5A": interface_b,
    }
    out_json = TARGET_DIR / "target_analysis.json"
    out_json.write_text(json.dumps(summary, indent=2))

    # Print concise report
    print(f"Target: P16871-1 Glu21-Asp239 (len={len(target_seq)})")
    print(f"3DI3 chains: {list(chain_summary.keys())}")
    for ch, info in chain_summary.items():
        print(f"  Chain {ch}: {info['num_residues']} res ({info['min_res']}..{info['max_res']})")
    print(f"3DI3 chain B -> UniProt offset: {best_offset:+d} ({best_matches}/{best_total} matches)")
    print(f"Mismatches in 3DI3 B vs WT P16871-1: {mismatches}")
    print(f"Missing residues in 3DI3 B (UniProt): {missing_uni}")
    print(f"N-Glycosylation sites (UniProt): {[ (g['uniprot_pos'], g['local_pos'], g['motif']) for g in glycosylation ]}")
    print(f"All N-X-[ST] sequons: {[ (s['uniprot_pos'], s['local_pos'], s['motif']) for s in sequons ]}")
    print(f"Disulfide bonds (UniProt / local): {[ (d['uniprot_pair'], d['local_pair']) for d in disulfides ]}")
    print(f"IL-7 interface residues on IL-7Ra (<4.5A, n={len(interface_b)}):")
    for it in interface_b:
        print(
            f"  PDB {it['pdb_res']:3d} | UniProt {it['aa']}{it['uniprot_pos']:3d} "
            f"| Local {it['local_pos']:3d} | d(IL7)={it['min_dist_to_IL7']:4.2f}A "
            f"| d(glycan N{it.get('nearest_glycan_uniprot')} CA)={it.get('dist_to_nearest_glycan_CA')}A "
            f"| d(Cterm CA)={it.get('dist_to_cterm_CA')}A"
        )


if __name__ == "__main__":
    main()
