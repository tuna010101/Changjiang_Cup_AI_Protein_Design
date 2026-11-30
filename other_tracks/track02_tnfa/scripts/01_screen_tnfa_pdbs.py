#!/usr/bin/env python3
"""Screen RCSB structures for human TNF-alpha (P01375, Val77-Leu233), extract
TNFR1/TNFR2 receptor cleft hotspots, VHH/mAb footprints, clean 1TNF C3 trimer PDB,
and known-binder novelty FASTA database.
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

import gemmi
import numpy as np
from Bio import Align

ROOT = Path("/root/autodl-tmp/changjiang")
TRACK = ROOT / "other_tracks" / "track02_tnfa"
PDB_DIR = TRACK / "data" / "pdbs"
RCSB_DIR = PDB_DIR / "rcsb"
LIT_DIR = TRACK / "literature"

MUST_IDS = [
    "1TNF",  # Apo human TNF-alpha trimer (official canonical reference)
    "2AZ5",  # Human TNF-alpha trimer (small-molecule ref / high-res)
    "7KP7",  # Human TNF-alpha + TNFR1
    "3ALQ",  # Human TNF-alpha + TNFR2
    "5M2I",  # Human TNF-alpha + VHH#1 (trimer-interprotomer / cross-reactive VHH)
    "5M2J",  # Human TNF-alpha + VHH#2
    "5M2M",  # Human TNF-alpha + VHH#3
    "3WD5",  # TNF-alpha + Adalimumab Fab
    "4G3Y",  # TNF-alpha + Infliximab Fab
    "5WUX",  # TNF-alpha + Certolizumab Fab
    "6OOY",  # TNF-alpha + Golimumab Fab
]


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read().decode("utf-8", errors="replace")


def download_file(url: str, dst: Path) -> bool:
    if dst.is_file() and dst.stat().st_size > 100:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            dst.write_bytes(resp.read())
        return True
    except Exception as exc:
        print(f"[WARN] failed {url}: {exc}", flush=True)
        return False


def rcsb_search_p01375() -> list[str]:
    query = {
        "query": {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession",
                "operator": "exact_match",
                "value": "P01375",
            },
        },
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": 100}},
    }
    req = urllib.request.Request(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        data=json.dumps(query).encode("utf-8"),
        headers={"Content-Type": "application/json", "User-Agent": "Mozilla/5.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [hit["identifier"] for hit in data.get("result_set", [])]


def rcsb_entry_info(pdb_id: str) -> dict:
    p = RCSB_DIR / f"{pdb_id}_entry.json"
    if not p.is_file():
        download_file(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}", p)
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def load_struct(pdb_id: str) -> gemmi.Structure | None:
    cif = RCSB_DIR / f"{pdb_id}.cif"
    pdb = RCSB_DIR / f"{pdb_id}.pdb"
    if download_file(f"https://files.rcsb.org/download/{pdb_id}.cif", cif):
        try:
            return gemmi.read_structure(str(cif))
        except Exception:
            pass
    if download_file(f"https://files.rcsb.org/download/{pdb_id}.pdb", pdb):
        try:
            return gemmi.read_structure(str(pdb))
        except Exception:
            pass
    return None


def chain_poly_seq(ch: gemmi.Chain) -> tuple[str, list[gemmi.Residue]]:
    res_list = [r for r in ch.get_polymer() if r.entity_type == gemmi.EntityType.Polymer]
    seq = gemmi.one_letter_code([r.name for r in res_list]).replace("X", "")
    # Keep aligned residue mapping matching non-X standard/resolved residues
    std_res = [r for r in res_list if gemmi.one_letter_code([r.name]) != "X"]
    return "".join(gemmi.one_letter_code([r.name]) for r in std_res), std_res


def map_chain_to_wt(ch_seq: str, wt_seq: str) -> tuple[float, dict[int, int]]:
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.match_score = 2.0
    al.mismatch_score = -1.0
    al.open_gap_score = -4.0
    al.extend_gap_score = -0.5
    aln = al.align(wt_seq, ch_seq)[0]
    mapping = {}
    matches = 0
    for (a0, a1), (b0, b1) in zip(*aln.aligned):
        for i in range(a1 - a0):
            if wt_seq[a0 + i] == ch_seq[b0 + i]:
                matches += 1
            mapping[b0 + i] = a0 + i + 1  # 1-indexed WT (1..157)
    cov_id = matches / max(1, len(ch_seq))
    return cov_id, mapping


def heavy_coords(res: gemmi.Residue) -> np.ndarray:
    pts = [[a.pos.x, a.pos.y, a.pos.z] for a in res if not a.is_hydrogen()]
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 3), dtype=np.float64)


def main() -> None:
    PDB_DIR.mkdir(parents=True, exist_ok=True)
    RCSB_DIR.mkdir(parents=True, exist_ok=True)
    LIT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify UniProt P01375
    fasta_txt = fetch_text("https://rest.uniprot.org/uniprotkb/P01375.fasta")
    full_seq = "".join(ln.strip() for ln in fasta_txt.splitlines() if not ln.startswith(">"))
    wt_soluble = full_seq[76:233]  # 0-indexed 76..233 = Val77..Leu233 (157 aa)
    assert wt_soluble.startswith("VRSSSRTPSDKPVAH") and wt_soluble.endswith("IIAL") and len(wt_soluble) == 157, (len(wt_soluble), wt_soluble[:20], wt_soluble[-10:])
    cys_pos = [i + 1 for i, aa in enumerate(wt_soluble) if aa == "C"]
    nxst = [
        f"N{i+1}{wt_soluble[i+1]}{wt_soluble[i+2]}"
        for i in range(len(wt_soluble) - 2)
        if wt_soluble[i] == "N" and wt_soluble[i + 1] != "P" and wt_soluble[i + 2] in "ST"
    ]
    print(f"[UNIPROT P01375] full={len(full_seq)} soluble(Val77-Leu233)={len(wt_soluble)} Cys={cys_pos} NxST={nxst}")

    (PDB_DIR / "tnfa_official_wt.fasta").write_text(
        f">tnfa_P01375_Val77_Leu233_monomer\n{wt_soluble}\n"
        f">tnfa_P01375_Val77_Leu233_trimer\n{wt_soluble}:{wt_soluble}:{wt_soluble}\n",
        encoding="utf-8",
    )

    # 2. Query RCSB for all P01375 entries and inspect titles for VHH / nanobody / TNFR
    all_p01375 = rcsb_search_p01375()
    print(f"[RCSB] P01375 entries returned: {len(all_p01375)}")
    extra_vhh = []
    for pid in all_p01375:
        if pid in MUST_IDS:
            continue
        info = rcsb_entry_info(pid)
        title = (info.get("struct", {}) or {}).get("title", "")
        if re.search(r"(vhh|nanobody|single[- ]domain|camelid|ozoralizumab|sonelokimab|receptor|tnfr)", title, re.I):
            extra_vhh.append((pid, title))
            print(f"  [RCSB-HIT] {pid}: {title}")

    inspect_ids = list(dict.fromkeys(MUST_IDS + [p for p, _ in extra_vhh[:12]]))

    # 3. Parse structures, map contacts & extract known binder sequences
    binder_records: dict[str, tuple[str, str]] = {}  # seq -> (name, seq)
    contact_summary: dict[str, list[int]] = {}
    vhh_footprints: dict[str, dict] = {}

    for pid in inspect_ids:
        st = load_struct(pid)
        if st is None:
            continue
        m0 = st[0]
        info = rcsb_entry_info(pid)
        title = (info.get("struct", {}) or {}).get("title", "")
        tnf_chains = []
        partner_chains = []
        for ch in m0:
            seq, res_list = chain_poly_seq(ch)
            if len(seq) < 40:
                continue
            cid, mapping = map_chain_to_wt(seq, wt_soluble)
            if cid >= 0.85 and len(seq) <= 175:
                tnf_chains.append((ch.name, seq, res_list, mapping))
            else:
                partner_chains.append((ch.name, seq, res_list))

        # Build clean canonical 1TNF trimer PDB
        if pid == "1TNF":
            # Save clean A, B, C coordinates in canonical 1..157 numbering
            out_st = gemmi.Structure()
            out_m = gemmi.Model("0")
            for ch_name in ("A", "B", "C"):
                src = m0[ch_name]
                seq, res_list, mapping = None, None, None
                for nm, s, rl, mp in tnf_chains:
                    if nm == ch_name:
                        seq, res_list, mapping = s, rl, mp
                        break
                print(f"[1TNF chain {ch_name}] len={len(seq)} wt_range={min(mapping.values())}..{max(mapping.values())}")
                new_ch = gemmi.Chain(ch_name)
                for idx_r, r in enumerate(res_list):
                    rc = r.clone()
                    rc.seqid = gemmi.SeqId(mapping[idx_r], " ")
                    rc.subchain = ch_name
                    new_ch.add_residue(rc)
                out_m.add_chain(new_ch)
            out_st.add_model(out_m)
            out_st.write_pdb(str(PDB_DIR / "tnfa_1tnf_trimer_clean.pdb"))

        # Contact mapping on trimeric complexes
        if partner_chains and tnf_chains:
            wt_hits_by_partner = defaultdict(set)
            for pname, pseq, pres in partner_chains:
                is_receptor = bool(re.search(r"(receptor|tnfr)", title, re.I)) and len(pseq) > 130
                if not is_receptor and 70 <= len(pseq) <= 360:
                    tag = f"{pid}_chain{pname}"
                    if pseq not in binder_records:
                        binder_records[pseq] = (tag, pseq)
                p_pts = [heavy_coords(r) for r in pres]
                p_all = np.vstack([x for x in p_pts if len(x)]) if any(len(x) for x in p_pts) else np.zeros((0, 3))
                if not len(p_all):
                    continue
                for tname, tseq, tres, tmap in tnf_chains:
                    for idx_r, r in enumerate(tres):
                        rc = heavy_coords(r)
                        if not len(rc):
                            continue
                        d2 = np.sum((rc[:, None, :] - p_all[None, :, :]) ** 2, axis=-1)
                        if float(np.sqrt(d2.min())) <= 4.5:
                            wt_pos = tmap.get(idx_r)
                            if wt_pos is not None:
                                wt_hits_by_partner[pname].add(wt_pos)
            all_hits = sorted({x for s in wt_hits_by_partner.values() for x in s})
            contact_summary[pid] = all_hits
            vhh_footprints[pid] = {
                "title": title,
                "n_tnf_chains": len(tnf_chains),
                "partner_lengths": {pn: len(ps) for pn, ps, _ in partner_chains},
                "per_partner_wt_contacts": {pn: sorted(v) for pn, v in wt_hits_by_partner.items()},
            }
            print(f"[{pid}] TNF={len(tnf_chains)} partners={vhh_footprints[pid]['partner_lengths']} contacts={len(all_hits)} | {title[:75]}")

    # Write known_binders_novelty_db.fasta (WT + all PDB VHH/Fab chains)
    nov_lines = [f">WT_TNFA_P01375_Val77_Leu233\n{wt_soluble}\n"]
    for seq, (tag, _) in sorted(binder_records.items(), key=lambda kv: kv[1][0]):
        nov_lines.append(f">{tag}\n{seq}\n")
    (LIT_DIR / "known_binders_novelty_db.fasta").write_text("".join(nov_lines), encoding="utf-8")

    # Save structured structural lock JSON + concise markdown
    lock = {
        "uniprot": "P01375",
        "region": "Val77-Leu233",
        "length": len(wt_soluble),
        "wt_sequence": wt_soluble,
        "disulfide_1based": cys_pos,
        "nxst_glycan_motifs": nxst,
        "canonical_pdb": "1TNF",
        "entries": vhh_footprints,
        "n_known_binder_chains": len(binder_records),
    }
    (LIT_DIR / "tnfa_structural_lock.json").write_text(json.dumps(lock, indent=2, default=int), encoding="utf-8")

    md = [
        "# TNF-α (`P01375`, `Val77–Leu233`) Structural Lock & Epitope Map\n\n",
        f"- **Canonical Target**: Human TNF-α ectodomain (`Val77–Leu233`, `{len(wt_soluble)} aa` × 3 = `{3*len(wt_soluble)} aa` homotrimer)\n",
        f"- **Intramolecular Disulfide**: `Cys{cys_pos[0]}–Cys{cys_pos[1]}` (mature `1..157` numbering; `Cys145–Cys177` in full `P01375`)\n",
        f"- **N-Glycan Sequons**: `{nxst or 'None (0 NxS/T in soluble Val77–Leu233)'}`\n",
        f"- **Novelty DB**: `{len(binder_records)}` unique PDB anti-TNF VHH/Fab chains + WT TNF-α written to `known_binders_novelty_db.fasta`\n\n",
        "## Receptor & Antibody/VHH Footprints (1-based `Val77–Leu233`)\n\n",
        "| PDB | Description | Partner Lengths | TNF-α Contact Positions (< 4.5 Å) |\n| :---: | :--- | :--- | :--- |\n",
    ]
    for pid, meta in vhh_footprints.items():
        pos_all = sorted({x for lst in meta["per_partner_wt_contacts"].values() for x in lst})
        md.append(f"| `{pid}` | {meta['title'][:68]} | `{meta['partner_lengths']}` | `{pos_all}` |\n")
    (LIT_DIR / "TNFA_STRUCTURAL_LOCK.md").write_text("".join(md), encoding="utf-8")
    print(f"[DONE] Saved novelty_db={len(binder_records)+1} and TNFA_STRUCTURAL_LOCK.md")


if __name__ == "__main__":
    main()
