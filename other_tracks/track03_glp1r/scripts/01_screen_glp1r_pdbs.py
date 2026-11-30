"""Lock coordinate-resolved 6X18 R and curate assembly-contacting ligands."""

import gzip
import re
import sys
from collections import defaultdict
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.SeqUtils import seq1

TRACK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRACK.parent / "receptor_prep"))
from screen import columns, inspect, ranges
from sources import discover, dump, save


def partner(description):
    if re.search(r"nb.?35|nanobody.?35|scfv.?16|^nb$", description):
        return None
    if re.search(
        r"fab|antibody|vhh|nanobody|immunoglobulin|heavy chain|light chain", description
    ):
        return "antibody"
    if "receptor" not in description and re.search(
        r"glucagon|glp.?1|exendin|peptide|glutide|tirzepatide|retatrutide|medi0382|sar425899|g1:ox|srb103",
        description,
    ):
        return "ligand"
    return None


def main():
    data = TRACK / "data/pdbs"
    lit = TRACK / "literature"
    record, ids = discover(TRACK)
    wt = record["sequence"]["value"]
    entries, db = {}, defaultdict(list)
    for code in ids:
        entry, _, binders = inspect(
            data / "rcsb" / (code + ".cif.gz"),
            "P43220",
            wt,
            1,
            len(wt),
            False,
            classify=partner,
        )
        for contact in entry["contacts"].values():
            contact["uniprot_positions"] = contact.pop("mature_positions")
        entries[code] = entry
        for entity, (sequence, description, kind) in binders.items():
            db[sequence].append(
                dict(
                    pdb=code,
                    entity=entity,
                    chains=entry["auth_chains"][entity],
                    description=description,
                    kind=kind,
                )
            )
    with gzip.open(data / "rcsb/6X18.cif.gz", "rt") as f:
        cif = MMCIF2Dict(f)
    residues = {}
    for chain, label, auth, aa, atom in columns(
        cif,
        "_atom_site",
        "auth_asym_id label_seq_id auth_seq_id label_comp_id label_atom_id",
    ):
        if chain == "R" and atom == "CA":
            assert int(label) - 9 == int(auth)
            residues[int(auth)] = seq1(aa)
    pos = sorted(residues)
    seq = "".join(residues[i] for i in pos)
    index = {p: i for i, p in enumerate(pos, 1)}
    hits = [
        h for h in entries["6X18"]["contacts"].values() if h["partner_entity"] == "5"
    ]
    footprint = sorted(set().union(*(h["uniprot_positions"] for h in hits)))
    assert footprint and all(p in index for p in footprint)
    regions = {"ECD": [24, 139]}
    for f in record["features"]:
        bounds = [f["location"][s]["value"] for s in ("start", "end")]
        if f["type"] == "Transmembrane":
            regions["TM" + f["description"].split("=")[-1]] = bounds
    for i in range(1, 4):
        regions[f"ECL{i}"] = [
            regions[f"TM{2 * i}"][1] + 1,
            regions[f"TM{2 * i + 1}"][0] - 1,
        ]
    glyco = [
        f["location"]["start"]["value"]
        for f in record["features"]
        if f["type"] == "Glycosylation"
    ]
    cystines = [
        [int(a), int(b)]
        for kind, c, a, b in columns(
            cif,
            "_struct_conn",
            "conn_type_id ptnr1_auth_asym_id ptnr1_auth_seq_id ptnr2_auth_seq_id",
        )
        if kind == "disulf" and c == "R"
    ]
    chains = [dict(chain_id="A", sequence=seq)]
    spec = dict(
        target_name="glp1r",
        uniprot="P43220",
        reference="6X18 R",
        chains=chains,
        target_chains_full=chains,
        numbering="epitopes use 1-based model indices; structural annotations use P43220",
        model_index_to_uniprot=pos,
        resolved_ranges=ranges(pos),
        regions_uniprot=regions,
        substitutions=[
            f"{wt[i - 1]}{i}{residues[i]}" for i in pos if residues[i] != wt[i - 1]
        ],
        sequons=[
            m.start() + 1
            for m in re.finditer("(?=N[^P][ST])", wt)
            if m.start() + 1 in index
        ],
        annotated_glycosylation=glyco,
        disulfides=cystines,
        footprint_positions=footprint,
        contact_cutoff_angstrom=5,
        epitopes={"glp1_orthosteric_pocket": {"A": [index[i] for i in footprint]}},
    )
    dump(TRACK / "data/glp1r_target_spec.json", spec)
    save(data / "glp1r_official_wt.fasta", f">P43220_6X18_R_resolved\n{seq}\n".encode())
    ecd = "".join(residues[i] for i in pos if i <= 139)
    save(data / "glp1r_resolved_ecd.fasta", f">6X18_R_resolved_ECD\n{ecd}\n".encode())
    dump(lit / "structural_contacts.json", entries)
    fasta, sources, short = [], {}, []
    for s, refs in db.items():
        if len(s) < 40:
            short.append(dict(length=len(s), sources=refs))
            continue
        r = refs[0]
        key = f"{r['pdb']}_{r['entity']}|{r['kind']}"
        fasta.append(f">{key}\n{s}\n")
        sources[key] = refs
    save(lit / "known_binders_novelty_db.fasta", "".join(fasta).encode())
    dump(lit / "novelty_sources.json", dict(included=sources, short_peptides=short))
    print(
        f"{len(entries)} entries, {len(sources)} novelty sequences, {len(short)} short peptides, {len(footprint)} footprint positions"
    )


if __name__ == "__main__":
    main()
