#!/usr/bin/env python3
"""Lock the human receptor and inventory native structural references on CPU."""
import gzip
import json
import re
import sys
from pathlib import Path

from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from tfr1_geometry import native_footprint

TRACK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRACK.parent / "receptor_prep"))
from sources import discover, dump, fetch, save

DATA = TRACK / "data/pdbs"
LIT = TRACK / "literature"


def coordinates(code):
    with gzip.open(DATA / "rcsb" / (code + ".cif.gz"), "rt") as stream:
        return MMCIF2Dict(stream)


def native_ligands(inventory):
    folder = DATA / "ligands"
    folder.mkdir(exist_ok=True)
    records = {}
    sources = {}
    for acc, name, first, last, pdb in [
        ("P02787", "mature_human_transferrin", 20, 698, "1SUV"),
        ("Q30201", "human_HFE_ectodomain", 23, 306, "1DE4"),
        ("P02794", "human_ferritin_heavy_chain", 1, 183, "6H5I"),
    ]:
        path = folder / (acc + ".json")
        if not path.exists():
            save(path, fetch(f"https://rest.uniprot.org/uniprotkb/{acc}.json"))
        record = json.loads(path.read_text())
        assert record["primaryAccession"] == acc
        seq = record["sequence"]["value"][first - 1:last]
        header = f"{acc}|{first}-{last}|{name}|complex={pdb}"
        records[seq] = header
        sources[header] = [{"uniprot": acc, "range": [first, last], "complex": pdb}]

    # Reviewed host and engineered entities in the local inventory.
    partner_entities = {
        "1DE4": ["1", "2"], "1SUV": ["2", "3"],
        "3S9L": ["2"], "3S9M": ["2"], "3S9N": ["2"],
        "6D03": ["2"], "6D04": ["2"], "6D05": ["2"],
        "6GSR": ["1"], "6H5I": ["1"], "6OKD": ["2"],
        "6W3H": ["1"], "6WRV": ["2"], "6WRW": ["2"], "6WRX": ["2"],
    }
    for code, entities in partner_entities.items():
        target = set(inventory[code]["P02786_chains"])
        cif = coordinates(code)
        for entity in entities:
            i = cif["_entity_poly.entity_id"].index(entity)
            chains = cif["_entity_poly.pdbx_strand_id"][i].split(",")
            seq = "".join(cif["_entity_poly.pdbx_seq_one_letter_code_can"][i].split())
            if (not target or not target.isdisjoint(chains) or len(seq) < 40
                    or cif["_entity_poly.type"][i] != "polypeptide(L)"):
                raise ValueError(f"Unexpected partner in {code} entity {entity}")
            description = cif["_entity.pdbx_description"][cif["_entity.id"].index(entity)]
            header = records.setdefault(seq, f"{code}|entity={entity}|chain={chains[0]}")
            sources.setdefault(header, []).append({
                "pdb": code, "entity_id": entity, "auth_chains": chains,
                "description": description,
            })
    save(LIT / "known_binders_novelty_db.fasta",
         "".join(f">{header}\n{seq}\n" for seq, header in records.items()).encode())
    dump(LIT / "novelty_sources.json", sources)


def main():
    u, ids = discover(TRACK)
    full = u["sequence"]["value"]
    wt = full[88:760]
    assert u["primaryAccession"] == "P02786" and len(wt) == 672
    assert wt[0] == "C" and wt[-1] == "F"
    save(DATA / "tfr1_official_wt.fasta", (">P02786 residues 89-760\n" + wt + "\n").encode())
    inventory = {}
    contacts = {}
    for code in ids:
        cif = coordinates(code)
        assert cif["_entry.id"] == [code]
        inventory[code] = {
            "title": cif["_struct.title"][0],
            "P02786_chains": [chain for chain, acc in zip(
                cif.get("_struct_ref_seq.pdbx_strand_id", []),
                cif.get("_struct_ref_seq.pdbx_db_accession", [])) if acc == "P02786"],
        }
        if code in ("11QC", "1SUV"):
            assert set(inventory[code]["P02786_chains"]) == {"A", "B"}
            contacts[code] = {
                chain: native_footprint(cif, chain, partners)
                for chain, partners in (
                    {"A": ["B"], "B": ["A"]} if code == "11QC"
                    else {"A": list("CDEF"), "B": list("CDEF")}
                ).items()
            }
    dump(LIT / "structural_contacts.json", {"cutoff_angstrom": 5, "contacts": contacts})
    dump(LIT / "structure_inventory.json", inventory)
    sequons = [m.start() + 89 for m in re.finditer(r"(?=N[^P][ST])", wt)]
    bonds = []
    for feature in u["features"]:
        if feature["type"] == "Disulfide bond":
            positions = [feature["location"][k]["value"] for k in ("start", "end")]
            assert all(full[p-1] == "C" for p in positions)
            bonds.append({"uniprot": positions, "target": [p-88 for p in positions],
                          "interchain": feature["description"] == "Interchain"})
    dump(TRACK / "data/tfr1_target_spec.json", {
        "uniprot": "P02786", "uniprot_range": [89, 760],
        "target_name": "Human TfR1", "reference": "11QC",
        "target_chains_full": [{"chain_id": "A", "sequence": wt}],
        "chains": [{"chain_id": "A", "sequence": full[188:383]}],
        "apical_domain": {"uniprot": [189, 383], "target": [101, 295]},
        "sequons": [{"uniprot": p, "target": p-88} for p in sequons],
        "disulfides": bonds,
    })
    native_ligands(inventory)
    print("Structures inspected", len(ids), "P02786-positive",
          sum(bool(entry["P02786_chains"]) for entry in inventory.values()))
    for code, chains in contacts.items():
        print(code, {chain: len(sites["target"]) for chain, sites in chains.items()})


if __name__ == "__main__":
    main()
