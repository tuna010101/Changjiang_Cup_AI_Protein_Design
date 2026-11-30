"""Verify crop-indexed TfR1 residues against the deposited 11QC dimer."""
import gzip
import json
from pathlib import Path

from Bio.PDB import FastMMCIFParser, ShrakeRupley
from Bio.PDB.DSSP import residue_max_acc
from Bio.SeqUtils import seq1

ROOT = Path(__file__).resolve().parents[1]
spec = json.loads((ROOT / "data/tfr1_target_spec.json").read_text())
contacts = json.loads((ROOT / "literature/structural_contacts.json").read_text())["contacts"]
excluded = {u for entry in contacts.values() for chain in entry.values() for u in chain["uniprot"]}
with gzip.open(ROOT / "data/pdbs/rcsb/11QC.cif.gz", "rt") as stream:
    model = FastMMCIFParser(QUIET=True).get_structure("11QC", stream)[0]

# Include both chains and deposited glycans in the solvent occlusion calculation.
ShrakeRupley(probe_radius=1.4, n_points=480).compute(model, level="R")
chain = model["A"]
scale = residue_max_acc["Wilke"]  # Tien et al. maximum residue areas, in Å²


def relative_sasa(residue):
    return residue.sasa / scale[residue.resname]


if __name__ == "__main__":
    patch = spec["epitopes"]["apical_patch"]["A"]
    assert patch and len(patch) == len(set(patch))
    for index in patch:
        assert 34 <= index <= len(spec["chains"][0]["sequence"]) == 195
        assert all(abs(index - glycan) > 4 for glycan in (63, 129))
        uniprot = index + 188
        assert uniprot not in excluded
        residue = chain[uniprot]
        assert seq1(residue.resname) == spec["chains"][0]["sequence"][index - 1]
        assert relative_sasa(residue) > 0.25
        print(f"A{index}  UniProt {uniprot}  relative SASA {relative_sasa(residue):.1%}")
