"""Geometry on full-length predicted chains with mature receptor numbering."""

from Bio.PDB import MMCIFParser
from scipy.spatial import cKDTree


def load_chains(path):
    model = MMCIFParser(QUIET=True).get_structure("prediction", path)[0]
    return model, model["A"], model["B"]


def heavy_atoms(chain):
    return [a for a in chain.get_atoms() if a.element not in ("H", "D")]


def interface(target, binder, spec):
    atoms = heavy_atoms(target)
    tree = cKDTree([a.coord for a in heavy_atoms(binder)])
    distances = tree.query([a.coord for a in atoms])[0]
    contacts = {a.parent.id[1] for a, d in zip(atoms, distances) if d < 5}
    glyco = set(spec["annotated_glycosylation"]) | set(spec["sequons"])
    glycan_dist = [
        float(d)
        for a, d in zip(atoms, distances)
        if a.parent.id[1] in glyco and a.name == "ND2"
    ]
    return {
        "target_contacts_5A": sorted(contacts),
        "footprint_contacts_5A": sorted(
            contacts.intersection(spec["footprint_positions"])
        ),
        "glycan_asn_ND2_min_A": min(glycan_dist, default=None),
    }
