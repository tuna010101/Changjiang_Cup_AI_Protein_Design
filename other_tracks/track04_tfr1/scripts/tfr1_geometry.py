"""Measure native TfR1 interfaces and evaluate predicted full-length poses."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "receptor_prep"))
from geometry import interface, load_chains


def pose_metrics(path, spec):
    """Evaluate predicted TfR1–binder pose against apical patch and sequons."""
    _, target, binder = load_chains(path)
    ap_start, ap_end = spec["apical_domain"]["target"]
    ap_patches = spec.get("epitopes", {}).get("apical_patch", {}).get("A", [])
    norm_spec = {
        "annotated_glycosylation": [],
        "sequons": [s["target"] if isinstance(s, dict) else int(s) for s in spec.get("sequons", [])],
        "footprint_positions": [ap_start - 1 + int(r) for r in ap_patches],
    }
    metrics = interface(target, binder, norm_spec)
    metrics["apical_contacts_5A"] = [
        p for p in metrics["target_contacts_5A"] if ap_start <= p <= ap_end
    ]
    return metrics


def native_footprint(cif, receptor_chain, partner_chains, cutoff=5.0):
    """Return receptor residues within cutoff of any partner protein heavy atom."""
    def field(key):
        return np.asarray(cif["_atom_site." + key])

    protein = ((field("group_PDB") == "ATOM") & (field("pdbx_PDB_model_num") == "1")
               & ~np.isin(field("type_symbol"), ["H", "D"])
               & np.isin(field("label_alt_id"), [".", "A"]))
    chain = field("auth_asym_id")
    receptor = protein & (chain == receptor_chain)
    partner = protein & np.isin(chain, partner_chains)
    if not receptor.any() or not partner.any():
        raise ValueError("Missing native protein chain")
    coords = np.column_stack([field("Cartn_" + axis) for axis in "xyz"]).astype(float)
    # Both references align author positions 122–760 directly to P02786.
    pos = field("auth_seq_id")[receptor].astype(int)
    label = field("label_seq_id")[receptor].astype(int)
    if not np.array_equal(pos, label + 121):
        raise ValueError("Unexpected TfR1 residue numbering")
    dist, _ = cKDTree(coords[partner]).query(coords[receptor])
    full = np.unique(pos[dist <= cutoff])
    return {"uniprot": full.tolist(), "target": (full - 88).tolist()}
