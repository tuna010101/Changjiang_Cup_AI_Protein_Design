"""Rigid-pose geometry, in Angstroms and UniProt P43220 residue numbers."""

import gzip
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser
from Bio.SeqUtils import seq1
from scipy.spatial import cKDTree

TRACK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRACK.parent / "receptor_prep"))
from geometry import heavy_atoms, load_chains


@lru_cache(maxsize=2)
def reference(code):
    with gzip.open(TRACK / f"data/pdbs/rcsb/{code}.cif.gz", "rt") as f:
        return MMCIFParser(QUIET=True).get_structure(code, f)[0]


def protein(chain):
    return {r.id[1]: r for r in chain if r.id[0] == " " and "CA" in r}


def ca(residues, positions):
    return np.array([residues[i]["CA"].coord for i in positions], dtype=float)


def fit(moving, fixed):
    a, b = moving.mean(0), fixed.mean(0)
    u, _, vh = np.linalg.svd((moving - a).T @ (fixed - b))
    u[:, -1] *= np.sign(np.linalg.det(u @ vh))
    rotation = u @ vh
    return rotation, b - a @ rotation


def rms(displacements):
    return float(np.sqrt(np.mean(np.sum(displacements**2, axis=1))))


def measure(target, binder, spec):
    active = protein(reference("6X18")["R"])
    inactive = protein(reference("6LN2")["A"])
    regions = spec["regions_uniprot"]
    common = sorted(target.keys() & active.keys() & inactive.keys())
    # Fit identical helical positions in both states, omitting mobile TM6 and the ECD.
    anchor = [
        p
        for p in common
        if any(
            lo <= p <= hi
            for name, (lo, hi) in regions.items()
            if name.startswith("TM") and name != "TM6"
        )
    ]
    moving = ca(target, anchor)
    xyz = np.array([a.coord for r in binder if r.id[0] == " " for a in heavy_atoms(r)])
    tree = cKDTree(xyz)
    contacts = {
        i
        for i, r in target.items()
        if tree.query([a.coord for a in heavy_atoms(r)])[0].min() < 5
    }
    footprint = set(spec["footprint_positions"])
    region_hits = {
        name: sorted(p for p in contacts if lo <= p <= hi)
        for name, (lo, hi) in regions.items()
    }
    native_ecd = {p for p in footprint if p <= regions["ECD"][1]}
    overlap = sorted(native_ecd & contacts)
    result = dict(
        target_contacts_5A=sorted(contacts),
        footprint_contacts_5A=sorted(contacts & footprint),
        region_contacts_5A=region_hits,
        glp1_ecd_overlap=overlap,
        glp1_ecd_fraction=len(overlap) / len(native_ecd),
        fit_anchor_CA_count=len(anchor),
    )
    # Matched heavy atoms control for missing side chains and engineered mutations.
    keys = [
        (p, k)
        for p in common
        for k in active[p].child_dict.keys() & inactive[p].child_dict.keys()
        if active[p][k].element not in ("H", "D")
        and (active[p].resname == inactive[p].resname or k in ("N", "CA", "C", "O"))
    ]
    for state, ref in [("active", active), ("inactive", inactive)]:
        rot, shift = fit(moving, ca(ref, anchor))
        aligned = xyz @ rot + shift
        result[state + "_fit_rmsd_A"] = rms(moving @ rot + shift - ca(ref, anchor))
        distances = cKDTree([ref[p][k].coord for p, k in keys]).query(aligned)[0]
        result[state + "_clashing_binder_atoms_2A"] = int((distances < 2).sum())
        if state == "active":
            # Inward membrane normal from extracellular to intracellular helix endpoints.
            helices = [regions[f"TM{i}"] for i in range(1, 8)]
            outer = [r[i % 2] for i, r in enumerate(helices)]
            inner = [r[1 - i % 2] for i, r in enumerate(helices)]
            mouth = ca(ref, outer).mean(0)
            axis = ca(ref, inner).mean(0) - mouth
            axis /= np.linalg.norm(axis)
            pocket = [
                a.coord for p in footprint if p > 139 for a in heavy_atoms(ref[p])
            ]
            adjacent = cKDTree(pocket).query(aligned)[0] < 5
            result["pocket_penetration_A"] = (
                float(((aligned[adjacent] - mouth) @ axis).max())
                if adjacent.any()
                else None
            )
    result["excess_inactive_clashing_atoms"] = (
        result["inactive_clashing_binder_atoms_2A"]
        - result["active_clashing_binder_atoms_2A"]
    )
    rot, shift = fit(ca(inactive, anchor), ca(active, anchor))
    result["inactive_to_active_region_CA_rmsd_A"] = {
        name: rms(ca(inactive, positions) @ rot + shift - ca(active, positions))
        for name, (lo, hi) in regions.items()
        if (positions := [p for p in common if lo <= p <= hi])
    }
    result["sequon_asn_ND2_clearance_A"] = {
        str(i): float(tree.query(target[i]["ND2"].coord)[0])
        if i in target and "ND2" in target[i]
        else None
        for i in spec["sequons"]
    }
    result["sequon_CA_distance_A"] = {
        str(i): float(tree.query(target[i]["CA"].coord)[0])
        for i in spec["sequons"]
        if i in target
    }
    return result


def pose_metrics(path, spec):
    _, receptor, binder = load_chains(path)
    pred = protein(receptor)
    seq = spec["target_chains_full"][0]["sequence"]
    if sorted(pred) != list(range(1, len(seq) + 1)) or any(
        seq1(pred[i].resname) != seq[i - 1] for i in pred
    ):
        raise ValueError(
            "Prediction chain A must match the full coordinate-locked target"
        )
    return measure(
        {p: pred[i] for i, p in enumerate(spec["model_index_to_uniprot"], 1)},
        binder,
        spec,
    )


if __name__ == "__main__":
    spec = json.loads((TRACK / "data/glp1r_target_spec.json").read_text())
    native = reference("6X18")
    result = measure(protein(native["R"]), native["P"], spec)
    assert result["target_contacts_5A"] == spec["footprint_positions"]
    print(json.dumps(result, indent=2))
