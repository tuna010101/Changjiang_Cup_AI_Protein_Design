"""EGFR full-ectodomain interface contacts and pH-dependent charge estimates."""

import sys
from collections import Counter
from pathlib import Path

from Bio.PDB.SASA import ShrakeRupley
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "receptor_prep"))
from geometry import interface, load_chains

ACID = {"ASP": ("OD1", "OD2"), "GLU": ("OE1", "OE2")}
BASE = {"HIS": ("ND1", "NE2"), "LYS": ("NZ",), "ARG": ("NE", "NH1", "NH2")}


def groups(chain, names):
    return {
        r.id[1]: [r[k].coord for k in names[r.resname] if k in r]
        for r in chain
        if r.resname in names
    }


def proximal(left, right):
    return [
        (i, j)
        for i, a in left.items()
        for j, b in right.items()
        if a and b and cdist(a, b).min() < 6.0
    ]


def net_charge(counts, ph):
    basic = {"HIS": 6.0, "LYS": 10.5, "ARG": 12.5}
    acidic = {"ASP": 3.9, "GLU": 4.1, "CYS": 8.3, "TYR": 10.1}
    positive = sum(counts[k] / (1 + 10 ** (ph - pka)) for k, pka in basic.items())
    negative = sum(counts[k] / (1 + 10 ** (pka - ph)) for k, pka in acidic.items())
    return positive - negative + 1 / (1 + 10 ** (ph - 8.0)) - 1 / (1 + 10 ** (3.1 - ph))


def pose_metrics(path, spec):
    model, target, binder = load_chains(path)
    metrics = interface(target, binder, spec)
    a, b = spec["domain_iii_core_mature_range"]
    acid = {i: x for i, x in groups(target, ACID).items() if a <= i <= b}
    his = groups(binder, {"HIS": BASE["HIS"]})
    pairs = proximal(his, acid)
    counts = Counter(r.resname for r in binder)
    # Ignore cystines when estimating ionizable free thiols.
    sulfurs = [r["SG"].coord for r in binder if r.resname == "CYS" and "SG" in r]
    if sulfurs:
        distances = cdist(sulfurs, sulfurs)
        counts["CYS"] -= int(((distances > 0) & (distances < 2.3)).any(axis=1).sum())
    q6, q74 = (net_charge(counts, ph) for ph in (6.0, 7.4))
    binder_acid = groups(binder, ACID)
    repulsive = proximal(binder_acid, acid)
    paired_b = {i for i, _ in proximal(binder_acid, groups(target, BASE))}
    paired_t = {i for i, _ in proximal(acid, groups(binder, BASE))}
    sasa = ShrakeRupley()
    sasa.compute(model, level="R")

    def buried(chain, candidates):
        bound = {i: chain[i].sasa for i in candidates}
        sasa.compute(chain, level="R")
        return sorted(i for i, v in bound.items() if chain[i].sasa - v >= 10.0)

    metrics.update(
        domain_iii_contacts_5A=[
            i for i in metrics["target_contacts_5A"] if a <= i <= b
        ],
        binder_histidines=len(his),
        his_acid_pairs_6A=pairs,
        paired_binder_histidines=len({i for i, _ in pairs}),
        binder_charge_pH6=q6,
        binder_charge_pH7p4=q74,
        binder_delta_charge=q6 - q74,
        his_only_delta_charge=len(his) * (0.5 - 1 / (1 + 10**1.4)),
        acid_acid_pairs_6A=repulsive,
        unpaired_buried_binder_acids=buried(
            binder, {i for i, _ in repulsive} - paired_b
        ),
        unpaired_buried_domain_iii_acids=buried(
            target, {j for _, j in repulsive} - paired_t
        ),
    )
    return metrics
