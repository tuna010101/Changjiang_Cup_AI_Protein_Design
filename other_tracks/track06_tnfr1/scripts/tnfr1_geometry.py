"""Evaluate a full-length TNFR1 pose against its ligand footprints and CRDs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "receptor_prep"))
from geometry import interface, load_chains


def pose_metrics(path, spec):
    _, target, binder = load_chains(path)
    metrics = interface(target, binder, spec)
    for i, (start, end) in enumerate(spec["crd_mature_ranges"], 1):
        metrics[f"crd{i}_contacts_5A"] = [
            p for p in metrics["target_contacts_5A"] if start <= p <= end
        ]
    return metrics
