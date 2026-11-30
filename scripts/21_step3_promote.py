#!/usr/bin/env python3
"""Promotion rule for step3 only. Does not drop sequences from scoring.

ESMFold2 ipSAE max >= parent is the initial screen. A screened child is
promoted only when ESMFold, Protenix and Boltz-2 ipSAE min are all present
for both parent and child, and none falls by more than DROP_MARGIN.
Differences inside +/- DROP_MARGIN count as flat. DROP_MARGIN is the
campaign margin 0.02 already used to call a drop clear. It is not a noise
band measured from replicate predictions. Chai-1 ipTM is recorded the same
way when both sides have it, and a missing Chai score does not itself block
promotion. This script does not write sequences.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

DROP_MARGIN = 0.02
MODELS = ("esmfold2", "protenix", "boltz2")


def _load(path: Path) -> dict[str, dict]:
    with path.open() as handle:
        return {row["design_id"]: row for row in csv.DictReader(handle)}


def _min_pair(row: dict, model: str):
    left = row.get(f"{model}_ipsae_b2t", "")
    right = row.get(f"{model}_ipsae_t2b", "")
    if left == "" or right == "":
        return None
    return min(float(left), float(right))


def _max_esm(row: dict):
    value = row.get("esmfold2_ipsae_max", "")
    if value == "":
        return None
    return float(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child_map", required=True)
    parser.add_argument("--child_esm", required=True)
    parser.add_argument("--child_orth", required=True)
    parser.add_argument("--child_chai", required=True)
    parser.add_argument("--parent_esm", required=True)
    parser.add_argument("--parent_orth", required=True)
    parser.add_argument("--parent_chai", required=True)
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    children = list(csv.DictReader(open(args.child_map)))
    esm = _load(Path(args.child_esm))
    orth = _load(Path(args.child_orth))
    chai = _load(Path(args.child_chai))
    parent_esm = _load(Path(args.parent_esm))
    parent_orth = _load(Path(args.parent_orth))
    parent_chai = _load(Path(args.parent_chai))
    fields = [
        "design_id", "parent_id", "screen_esm_max", "delta_esm_min", "delta_ptx_min",
        "delta_btz_min", "delta_chai_iptm", "promote", "reason",
    ]
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for child in children:
            design_id = child["design_id"]
            parent_id = child["parent_id"]
            child_row = dict(esm.get(design_id, {}))
            child_row.update(orth.get(design_id, {}))
            parent_row = dict(parent_esm.get(parent_id, {}))
            parent_row.update(parent_orth.get(parent_id, {}))
            child_max = _max_esm(child_row)
            parent_max = _max_esm(parent_row)
            reason = []
            screen = child_max is not None and parent_max is not None and child_max + 1e-9 >= parent_max
            if not screen:
                reason.append("esmfold_max_below_parent" if child_max is not None else "missing_esmfold_max")
            deltas = {}
            blocked = False
            for model, key in (("esmfold2", "delta_esm_min"), ("protenix", "delta_ptx_min"), ("boltz2", "delta_btz_min")):
                child_min = _min_pair(child_row, model)
                parent_min = _min_pair(parent_row, model)
                if child_min is None or parent_min is None:
                    deltas[key] = ""
                    blocked = True
                    reason.append(f"missing_{model}_min")
                    continue
                delta = child_min - parent_min
                deltas[key] = f"{delta:.4f}"
                if delta < -DROP_MARGIN:
                    blocked = True
                    reason.append(f"{model}_min_drop")
            chai_delta = ""
            child_chai = chai.get(design_id, {}).get("chai1_iptm", "")
            parent_chai_value = parent_chai.get(parent_id, {}).get("chai1_iptm", "")
            if child_chai != "" and parent_chai_value != "":
                chai_delta_value = float(child_chai) - float(parent_chai_value)
                chai_delta = f"{chai_delta_value:.4f}"
                if chai_delta_value < -DROP_MARGIN:
                    blocked = True
                    reason.append("chai_iptm_drop")
            else:
                reason.append("chai_not_compared")
            promote = screen and not blocked
            writer.writerow(
                {
                    "design_id": design_id,
                    "parent_id": parent_id,
                    "screen_esm_max": "pass" if screen else "fail",
                    "delta_chai_iptm": chai_delta,
                    "promote": "yes" if promote else "no",
                    "reason": ",".join(reason),
                    **deltas,
                }
            )
    print(f"WROTE {out}", flush=True)


if __name__ == "__main__":
    main()
