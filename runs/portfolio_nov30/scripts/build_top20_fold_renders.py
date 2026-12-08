#!/usr/bin/env python3
"""Render all 20 MILP-selected 0-Cys microprotein monomer 3D folds with transparent RGBA backgrounds.

Publication-grade visual principles (Nature / Science structural biology style):
1. Pure, razor-sharp 3D alpha-helical ribbons (NO lumpy translucent monomer surface and NO splinter
   sidechain clutter): smooth fancy helices with light pearl-silver inner-helix highlight
   (cartoon_highlight_color) + subtle charcoal edge contour (ray_trace_mode=1) + N/C-terminal spheres.
2. 3/4 oblique isometric camera orientation computed on the helical bundle core (widest cross-bundle
   SVD plane + diagonal tilt + 3D pitch) so 3H vs 4H bundle packing is unmistakably clear.
3. Fixed orthoscopic camera distance + uniform physical canvas (scale_meta.json) so true physical size
   progression from 96 aa down to 62 aa is faithfully preserved across all 20 designs.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pymol

pymol.finish_launching(["pymol", "-cq"])
from pymol import cmd

ROOT = Path("/root/autodl-tmp/changjiang")
PORT = ROOT / "runs/portfolio_nov30"
SLATE_TSV = PORT / "slate_proposal_20.tsv"
INP_DIR = PORT / "p1_md_openmm/inputs"
OUT_DIR = PORT / "pymol_renders/top20_folds"

RAY = 760
FIXED_DIST = 144.0
FOV = 24.0

FAM_PALETTE = {
    "PXDesign": "#2563A6",
    "Surface redesign": "#C57B2A",
    "BindCraft": "#6E4C94",
    "Mosaic-Boltz2": "#0F8B6D",
    "Mosaic-Protenix": "#3B72B0",
    "RFdiffusion3": "#B64336",
}
LEAD_C1_COLOR = "#0F4D92"


def hex_rgb(value: str) -> list[float]:
    text = value.strip().lstrip("#")
    return [int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]


def map_family(route: str) -> str:
    low = str(route).lower()
    if "rfd" in low:
        return "RFdiffusion3"
    if str(route).startswith("PXDesign"):
        return "PXDesign"
    if low.startswith("bindcraft"):
        return "BindCraft"
    if str(route).startswith("Mosaic-Boltz"):
        return "Mosaic-Boltz2"
    if str(route).startswith("Mosaic-Protenix"):
        return "Mosaic-Protenix"
    return "Surface redesign"


def norm(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    length = float(np.linalg.norm(vec))
    if length < 1e-8:
        raise RuntimeError("Zero-length axis")
    return vec / length


def rot_axis(vec: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
    th = np.deg2rad(deg)
    k = norm(axis)
    return (
        vec * np.cos(th)
        + np.cross(k, vec) * np.sin(th)
        + k * float(np.dot(k, vec)) * (1.0 - np.cos(th))
    )


def orient_monomer_isometric(binder_sel: str, iface_center: np.ndarray | None) -> None:
    ca_atoms = cmd.get_model(f"({binder_sel}) and name CA").atom
    all_coords = np.asarray([a.coord for a in ca_atoms], dtype=float)
    ss_flags = [str(getattr(a, "ss", "")) for a in ca_atoms]

    # Collect contiguous alpha-helical segments (len >= 5) to find the true longitudinal helix-bundle axis
    hel_segs: list[np.ndarray] = []
    cur: list[list[float]] = []
    for coord, ss in zip(all_coords, ss_flags):
        if ss == "H":
            cur.append(coord.tolist())
        else:
            if len(cur) >= 5:
                hel_segs.append(np.asarray(cur, dtype=float))
            cur = []
    if len(cur) >= 5:
        hel_segs.append(np.asarray(cur, dtype=float))

    if hel_segs:
        core_coords = np.vstack(hel_segs)
        core_center = core_coords.mean(axis=0)
        # Weight each helix axis vector by segment length and align antiparallel signs to longest helix
        seg_vecs = []
        for seg in hel_segs:
            _, _, vt_s = np.linalg.svd(seg - seg.mean(axis=0), full_matrices=False)
            v = norm(vt_s[0]) * float(len(seg))
            seg_vecs.append(v)
        ref_v = norm(seg_vecs[int(np.argmax([np.linalg.norm(v) for v in seg_vecs]))])
        aligned_vecs = [v if float(np.dot(v, ref_v)) >= 0.0 else -v for v in seg_vecs]
        ax0 = norm(np.sum(aligned_vecs, axis=0))
    else:
        core_coords = all_coords
        core_center = core_coords.mean(axis=0)
        _, _, vt0 = np.linalg.svd(core_coords - core_center, full_matrices=False)
        ax0 = norm(vt0[0])

    if float(np.dot(all_coords[0] - all_coords[-1], ax0)) > 0.0:
        ax0 = -ax0

    # Project helical core orthogonal to ax0 so ax1 always captures the widest cross-helix spread
    centered_core = core_coords - core_center
    ortho_core = centered_core - np.outer(centered_core @ ax0, ax0)
    _, _, vt_ortho = np.linalg.svd(ortho_core, full_matrices=False)
    ax1 = norm(vt_ortho[0] - ax0 * float(np.dot(vt_ortho[0], ax0)))
    ax2 = norm(np.cross(ax1, ax0))

    if iface_center is not None and float(np.dot(iface_center - core_center, ax2)) < 0.0:
        ax1 = -ax1
        ax2 = -ax2

    # Choose yaw around ax0: default 14 deg; if an unstructured terminal tail sticks out laterally (> 44 A span),
    # foreshorten the tail along depth while preserving cross-helix spread
    raw_lat = float(np.ptp((all_coords - core_center) @ ax1))
    yaw_deg = 14.0
    if raw_lat > 44.0:
        best_score = 1e9
        for cand_yaw in range(-75, 80, 5):
            a1_c = norm(rot_axis(ax1, ax0, float(cand_yaw)))
            full_sp = float(np.ptp((all_coords - core_center) @ a1_c))
            core_sp = float(np.ptp((core_coords - core_center) @ a1_c))
            score = full_sp - 0.55 * core_sp
            if score < best_score:
                best_score = score
                yaw_deg = float(cand_yaw)
    ax1_y = norm(rot_axis(ax1, ax0, yaw_deg))
    ax2_y = norm(np.cross(ax1_y, ax0))
    up_t = norm(rot_axis(ax0, ax2_y, -32.0))
    right_t = norm(rot_axis(ax1_y, ax2_y, -32.0))
    up_f = norm(rot_axis(up_t, right_t, 22.0))
    toward_f = norm(rot_axis(ax2_y, right_t, 22.0))
    right_f = norm(np.cross(up_f, toward_f))

    # Exact screen-plane bounding-box center so full chain (including tails) never touches viewport edges
    rel = all_coords - core_center
    px = rel @ right_f
    py = rel @ up_f
    center = (
        core_center
        + 0.5 * float(px.min() + px.max()) * right_f
        + 0.5 * float(py.min() + py.max()) * up_f
    )

    matrix = np.column_stack([right_f, up_f, toward_f])
    view = list(cmd.get_view())
    view[0:9] = matrix.flatten().tolist()
    view[9:12] = [0.0, 0.0, -FIXED_DIST]
    view[12:15] = [float(center[0]), float(center[1]), float(center[2])]
    view[15] = FIXED_DIST - 58.0
    view[16] = FIXED_DIST + 58.0
    view[17] = 0.0
    cmd.set_view(view)

def setup_monomer_style() -> None:
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("opaque_background", 0)
    cmd.set("ray_trace_mode", 1)
    cmd.set("ray_trace_gain", 0.022)
    cmd.set("ray_trace_disco_factor", 0.0)
    cmd.set("ray_trace_color", "grey20")
    cmd.set("ambient_occlusion_mode", 1)
    cmd.set("ambient_occlusion_scale", 13)
    cmd.set("ambient_occlusion_smooth", 10)
    cmd.set("light_count", 4)
    cmd.set("ambient", 0.46)
    cmd.set("direct", 0.54)
    cmd.set("reflect", 0.30)
    cmd.set("spec_reflect", 0.15)
    cmd.set("spec_power", 75)
    cmd.set("shininess", 18)
    cmd.set("ray_shadows", 0)
    cmd.set("depth_cue", 0)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("field_of_view", FOV)
    cmd.set("two_sided_lighting", 1)
    cmd.set("sphere_quality", 3)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_flat_sheets", 1)
    cmd.set("cartoon_oval_length", 1.40)
    cmd.set("cartoon_oval_width", 0.35)
    cmd.set("cartoon_loop_radius", 0.25)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_gap_cutoff", 5.0)


def render_monomer(cid: int, did: str, fam: str) -> Path:
    pdb_path = INP_DIR / f"{did}.pdb"
    if not pdb_path.is_file():
        raise FileNotFoundError(f"Missing PDB: {pdb_path}")

    cmd.reinitialize()
    setup_monomer_style()
    cmd.load(str(pdb_path), "mol")
    cmd.remove("solvent or hydro")
    cmd.dss("mol and chain B")

    iface_sel = "mol and chain B and name CA within 7.5 of (mol and chain A)"
    iface_center = None
    if cmd.count_atoms(iface_sel) >= 3:
        iface_center = np.asarray(cmd.get_coords(iface_sel), dtype=float).mean(axis=0)

    col_hex = LEAD_C1_COLOR if cid == 1 else FAM_PALETTE[fam]
    cmd.set_color(f"col_c{cid}", hex_rgb(col_hex))
    cmd.set_color("inner_hi", [0.92, 0.94, 0.97])

    cmd.hide("everything", "mol")
    binder = "mol and chain B and polymer"
    cmd.show("cartoon", binder)
    cmd.color(f"col_c{cid}", binder)
    cmd.set("cartoon_highlight_color", "inner_hi", "mol")

    # Subtle N- and C-terminal CA spheres
    ca_atoms = cmd.get_model(f"{binder} and name CA").atom
    if ca_atoms:
        cmd.show("spheres", f"{binder} and resi {ca_atoms[0].resi}+{ca_atoms[-1].resi} and name CA")
        cmd.set("sphere_scale", 0.38)

    cmd.remove("mol and not chain B")
    cmd.viewport(RAY, RAY)
    orient_monomer_isometric("mol and chain B", iface_center)

    out_path = OUT_DIR / f"C{cid}.png"
    cmd.png(str(out_path), RAY, RAY, 300, ray=1)
    print(f"  RAYED MONOMER C{cid:<3d} ({fam:<16s})", flush=True)
    return out_path


def crop_uniform_scale(out_dir: Path) -> None:
    """Place all 20 monomer PNGs on a shared physical-scale RGBA canvas so true size differences hold."""
    crop_code = r"""
import json, pathlib, numpy as np
from PIL import Image

out_dir = pathlib.Path(%r)
thresh, pad = 10, 8

monomer_files = sorted(
    [p for p in out_dir.glob("C*.png") if p.stem[1:].isdigit()],
    key=lambda x: int(x.stem[1:]),
)
bboxes = {}
max_h, max_w = 0, 0
for p in monomer_files:
    arr = np.asarray(Image.open(p).convert("RGBA"))
    mask = arr[:, :, 3] > thresh
    if not bool(mask.any()):
        raise RuntimeError(f"{p.name}: empty alpha")
    rs = np.flatnonzero(mask.any(axis=1))
    cs = np.flatnonzero(mask.any(axis=0))
    if rs[0] <= 2 or rs[-1] >= arr.shape[0] - 3 or cs[0] <= 2 or cs[-1] >= arr.shape[1] - 3:
        raise RuntimeError(f"Edge clipping on {p.name}: r=({rs[0]},{rs[-1]}) c=({cs[0]},{cs[-1]})")
    h = int(rs[-1] - rs[0] + 1)
    w = int(cs[-1] - cs[0] + 1)
    bboxes[p.name] = (int(rs[0]), int(rs[-1]) + 1, int(cs[0]), int(cs[-1]) + 1, h, w)
    max_h = max(max_h, h)
    max_w = max(max_w, w)

can_h = max_h + 2 * pad
can_w = max_w + 2 * pad
meta = {"canvas_w": can_w, "canvas_h": can_h, "items": {}}
for p in monomer_files:
    arr = np.asarray(Image.open(p).convert("RGBA"))
    r0, r1, c0, c1, h, w = bboxes[p.name]
    crop = arr[r0:r1, c0:c1]
    can = np.zeros((can_h, can_w, 4), dtype=np.uint8)
    y0 = (can_h - h) // 2
    x0 = (can_w - w) // 2
    can[y0 : y0 + h, x0 : x0 + w] = crop
    Image.fromarray(can).save(p)
    meta["items"][p.stem] = {"w": w, "h": h}
    print(f"  UNIFORM-SCALED {p.name:<9s} bbox={w:3d}x{h:3d} inside {can_w}x{can_h}")

ens_old = out_dir / "top20_ensemble_il7ra.png"
if ens_old.is_file():
    ens_old.unlink()

(out_dir / "scale_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
""" % str(out_dir)
    subprocess.run(["/root/miniconda3/bin/python", "-c", crop_code], check=True)


def assert_clean_source() -> None:
    src = Path(__file__).read_text(encoding="utf-8")
    for ch in src:
        if "\u4e00" <= ch <= "\u9fff":
            raise RuntimeError("CJK found in script")


def main() -> None:
    assert_clean_source()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with SLATE_TSV.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if len(rows) != 20:
        raise RuntimeError(f"Expected 20 rows in slate_proposal_20.tsv, got {len(rows)}")
    for r in rows:
        cid = int(r["cluster_raw"])
        did = str(r["design_id"])
        fam = map_family(str(r["route"]))
        render_monomer(cid, did, fam)
    crop_uniform_scale(OUT_DIR)
    print(f"WROTE ALL 20 UNIFORM-SCALE 3D RIBBONS TO {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
