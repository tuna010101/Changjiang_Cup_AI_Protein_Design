#!/usr/bin/env python3
"""Render all 20 MILP-selected 0-Cys microprotein monomer 3D folds with transparent RGBA backgrounds.

Saves clean, receptor-free folded monomer thumbnails (cartoon helices + subtle translucent surface)
into runs/portfolio_nov30/pymol_renders/top20_folds/C<cluster_raw>.png without altering thumbs/.
"""

from __future__ import annotations

import csv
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

RAY = 620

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
        raise RuntimeError("Zero-length camera axis")
    return vec / length


def rot_axis(vec: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
    th = np.deg2rad(deg)
    k = norm(axis)
    return (
        vec * np.cos(th)
        + np.cross(k, vec) * np.sin(th)
        + k * float(np.dot(k, vec)) * (1.0 - np.cos(th))
    )


def orient_binder_3d(binder_sel: str, iface_center: np.ndarray | None) -> None:
    coords = np.asarray(cmd.get_coords(f"({binder_sel}) and name CA"), dtype=float)
    center = coords.mean(axis=0)
    centered = coords - center
    _, _, vt = np.linalg.svd(centered, full_matrices=False)

    up = norm(vt[0])
    if float(np.dot(coords[0] - coords[-1], up)) > 0.0:
        up = -up

    right = norm(vt[1] - up * float(np.dot(vt[1], up)))
    toward = norm(np.cross(right, up))

    if iface_center is not None:
        if float(np.dot(iface_center - center, toward)) < 0.0:
            right = -right
            toward = -toward

    right = norm(rot_axis(right, up, 18.0))
    toward = norm(np.cross(right, up))

    matrix = np.column_stack([right, up, toward])
    view = list(cmd.get_view())
    view[0:9] = matrix.flatten().tolist()
    view[9:12] = [0.0, 0.0, -72.0]
    view[12:15] = [float(center[0]), float(center[1]), float(center[2])]
    cmd.set_view(view)


def expand_clip(near: float = 45.0, far: float = 45.0) -> None:
    view = list(cmd.get_view())
    view[15] = float(view[15]) - near
    view[16] = float(view[16]) + far
    cmd.set_view(view)


def studio_transparent() -> None:
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 0)
    cmd.set("opaque_background", 0)
    cmd.set("ray_trace_mode", 0)
    cmd.set("ambient_occlusion_mode", 1)
    cmd.set("ambient_occlusion_scale", 12)
    cmd.set("ambient_occlusion_smooth", 10)
    cmd.set("light_count", 4)
    cmd.set("ambient", 0.42)
    cmd.set("direct", 0.55)
    cmd.set("reflect", 0.35)
    cmd.set("spec_reflect", 0.18)
    cmd.set("spec_power", 80)
    cmd.set("shininess", 18)
    cmd.set("ray_shadows", 0)
    cmd.set("depth_cue", 0)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)
    cmd.set("surface_quality", 2)
    cmd.set("sphere_quality", 3)
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_flat_sheets", 1)
    cmd.set("cartoon_oval_length", 1.24)
    cmd.set("cartoon_oval_width", 0.28)
    cmd.set("cartoon_loop_radius", 0.23)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("transparency_mode", 1)
    cmd.set("two_sided_lighting", 1)
    cmd.set("surface_mode", 0)
    cmd.set("solvent_radius", 1.4)
    cmd.set("cartoon_gap_cutoff", 5.0)
    cmd.set("label_size", 0)
    cmd.set("transparency", 0.66)


def render_one(cid: int, did: str, fam: str) -> Path:
    pdb_path = INP_DIR / f"{did}.pdb"
    if not pdb_path.is_file():
        raise FileNotFoundError(f"Missing PDB: {pdb_path}")

    cmd.reinitialize()
    studio_transparent()
    cmd.load(str(pdb_path), "mol")
    cmd.remove("solvent")
    cmd.remove("hydro")
    cmd.dss("mol and chain B")

    iface_sel = "mol and chain B and name CA within 7.5 of (mol and chain A)"
    iface_center = None
    if cmd.count_atoms(iface_sel) >= 3:
        iface_center = np.asarray(cmd.get_coords(iface_sel), dtype=float).mean(axis=0)

    cmd.remove("mol and not chain B")
    binder = "mol and chain B and polymer"
    if cmd.count_atoms(f"{binder} and name CA") < 40:
        raise RuntimeError(f"C{cid}: chain B too short")

    col_hex = LEAD_C1_COLOR if cid == 1 else FAM_PALETTE[fam]
    cmd.create("bnd_surf", binder)
    cmd.hide("everything", "mol")
    cmd.hide("everything", "bnd_surf")
    cmd.show("cartoon", binder)
    cmd.show("surface", "bnd_surf")
    cmd.set_color(f"col_c{cid}", hex_rgb(col_hex))
    cmd.color(f"col_c{cid}", "mol")
    cmd.color(f"col_c{cid}", "bnd_surf")
    cmd.set("transparency", 0.66, "bnd_surf")
    cmd.set("cartoon_transparency", 0.0, "mol")
    cmd.set("surface_color", f"col_c{cid}", "bnd_surf")

    cmd.viewport(RAY, RAY)
    orient_binder_3d(binder, iface_center)
    cmd.zoom("mol or bnd_surf", buffer=3.8)
    expand_clip()

    out_path = OUT_DIR / f"C{cid}.png"
    cmd.png(str(out_path), RAY, RAY, 300, ray=1)
    print(f"  RAYED C{cid:<3d} ({fam:<16s})", flush=True)
    return out_path


def crop_all_with_pil(out_dir: Path) -> None:
    crop_code = r"""
import pathlib, numpy as np
from PIL import Image
out_dir = pathlib.Path(%r)
pad, thresh = 10, 10
for p in sorted(out_dir.glob("C*.png"), key=lambda x: int(x.stem[1:])):
    im = Image.open(p).convert("RGBA")
    arr = np.asarray(im)
    mask = arr[:, :, 3] > thresh
    if not bool(mask.any()):
        raise RuntimeError(f"{p.name}: empty alpha")
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    crop = arr[int(rows[0]):int(rows[-1])+1, int(cols[0]):int(cols[-1])+1]
    h, w = crop.shape[:2]
    can = np.zeros((h + 2*pad, w + 2*pad, 4), dtype=np.uint8)
    can[pad:pad+h, pad:pad+w] = crop
    Image.fromarray(can).save(p)
    im.close()
    print(f"  CROPPED {p.name:<9s} -> {w+2*pad}x{h+2*pad}")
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
        render_one(cid, did, fam)
    crop_all_with_pil(OUT_DIR)
    print(f"WROTE ALL 20 TRANSPARENT 3D FOLDS TO {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
