#!/usr/bin/env python
"""Transparent-background 3D minibinder thumbnail library.

Each icon is the binder chain only: glossy cartoon helices inside a
separate, soft molecular surface (transparency 0.62). Receptor atoms are
never drawn, so the surface cannot fuse with IL-7Rα.

Ray settings follow the studio house style (ray_trace_mode 0, ambient
occlusion, four lights, orthoscopic, surface_quality 2) with a transparent
background (ray_opaque_background 0). transparency_mode 1 keeps a usable
alpha channel on the translucent surface. The canvas is cropped to pixels
with alpha > 10 and padded by 10 transparent pixels.
"""

from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

import pymol

pymol.finish_launching(["pymol", "-cq"])
from pymol import cmd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import f4p_style

ROOT = Path("/root/autodl-tmp/changjiang")
INP = ROOT / "runs/portfolio_nov30/p1_md_openmm/inputs"
OUT = ROOT / "runs/portfolio_nov30/pymol_renders/thumbs"

RAY = 600


def hex_rgb(value: str) -> list[float]:
    text = value.strip().lstrip("#")
    return [int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]


JOBS = [
    {
        "name": "C1",
        "path": INP / "boltz2_core_L96_b011_r0__mpnn_surf_6.pdb",
        "chain": "B",
        "cartoon": "#0F4D92",
        "surface": "#0F4D92",
        "spheres": [("1+3+30+31+34+38+46+56+57+75", "#00A087")],
    },
    {
        "name": "C2",
        "path": INP / "boltz2_core_L80_b002_r0__ng_14.pdb",
        "chain": "B",
        "cartoon": "#3775BA",
        "surface": "#3775BA",
        "spheres": [("12", "#E69F00")],
    },
    {
        "name": "C6",
        "path": INP / "il7ra_wide_L80_rank_1__mpnn_surf_4.pdb",
        "chain": "B",
        "cartoon": "#00A087",
        "surface": "#00A087",
        "spheres": [],
    },
    {
        "name": "C16",
        "path": INP / "t3c016__r2step_2.pdb",
        "chain": "B",
        "cartoon": "#2E8B57",
        "surface": "#2E8B57",
        "spheres": [],
    },
    {
        "name": "C24",
        "path": INP / "il7ra_core_l92_s505898_mpnn7__hot_3.pdb",
        "chain": "B",
        "cartoon": "#D9822B",
        "surface": "#D9822B",
        "spheres": [("69", "#E69F00")],
    },
    {
        "name": "C26",
        "path": INP / "il7ra_core_l75_s417577_mpnn1.pdb",
        "chain": "B",
        "cartoon": "#D9822B",
        "surface": "#D9822B",
        "spheres": [],
    },
    {
        "name": "C42",
        "path": INP / "il7ra_wide_L92_rank_1.pdb",
        "chain": "B",
        "cartoon": "#4DBBD5",
        "surface": "#4DBBD5",
        "spheres": [],
    },
    {
        "name": "C47",
        "path": INP / "il7ra_core_L90_rank_5__mpnn_surf_8.pdb",
        "chain": "B",
        "cartoon": "#00A087",
        "surface": "#00A087",
        "spheres": [],
    },
    {
        "name": "C105",
        "path": INP / "protenix_core_L72_b011_r0.pdb",
        "chain": "B",
        "cartoon": "#6C5B7B",
        "surface": "#6C5B7B",
        "spheres": [],
    },
    {
        "name": "C145",
        "path": INP / "boltz2_wide_L86_b003_r0.pdb",
        "chain": "B",
        "cartoon": "#3775BA",
        "surface": "#3775BA",
        "spheres": [],
    },
    {
        "name": "r11c088",
        "path": ROOT / "runs/esmfold2_surface26r11/esmfold2/structures/r11c088__mpnn_surf_8.cif",
        "chain": None,
        "length": 68,
        "cartoon": "#4D4D4D",
        "surface": "#767676",
        "spheres": [("2+8+9+11+15+19+23+25+39+46+47+62+65+66", "#E64B35")],
    },
    {
        "name": "r2c006",
        "path": ROOT / "runs/esmfold2_surface26r2/esmfold2/structures/r2c006__mpnn_surf_3.cif",
        "chain": None,
        "length": 80,
        "cartoon": "#4D4D4D",
        "surface": "#767676",
        "spheres": [("2+3+9+10+13+43+44+51+53+59+73+77+78+80", "#E64B35")],
    },
]


def chain_lengths(obj: str) -> dict[str, int]:
    space = {"out": []}
    cmd.iterate(f"{obj} and name CA", "out.append(chain)", space=space)
    return dict(Counter(space["out"]))


def resolve_chain(obj: str, job: dict) -> str:
    lengths = chain_lengths(obj)
    if job.get("length"):
        matches = [chain for chain, count in lengths.items() if count == int(job["length"])]
        if len(matches) != 1:
            raise RuntimeError(f"{job['name']}: expected one {job['length']}-aa chain, found {lengths}")
        return matches[0]
    chain = str(job["chain"])
    if chain not in lengths or lengths[chain] < 20:
        raise RuntimeError(f"{job['name']}: chain {chain} missing in {lengths}")
    return chain


def norm(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    length = float(np.linalg.norm(vec))
    if length < 1e-8:
        raise RuntimeError("Zero-length camera axis")
    return vec / length


def set_camera(right: np.ndarray, up: np.ndarray, origin: np.ndarray) -> None:
    """Screen-right and screen-up, stored as PyMOL's column-major view."""
    right = norm(right)
    up = np.asarray(up, dtype=float)
    up = up - right * float(np.dot(up, right))
    up = norm(up)
    toward = np.cross(right, up)
    matrix = np.column_stack([right, up, toward])
    view = list(cmd.get_view())
    view[0:9] = matrix.flatten().tolist()
    view[9:12] = [0.0, 0.0, -70.0]
    view[12:15] = [float(origin[0]), float(origin[1]), float(origin[2])]
    cmd.set_view(view)


def expand_clip(near: float = 40.0, far: float = 40.0) -> None:
    view = list(cmd.get_view())
    view[15] = float(view[15]) - near
    view[16] = float(view[16]) + far
    cmd.set_view(view)


def orient_binder(selection: str, site_selection: str) -> None:
    coords = np.asarray(cmd.get_coords(f"({selection}) and name CA"), dtype=float)
    center = coords.mean(axis=0)
    _, _, vt = np.linalg.svd(coords - center, full_matrices=False)
    up = norm(vt[0])
    if float(up[1]) < 0.0:
        up = -up
    right = vt[1] - up * float(np.dot(vt[1], up))
    right = norm(right)
    toward = np.cross(right, up)
    if site_selection and cmd.count_atoms(site_selection) > 0:
        sites = np.asarray(cmd.get_coords(site_selection), dtype=float).mean(axis=0)
        if float(np.dot(sites - center, toward)) < 0.0:
            right = -right
    set_camera(right, up, center)


def studio_transparent() -> None:
    f4p_style.apply_studio_pymol_style(cmd, surface_transparency=0.62)
    cmd.set("ray_opaque_background", 0)
    cmd.set("opaque_background", 0)
    cmd.set("ray_trace_mode", 0)
    cmd.set("transparency_mode", 1)
    cmd.set("two_sided_lighting", 1)
    cmd.set("surface_mode", 0)
    cmd.set("solvent_radius", 1.4)
    cmd.set("cartoon_gap_cutoff", 5.0)
    cmd.set("label_size", 0)
    cmd.bg_color("white")


def crop_alpha(path: Path, thresh: int = 10, pad: int = 10) -> None:
    image = Image.open(path).convert("RGBA")
    arr = np.asarray(image)
    mask = arr[:, :, 3] > thresh
    if not bool(mask.any()):
        image.close()
        raise RuntimeError(f"{path.name}: alpha mask is empty")
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    top, bottom = int(rows[0]), int(rows[-1])
    left, right = int(cols[0]), int(cols[-1])
    cropped = arr[top : bottom + 1, left : right + 1]
    height, width = cropped.shape[:2]
    canvas = np.zeros((height + 2 * pad, width + 2 * pad, 4), dtype=np.uint8)
    canvas[pad : pad + height, pad : pad + width] = cropped
    Image.fromarray(canvas, mode="RGBA").save(path)
    image.close()


def assert_thumb(path: Path) -> None:
    arr = np.asarray(Image.open(path).convert("RGBA"))
    alpha = arr[:, :, 3]
    if alpha.shape[0] <= 24 or alpha.shape[1] <= 24:
        raise RuntimeError(f"{path.name}: cropped canvas is too small {alpha.shape}")
    if int(alpha[:10].max()) != 0 or int(alpha[-10:].max()) != 0:
        raise RuntimeError(f"{path.name}: vertical pad is not transparent")
    if int(alpha[:, :10].max()) != 0 or int(alpha[:, -10:].max()) != 0:
        raise RuntimeError(f"{path.name}: horizontal pad is not transparent")
    core = alpha[10:-10, 10:-10]
    if int(core.max()) < 200:
        raise RuntimeError(f"{path.name}: cartoon alpha is faint (max {int(core.max())})")
    translucent = float(((core > 15) & (core < 230)).mean())
    if translucent < 0.008:
        raise RuntimeError(f"{path.name}: translucent surface alpha is missing ({translucent:.4f})")
    rgb = arr[:, :, :3]
    colored = rgb[alpha > 200]
    if colored.size == 0 or int(colored.max()) < 20:
        raise RuntimeError(f"{path.name}: RGBA bounding box has no opaque color")
    print(
        f"  ok {path.name} {arr.shape[1]}x{arr.shape[0]} "
        f"alpha {int(alpha.min())}-{int(alpha.max())} translucent {translucent:.3f}",
        flush=True,
    )


def render_job(job: dict) -> None:
    print(f"Thumbnail {job['name']}", flush=True)
    cmd.reinitialize()
    studio_transparent()
    cmd.load(str(job["path"]), "mol")
    cmd.remove("solvent")
    cmd.remove("hydro")
    chain = resolve_chain("mol", job)
    binder = f"mol and chain {chain} and polymer"
    if cmd.count_atoms(f"{binder} and name CA") < 20:
        raise RuntimeError(f"{job['name']}: binder chain {chain} is empty")
    # Drop the receptor and any other chain before the surface is built.
    cmd.remove(f"mol and not chain {chain}")

    cmd.create("bnd_surf", binder)
    cmd.hide("everything", "mol")
    cmd.hide("everything", "bnd_surf")
    cmd.show("cartoon", binder)
    cmd.show("surface", "bnd_surf")
    cmd.set_color("thumb_cartoon", hex_rgb(job["cartoon"]))
    cmd.set_color("thumb_surface", hex_rgb(job["surface"]))
    cmd.color("thumb_cartoon", "mol")
    cmd.color("thumb_surface", "bnd_surf")
    cmd.set("transparency", 0.62, "bnd_surf")
    cmd.set("cartoon_transparency", 0.0, "mol")
    cmd.set("surface_color", "thumb_surface", "bnd_surf")

    site_selection = ""
    for resi, color in job["spheres"]:
        sel = f"mol and chain {chain} and resi {resi} and name CA"
        present = cmd.count_atoms(sel)
        requested = len(str(resi).split("+"))
        if present != requested:
            raise RuntimeError(f"{job['name']}: sphere sites {resi} resolved {present} of {requested}")
        cmd.show("spheres", sel)
        cmd.set_color("thumb_site", hex_rgb(color))
        cmd.color("thumb_site", sel)
        cmd.set("sphere_scale", 1.05, sel)
        cmd.set("sphere_transparency", 0.0, sel)
        site_selection = sel if not site_selection else f"({site_selection}) or ({sel})"

    cmd.viewport(RAY, RAY)
    orient_binder(binder, site_selection)
    cmd.zoom("mol or bnd_surf", buffer=4.2)
    expand_clip()
    destination = OUT / f"{job['name']}.png"
    cmd.png(str(destination), RAY, RAY, 300, ray=1)
    crop_alpha(destination)
    assert_thumb(destination)


def assert_english_source() -> None:
    source = Path(__file__).read_text(encoding="utf-8")
    for char in source:
        if "\u4e00" <= char <= "\u9fff":
            raise RuntimeError("Chinese character found in the thumbnail script")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="Comma-separated thumbnail names")
    args = parser.parse_args()
    assert_english_source()
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = {item.strip() for item in args.only.split(",") if item.strip()}
    jobs = [job for job in JOBS if not wanted or job["name"] in wanted]
    if wanted and len(jobs) != len(wanted):
        found = {job["name"] for job in jobs}
        raise SystemExit(f"Unknown thumbnail names: {sorted(wanted - found)}")
    for job in jobs:
        if not Path(job["path"]).is_file():
            raise SystemExit(f"Missing structure: {job['path']}")
        render_job(job)
    print(f"Wrote {len(jobs)} thumbnails to {OUT}", flush=True)


if __name__ == "__main__":
    main()
