#!/usr/bin/env python
"""Predicted C1-IL-7Ra atomic binding figure.

Panel A is the full predicted complex. Panels B and C are pocket
close-ups (polar anchor, hotspot core) with gallery glass surfaces.
The 9XEA membrane view and the C42 interface move to the supplement.
Labels are English. There is no footer.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import struct
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
from PIL import Image

pymol = None
cmd = None


def _ensure_pymol() -> None:
    global pymol, cmd
    if cmd is None:
        import pymol as _pymol
        _pymol.finish_launching(["pymol", "-cq"])
        from pymol import cmd as _cmd
        pymol = _pymol
        cmd = _cmd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import f4p_style

ROOT = Path("/root/autodl-tmp/changjiang")
PORT = ROOT / "runs/portfolio_nov30"
INP = PORT / "p1_md_openmm/inputs"
PDB = PORT / "multi_pdb_panel/pdbs"
REND = PORT / "pymol_renders"
FIG_DIR = ROOT / "docs/figures"
SUPP_DIR = FIG_DIR / "supplementary"
FUNNEL = PORT / "funnel_report.tsv"
MD_SUMMARY = PORT / "p1_md_openmm/md_summary.csv"

C1_PDB = INP / "boltz2_core_L96_b011_r0__mpnn_surf_6.pdb"
C42_PDB = INP / "il7ra_wide_L92_rank_1.pdb"
CRYSTAL = PDB / "3DI3.pdb"
MEMBRANE_PDB = PORT / "exp_9xea_tmd/9xea_tmd_hero_model.pdb"
MEMBRANE_JSON = PORT / "exp_9xea_tmd/9xea_tmd_hero_model.json"
FOLD_TSV = PORT / "exp_9xea_tmd/9xea_folding_summary.tsv"

FINAL_PNG = FIG_DIR / "main_fig2_hero_atomic_binding.png"
FINAL_PDF = FIG_DIR / "main_fig2_hero_atomic_binding.pdf"
SUPP_PNG = SUPP_DIR / "supp_fig5_9xea_and_c42.png"
SUPP_PDF = SUPP_DIR / "supp_fig5_9xea_and_c42.pdf"

FIG_W, FIG_H = 12.6, 19.2
SUPP_W, SUPP_H = 14.2, 7.6
WIDTH_RATIOS = (0.34, 0.66)
POCKET_FOV_A = 20.0

LATO = "/usr/share/fonts/truetype/lato/Lato-Regular.ttf"
LATO_B = "/usr/share/fonts/truetype/lato/Lato-Bold.ttf"

INK = "#1C1C1C"
MUTED = "#4A5562"
HAIR = "#64748B"
DASH = "#3C3489"
SLATE_SURF = "#DCE3EC"
SLATE_CART = "#5B7088"
BODY_SURF = "#B8C5D4"
BIN_SURF = "#1D69A6"
BIN_CART = "#0B3E73"
GOLD = "#E69F00"
CRIMSON = "#D63E2F"
STICK_GOLD = "#7A4E00"
STICK_RED = "#7A1E16"
GLYCAN = "#6A3D9A"
WINE = "#882255"
SAND = "#C4A882"
SAND_DEEP = "#8C7355"
BOX_EDGE = "#334155"

AA = {
    "ALA": "Ala", "ARG": "Arg", "ASN": "Asn", "ASP": "Asp", "CYS": "Cys",
    "GLN": "Gln", "GLU": "Glu", "GLY": "Gly", "HIS": "His", "ILE": "Ile",
    "LEU": "Leu", "LYS": "Lys", "MET": "Met", "PHE": "Phe", "PRO": "Pro",
    "SER": "Ser", "THR": "Thr", "TRP": "Trp", "TYR": "Tyr", "VAL": "Val",
}
POS_ATOMS = {("LYS", "NZ"), ("ARG", "NH1"), ("ARG", "NH2"), ("ARG", "NE")}
NEG_ATOMS = {("ASP", "OD1"), ("ASP", "OD2"), ("GLU", "OE1"), ("GLU", "OE2")}
HOT_RES = (58, 80, 139)


def aa_name(resn: str, resi: int) -> str:
    return f"{AA.get(resn, resn.title())}{int(resi)}"


def hex_rgb(color: str) -> list[float]:
    text = color.strip().lstrip("#")
    return [int(text[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]


def pymol_hex(color: str) -> str:
    return "0x" + color.strip().lstrip("#")


def norm(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=float)
    length = float(np.linalg.norm(vec))
    if length < 1e-8:
        raise RuntimeError("Zero-length vector in the camera setup")
    return vec / length


def rodrigues(vec: np.ndarray, axis: np.ndarray, degrees: float) -> np.ndarray:
    axis = norm(axis)
    theta = np.deg2rad(degrees)
    return (
        vec * np.cos(theta)
        + np.cross(axis, vec) * np.sin(theta)
        + axis * float(np.dot(axis, vec)) * (1.0 - np.cos(theta))
    )


def read_atoms(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            name = line[12:16].strip()
            elem = (line[76:78].strip() or name[:1]).upper()
            rows.append(
                {
                    "chain": line[21],
                    "resi": int(line[22:26]),
                    "resn": line[17:20].strip(),
                    "name": name,
                    "elem": elem,
                    "xyz": np.array(
                        [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                        dtype=float,
                    ),
                }
            )
    return rows


def atom_index(atoms: list[dict]) -> dict:
    return {(a["chain"], a["resi"], a["name"]): a for a in atoms}


def pair_record(a: dict, b: dict, kind: str) -> dict:
    dist = float(np.linalg.norm(a["xyz"] - b["xyz"]))
    return {
        "kind": kind,
        "dist": dist,
        "a": a,
        "b": b,
        "name": f"{aa_name(a['resn'], a['resi'])}\u2013{aa_name(b['resn'], b['resi'])}",
        "atoms": f"{a['name']}\u2013{b['name']}",
    }


def _is_salt(a: dict, b: dict) -> bool:
    left = (a["resn"], a["name"])
    right = (b["resn"], b["name"])
    return (left in POS_ATOMS and right in NEG_ATOMS) or (left in NEG_ATOMS and right in POS_ATOMS)


def polar_pairs(atoms: list[dict], cutoff: float = 3.6) -> list[dict]:
    rec = [a for a in atoms if a["chain"] == "A" and a["elem"] in ("N", "O")]
    bnd = [a for a in atoms if a["chain"] == "B" and a["elem"] in ("N", "O")]
    found = []
    for left in rec:
        for right in bnd:
            dist = float(np.linalg.norm(left["xyz"] - right["xyz"]))
            if dist <= cutoff + 1e-6:
                kind = "salt" if _is_salt(left, right) else "hb"
                found.append(pair_record(left, right, kind))
    found.sort(key=lambda row: row["dist"])
    return found


def unique_pairs(rows: list[dict]) -> list[dict]:
    best: dict[tuple, dict] = {}
    for row in rows:
        key = (row["a"]["resi"], row["a"]["resn"], row["b"]["resi"], row["b"]["resn"], row["kind"])
        if key not in best or row["dist"] < best[key]["dist"]:
            best[key] = row
    return sorted(best.values(), key=lambda row: row["dist"])


def hotspot_pairs(atoms: list[dict], cutoff: float = 4.2) -> list[dict]:
    rec = [a for a in atoms if a["chain"] == "A" and a["elem"] != "H"]
    bnd = [a for a in atoms if a["chain"] == "B" and a["elem"] != "H"]
    found = []
    for resi in HOT_RES:
        pocket = [a for a in rec if a["resi"] == resi]
        for left in pocket:
            for right in bnd:
                dist = float(np.linalg.norm(left["xyz"] - right["xyz"]))
                if dist <= cutoff + 1e-6:
                    found.append(pair_record(left, right, "pack"))
    found.sort(key=lambda row: (row["a"]["resi"], row["dist"]))
    return found


def shortest_hotspot(rows: list[dict]) -> list[dict]:
    best: dict[int, dict] = {}
    for row in rows:
        resi = int(row["a"]["resi"])
        if resi not in best or row["dist"] < best[resi]["dist"]:
            best[resi] = row
    return [best[resi] for resi in HOT_RES if resi in best]


def named_pair(atoms: list[dict], spec: tuple, kind: str, expect: float) -> dict:
    index = atom_index(atoms)
    left = index.get(spec[0])
    right = index.get(spec[1])
    if left is None or right is None:
        raise RuntimeError(f"Missing atoms for {spec}")
    row = pair_record(left, right, kind)
    if abs(row["dist"] - expect) > 0.03:
        raise RuntimeError(
            f"{row['name']} {row['atoms']} is {row['dist']:.3f} A, expected {expect:.2f}"
        )
    row["expect"] = expect
    return row


def c1_views(atoms: list[dict]) -> dict[str, list[dict]]:
    """Measured C1 contacts. Distances are checked against the structure."""
    salt = named_pair(atoms, (("A", 102, "OD2"), ("B", 93, "NZ")), "salt", 2.21)
    flank_thr = named_pair(atoms, (("A", 104, "OG1"), ("B", 93, "NZ")), "hb", 3.44)
    flank_gly = named_pair(atoms, (("A", 55, "O"), ("B", 65, "NE2")), "hb", 3.42)
    val58 = named_pair(atoms, (("A", 58, "CG1"), ("B", 8, "O")), "pack", 3.43)
    leu80 = named_pair(atoms, (("A", 80, "CA"), ("B", 16, "OD1")), "pack", 3.40)
    tyr_asn = named_pair(atoms, (("A", 139, "OH"), ("B", 16, "CB")), "pack", 3.56)
    tyr_val = named_pair(atoms, (("A", 139, "O"), ("B", 20, "CG1")), "pack", 3.87)
    tyr_leu = named_pair(atoms, (("A", 139, "CE1"), ("B", 17, "N")), "pack", 3.94)
    leu81 = named_pair(atoms, (("A", 81, "N"), ("B", 16, "OD1")), "hb", 2.71)
    phe79 = named_pair(atoms, (("A", 79, "O"), ("B", 16, "ND2")), "hb", 3.05)
    return {
        "salt": [salt, flank_thr, flank_gly],
        "hot": [val58, leu80, tyr_asn, tyr_val, tyr_leu, leu81, phe79],
    }


def select_c42(atoms: list[dict]) -> list[dict]:
    polars = unique_pairs(polar_pairs(atoms, 3.6))
    hots = hotspot_pairs(atoms, 4.2)
    drawn: list[dict] = []
    seen = set()
    for row in polars:
        key = (row["a"]["resi"], row["b"]["resi"])
        if key in seen:
            continue
        drawn.append(row)
        seen.add(key)
        if len(drawn) >= 4:
            break
    for row in shortest_hotspot(hots):
        key = (row["a"]["resi"], row["b"]["resi"])
        if key in seen:
            continue
        drawn.append(row)
        seen.add(key)
    return drawn


def receptor_axis(atoms: list[dict]) -> np.ndarray:
    cas = [a for a in atoms if a["chain"] == "A" and a["name"] == "CA"]
    coords = np.stack([a["xyz"] for a in cas])
    axis = np.linalg.svd(coords - coords.mean(axis=0), full_matrices=False)[2][0]
    high = np.mean([a["xyz"] for a in cas if a["resi"] > 150], axis=0)
    low = np.mean([a["xyz"] for a in cas if a["resi"] < 80], axis=0)
    if float(np.dot(axis, high - low)) < 0.0:
        axis = -axis
    return norm(axis)


def _apply_roll(right: np.ndarray, up: np.ndarray, degrees: float) -> tuple[np.ndarray, np.ndarray]:
    toward = norm(np.cross(right, up))
    up2 = norm(rodrigues(up, toward, degrees))
    right2 = norm(np.cross(up2, toward))
    return right2, up2


def load_performance() -> dict:
    funnel = list(csv.DictReader(FUNNEL.open(), delimiter="\t"))
    by_id = {row["design_id"]: row for row in funnel}
    c1 = by_id["boltz2_core_L96_b011_r0__mpnn_surf_6"]
    md = list(csv.DictReader(MD_SUMMARY.open()))
    md_by = {row["design_id"]: row for row in md}
    m1 = md_by["boltz2_core_L96_b011_r0__mpnn_surf_6"]
    m42 = md_by["il7ra_wide_L92_rank_1"]
    esm = float(c1["esm_mean"])
    ipae = float(c1["true_ig_ipae_A_mean"])
    if abs(esm - 0.89844) > 5e-4 or abs(ipae - 4.839) > 5e-3:
        raise RuntimeError(f"C1 headline metrics drifted: ESM {esm} ipAE {ipae}")
    hero = json.loads(MEMBRANE_JSON.read_text(encoding="utf-8"))
    height = float(hero["min_binder_to_membrane_A"])
    if abs(height - 55.436) > 0.02 or float(hero["membrane_z_A"]) != 0.0:
        raise RuntimeError("9XEA membrane height is not the verified value")
    with FOLD_TSV.open(newline="") as handle:
        folds = list(csv.DictReader(handle, delimiter="\t"))
    one = [row for row in folds if row["stoichiometry"] == "1:1" and row["receptor_form"] == "V253G"]
    if len(one) != 6 or any(row["pocket_perturbed"] != "0" for row in one):
        raise RuntimeError("V253G pocket audit failed")
    hero_row = next(row for row in one if row["cluster_raw"] == "1")
    delta = float(hero_row["delta_iptm_v253g_minus_wt"])
    if abs(delta) > 5e-4:
        raise RuntimeError(f"Membrane delta ipTM is {delta}")
    return {
        "esm": esm,
        "ipae": ipae,
        "epi1": float(m1["md_epi16_contact_persistence"]),
        "hb1": float(m1["md_hbond_mean"]),
        "sb1": float(m1["md_saltbridge_mean"]),
        "height": height,
        "delta": delta,
        "fold42": float(m42["md_binder_internal_rmsd_A"]),
        "epi42": float(m42["md_epi16_contact_persistence"]),
        "hb42": float(m42["md_hbond_mean"]),
        "sb42": float(m42["md_saltbridge_mean"]),
    }


def c1_metric_lines(stats: dict) -> list[str]:
    return [
        "C1 predicted complex",
        f"5-seed ESM {stats['esm']:.3f}    AF2-IG ipAE {stats['ipae']:.2f} \u00c5",
        (
            f"10 ns MD    {100 * stats['epi1']:.1f}% epitope contacts"
            f"    {stats['hb1']:.1f} H-bonds    {stats['sb1']:.1f} salt bridges"
        ),
        f"9XEA    +{stats['height']:.1f} \u00c5 above the outer leaflet    \u0394ipTM {stats['delta']:.3f}",
    ]


def c42_metric_lines(stats: dict) -> list[str]:
    return [
        "C42    10 ns MD",
        f"Fold {stats['fold42']:.2f} \u00c5    {100 * stats['epi42']:.1f}% epitope contacts",
        f"{stats['hb42']:.1f} H-bonds    {stats['sb42']:.1f} salt bridges",
    ]


def print_contacts(c1_atoms, views, c42_drawn) -> None:
    salt = views["salt"][0]
    print(
        f"AUDIT Asp102 OD2-Lys93 NZ = {salt['dist']:.3f} A"
        f"  one-decimal label {salt['dist']:.1f} A"
        f"  two-decimal rounding {salt['dist']:.2f} A",
        flush=True,
    )
    print("C1 contacts drawn", flush=True)
    for key in ("salt", "hot"):
        for row in views[key]:
            print(
                f"  {key:4s}  {row['dist']:.3f}  {row['name']}  {row['atoms']}  {row['kind']}",
                flush=True,
            )
    print("C42 contacts drawn", flush=True)
    for row in c42_drawn:
        print(f"  {row['dist']:.3f}  {row['name']}  {row['atoms']}  {row['kind']}", flush=True)


def studio(quality: dict) -> None:
    """Gallery glass shader. Transparency values are surface transparency."""
    _ensure_pymol()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("opaque_background", 1)
    cmd.set("orthoscopic", 1)
    cmd.set("depth_cue", 0)
    cmd.set("fog", 0)
    cmd.set("ray_shadows", 0)
    cmd.set("ambient_occlusion_mode", 0)
    cmd.set("light_count", 2)
    cmd.set("ambient", 0.42)
    cmd.set("direct", 0.60)
    cmd.set("specular", 0.15)
    cmd.set("spec_reflect", 0.22)
    cmd.set("shininess", 28)
    cmd.set("reflect", 0.10)
    cmd.set("ray_trace_mode", 0)
    cmd.set("ray_trace_gain", 0.0)
    cmd.set("antialias", int(quality["aa"]))
    cmd.set("cartoon_fancy_helices", 1)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("cartoon_sampling", int(quality["cartoon"]))
    cmd.set("cartoon_discrete_colors", 1)
    cmd.set("cartoon_side_chain_helper", 0)
    cmd.set("cartoon_transparency", 0)
    cmd.set("cartoon_oval_length", 1.28)
    cmd.set("cartoon_oval_width", 0.25)
    cmd.set("cartoon_loop_radius", 0.20)
    cmd.set("cartoon_tube_radius", 0.30)
    cmd.set("surface_quality", int(quality["surf"]))
    cmd.set("surface_mode", 1)
    cmd.set("solvent_radius", 1.4)
    cmd.set("transparency_mode", 1)
    cmd.set("two_sided_lighting", 1)
    cmd.set("ray_transparency_shadows", 0)
    cmd.set("stick_radius", 0.17)
    cmd.set("stick_quality", 12)
    cmd.set("stick_ball", 0)
    cmd.set("sphere_quality", 2)
    cmd.set("sphere_scale", 0.25)
    cmd.set("dash_radius", 0.055)
    cmd.set("dash_gap", 0.12)
    cmd.set("dash_length", 0.15)
    cmd.set("dash_round_ends", 1)
    cmd.set("hash_max", 280)
    cmd.set("max_threads", 16)
    cmd.set("label_size", 0)
    cmd.set("cartoon_gap_cutoff", 0)
    cmd.set_color("slate_surf", hex_rgb(SLATE_SURF))
    cmd.set_color("slate_cart", hex_rgb(SLATE_CART))
    cmd.set_color("body_surf", hex_rgb(BODY_SURF))
    cmd.set_color("bin_surf", hex_rgb(BIN_SURF))
    cmd.set_color("bin_cart", hex_rgb(BIN_CART))
    cmd.set_color("gold_if", hex_rgb(GOLD))
    cmd.set_color("red_if", hex_rgb(CRIMSON))
    cmd.set_color("stick_gold", hex_rgb(STICK_GOLD))
    cmd.set_color("stick_red", hex_rgb(STICK_RED))
    cmd.set_color("dash_ink", hex_rgb(DASH))
    cmd.set_color("glycan_c", hex_rgb(GLYCAN))
    cmd.set_color("wine_c", hex_rgb(WINE))
    cmd.set_color("sand_tmd", hex_rgb(SAND))
    cmd.set_color("sand_deep", hex_rgb(SAND_DEEP))


def paint(selection: str, surface_hex: str, cartoon_hex: str, transparency: float) -> None:
    sname = "s_" + surface_hex.replace("#", "")
    cname = "k_" + cartoon_hex.replace("#", "")
    cmd.set_color(sname, hex_rgb(surface_hex))
    cmd.set_color(cname, hex_rgb(cartoon_hex))
    cmd.set("surface_color", sname, selection)
    cmd.set("cartoon_color", cname, selection)
    cmd.set("transparency", float(transparency), selection)
    cmd.set("cartoon_transparency", 0.0, selection)


def px_per_angstrom(view, height: int) -> float:
    depth = abs(float(view[11]))
    fov = float(view[17])
    half = depth * np.tan(np.deg2rad(fov / 2.0))
    if half < 1e-6:
        raise RuntimeError(f"Cannot scale this view (depth {depth}, fov {fov})")
    return (float(height) / 2.0) / half


def project_points(coords: np.ndarray, view, width: int, height: int) -> np.ndarray:
    raw = np.asarray(view[0:9], dtype=float)
    rotation = raw.reshape(3, 3, order="F")
    origin = np.asarray(view[12:15], dtype=float)
    camera_origin = np.asarray(view[9:12], dtype=float)
    scale = px_per_angstrom(view, height)
    pts = np.atleast_2d(np.asarray(coords, dtype=float))
    camera = (rotation @ (pts - origin).T).T + camera_origin
    px = width / 2.0 + camera[:, 0] * scale
    py = height / 2.0 - camera[:, 1] * scale
    return np.stack([px, py], axis=1)


def apply_fov(right, up, origin, width: int, height: int, vertical_A: float):
    right = norm(np.asarray(right, dtype=float))
    up = norm(np.asarray(up, dtype=float))
    up = norm(up - right * float(np.dot(up, right)))
    toward = norm(np.cross(right, up))
    fov = 20.0
    depth = (float(vertical_A) / 2.0) / np.tan(np.deg2rad(fov / 2.0))
    matrix = np.column_stack([right, up, toward])
    view = list(cmd.get_view())
    view[0:9] = matrix.flatten().tolist()
    view[9:12] = [0.0, 0.0, -float(depth)]
    view[12:15] = [float(origin[0]), float(origin[1]), float(origin[2])]
    view[15] = float(-depth - 80.0)
    view[16] = float(depth + 80.0)
    view[17] = fov
    cmd.set_view(view)
    cmd.viewport(int(width), int(height))
    got = list(cmd.get_view())
    scale = px_per_angstrom(got, height)
    return got, scale, toward


def ray_png(path: Path, width: int, height: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd.viewport(int(width), int(height))
    view = list(cmd.get_view())
    cmd.png(str(path), int(width), int(height), dpi=300, ray=1)
    return view


def crop_white(path: Path, pad: int = 16, thresh: int = 248) -> dict:
    image = Image.open(path).convert("RGB")
    arr = np.asarray(image)
    mask = np.any(arr < int(thresh), axis=2)
    if not bool(mask.any()):
        raise RuntimeError(f"{path.name} is blank")
    ys = np.flatnonzero(mask.any(axis=1))
    xs = np.flatnonzero(mask.any(axis=0))
    top = max(0, int(ys[0]) - pad)
    left = max(0, int(xs[0]) - pad)
    bot = min(arr.shape[0] - 1, int(ys[-1]) + pad)
    right = min(arr.shape[1] - 1, int(xs[-1]) + pad)
    cropped = image.crop((left, top, right + 1, bot + 1))
    dpi = image.info.get("dpi", (300, 300))
    cropped.save(path, format="PNG", dpi=dpi)
    image.close()
    return {
        "dx": -left,
        "dy": -top,
        "width": int(cropped.size[0]),
        "height": int(cropped.size[1]),
    }


def centroid(selection: str) -> np.ndarray:
    coords = cmd.get_coords(selection)
    if coords is None or len(coords) == 0:
        raise RuntimeError(f"Empty selection: {selection}")
    return np.asarray(coords, dtype=float).mean(axis=0)


def atom_xyz(selection: str) -> np.ndarray:
    got = cmd.get_atom_coords(selection, state=1, quiet=1)
    arr = np.asarray(got, dtype=float)
    if arr.size < 3:
        raise RuntimeError(f"Missing atom coordinates: {selection}")
    if arr.ndim == 1:
        return arr[:3]
    return arr.reshape(-1, 3)[0]


def min_heavy(sel_a: str, sel_b: str) -> float:
    left = np.asarray(cmd.get_coords(sel_a), dtype=float)
    right = np.asarray(cmd.get_coords(sel_b), dtype=float)
    best = 1e9
    for start in range(0, len(left), 48):
        block = left[start:start + 48]
        best = min(best, float(np.linalg.norm(block[:, None, :] - right[None, :, :], axis=2).min()))
    return best


def _screen(a: np.ndarray, b: np.ndarray, right: np.ndarray, up: np.ndarray) -> float:
    delta = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(np.hypot(np.dot(delta, right), np.dot(delta, up)))


def hide_front_cap(origin: np.ndarray, toward: np.ndarray, stick_sel: str, radius: float = 5.5) -> int:
    """Bare the side chains, and remove only the shell that sits in front of them."""
    stick = np.asarray(cmd.get_coords(stick_sel), dtype=float)
    if stick is None or len(stick) == 0:
        raise RuntimeError("Cutaway found no stick atoms")
    model = cmd.get_model("mol and polymer")
    xyz = np.array([at.coord for at in model.atom], dtype=float)
    dist = np.linalg.norm(xyz[:, None, :] - stick[None, :, :], axis=2)
    nearest = dist.min(axis=1)
    which = dist.argmin(axis=1)
    atom_cam = (xyz - origin) @ toward
    stick_cam = (stick - origin) @ toward
    # Peel the solvent shell off the sticks themselves, and also any polygon
    # that is clearly between the camera and those sticks.
    hide_mask = nearest < 2.15
    hide_mask |= (nearest < radius) & (atom_cam > stick_cam[which] + 1.2)
    picked = [model.atom[i] for i in np.flatnonzero(hide_mask)]
    print(f"  cutaway hides {len(picked)} / {len(model.atom)} atoms", flush=True)
    if not picked:
        return 0
    parts = []
    for at in picked:
        chain = str(at.chain).strip() or "A"
        resi = str(at.resi).strip()
        name = str(at.name).strip()
        parts.append(f"(chain {chain} and resi {resi} and name {name})")
    cmd.select("front_cap", parts[0])
    for start in range(1, len(parts), 20):
        chunk = " or ".join(parts[start:start + 20])
        cmd.select("front_cap", f"front_cap or ({chunk})")
    cmd.hide("surface", "front_cap")
    return len(picked)


def _residue_gap(ys: list[float]) -> float:
    ordered = sorted(ys)
    if len(ordered) < 2:
        return 4.0
    return float(min(np.diff(ordered)))


def score_pocket(bonds, cas, right, up, toward, origin) -> dict:
    def scr(xyz: np.ndarray) -> np.ndarray:
        delta = np.asarray(xyz, dtype=float) - origin
        return np.array(
            [float(np.dot(delta, right)), float(np.dot(delta, up)), float(np.dot(delta, toward))],
            dtype=float,
        )

    rec_x: dict[tuple, list[float]] = {}
    bnd_x: dict[tuple, list[float]] = {}
    rec_y: dict[tuple, list[float]] = {}
    bnd_y: dict[tuple, list[float]] = {}
    lengths = []
    mids = []
    front = 0
    front_n = 0
    ca_map = {(a["chain"], a["resi"]): a["xyz"] for a in cas}
    contact_keys = set()
    for row in bonds:
        for key, bucket_x, bucket_y in (
            ("a", rec_x, rec_y),
            ("b", bnd_x, bnd_y),
        ):
            atom = row[key]
            ident = (atom["chain"], atom["resi"])
            contact_keys.add(ident)
            point = scr(atom["xyz"])
            bucket_x.setdefault(ident, []).append(point[0])
            bucket_y.setdefault(ident, []).append(point[1])
            ca = ca_map.get(ident)
            if ca is not None:
                front_n += 1
                if point[2] > scr(ca)[2] - 0.15:
                    front += 1
        aa = scr(row["a"]["xyz"])
        bb = scr(row["b"]["xyz"])
        lengths.append(float(np.hypot(aa[0] - bb[0], aa[1] - bb[1])))
        mids.append(0.5 * (aa + bb))
    sep = float(np.mean([np.mean(v) for v in bnd_x.values()]) - np.mean([np.mean(v) for v in rec_x.values()]))
    gap = min(_residue_gap([np.mean(v) for v in rec_y.values()]), _residue_gap([np.mean(v) for v in bnd_y.values()]))
    occ = 0
    for ca in cas:
        ident = (ca["chain"], ca["resi"])
        if ident in contact_keys:
            continue
        point = scr(ca["xyz"])
        for mid in mids:
            if point[2] > mid[2] + 1.3 and float(np.hypot(point[0] - mid[0], point[1] - mid[1])) < 2.1:
                occ += 1
                break
    mean_l = float(np.mean(lengths))
    min_l = float(np.min(lengths))
    front_frac = front / max(front_n, 1)
    mid_xy = [mid[:2] for mid in mids]
    if len(mid_xy) >= 2:
        mid_sep = min(
            float(np.hypot(*(mid_xy[i] - mid_xy[j])))
            for i in range(len(mid_xy))
            for j in range(i + 1, len(mid_xy))
        )
    else:
        mid_sep = 4.0
    score = (
        2.4 * sep + 3.4 * gap + 2.0 * mean_l + 0.8 * min_l
        + 1.2 * mid_sep + 8.0 * front_frac - 9.0 * occ
    )
    if sep < 1.6:
        score -= 30.0
    if min_l < 1.7:
        score -= 22.0
    if gap < 0.9:
        score -= 10.0
    if front_frac < 0.5:
        score -= 6.0
    return {
        "score": score,
        "sep": sep,
        "gap": gap,
        "mean_l": mean_l,
        "min_l": min_l,
        "occ": occ,
        "front": front_frac,
        "mid_sep": mid_sep,
        "right": right,
        "up": up,
        "toward": toward,
        "origin": origin,
    }


def pocket_camera(bonds: list[dict], atoms: list[dict]) -> dict:
    origin = np.mean([row[key]["xyz"] for row in bonds for key in ("a", "b")], axis=0)
    rec = np.mean([row["a"]["xyz"] for row in bonds], axis=0)
    bnd = np.mean([row["b"]["xyz"] for row in bonds], axis=0)
    lateral = norm(bnd - rec)
    axis = receptor_axis(atoms)
    seed = np.cross(lateral, axis)
    if float(np.linalg.norm(seed)) < 1e-3:
        seed = np.cross(lateral, np.array([1.0, 0.0, 0.0]))
    seed = norm(seed)
    cas = [
        a for a in atoms
        if a["name"] == "CA" and float(np.linalg.norm(a["xyz"] - origin)) < 16.0
    ]
    found = []
    for deg in range(0, 360, 6):
        toward0 = norm(rodrigues(seed, lateral, float(deg)))
        right0 = lateral - toward0 * float(np.dot(lateral, toward0))
        if float(np.linalg.norm(right0)) < 0.28:
            continue
        right0 = norm(right0)
        if float(np.dot(right0, lateral)) < 0.0:
            right0 = -right0
        up0 = norm(np.cross(toward0, right0))
        for twist in (-18.0, -8.0, 0.0, 8.0, 18.0):
            right, up = _apply_roll(right0, up0, twist)
            if float(np.dot(right, lateral)) < 0.45:
                continue
            toward = norm(np.cross(right, up))
            found.append(score_pocket(bonds, cas, right, up, toward, origin))
    if not found:
        raise RuntimeError("Pocket camera search failed")
    winner = max(found, key=lambda item: item["score"])
    print(
        f"  pocket camera sep {winner['sep']:.2f} A  gap {winner['gap']:.2f} A  "
        f"bond {winner['min_l']:.2f}-{winner['mean_l']:.2f} A  mid {winner['mid_sep']:.2f} A  "
        f"front {winner['front']:.2f}  occ {winner['occ']}  score {winner['score']:.2f}",
        flush=True,
    )
    return winner


def _sel_atom(row_atom: dict) -> str:
    return (
        f"mol and chain {row_atom['chain']} and resi {row_atom['resi']} "
        f"and name {row_atom['name']}"
    )


def _show_residue_sticks(bonds: list[dict]) -> str:
    backbone = {("N",), ("C",), ("O",)}
    keep_backbone: dict[tuple, set[str]] = {}
    residues = []
    for row in bonds:
        for key in ("a", "b"):
            atom = row[key]
            ident = (atom["chain"], atom["resi"])
            residues.append(ident)
            if atom["name"] in ("N", "C", "O", "CA"):
                keep_backbone.setdefault(ident, set()).add(atom["name"])
    shown = []
    for chain, resi in sorted(set(residues)):
        base = f"mol and chain {chain} and resi {resi}"
        cmd.show("sticks", f"{base} and not name N+C+O+H")
        cmd.show("sticks", f"{base} and name CA")
        for name in sorted(keep_backbone.get((chain, resi), ())):
            cmd.show("sticks", f"{base} and name {name}")
        shown.append(f"({base})")
    cmd.set("stick_radius", 0.20, "mol")
    cmd.color("stick_gold", "mol and chain A and elem C")
    cmd.color("stick_red", "mol and chain B and elem C")
    cmd.util.cnc("mol and chain A")
    cmd.util.cnc("mol and chain B")
    cmd.color("stick_gold", "mol and chain A and elem C")
    cmd.color("stick_red", "mol and chain B and elem C")
    for row in bonds:
        for key in ("a", "b"):
            sel = _sel_atom(row[key])
            cmd.show("spheres", sel)
            cmd.set("sphere_scale", 0.32, sel)
            cmd.set("sphere_transparency", 0.0, sel)
    return " or ".join(shown) if shown else "none"


def _draw_dashes(bonds: list[dict]) -> list[dict]:
    records = []
    for index, row in enumerate(bonds):
        sel_a = _sel_atom(row["a"])
        sel_b = _sel_atom(row["b"])
        xyz_a = atom_xyz(sel_a)
        xyz_b = atom_xyz(sel_b)
        dist = float(np.linalg.norm(xyz_a - xyz_b))
        if abs(dist - row["dist"]) > 0.05:
            raise RuntimeError(f"PyMOL distance {dist:.3f} drifted from {row['dist']:.3f} for {row['name']}")
        key = f"bond_{index}"
        cmd.distance(key, sel_a, sel_b, mode=0)
        cmd.hide("labels", key)
        cmd.set("dash_color", pymol_hex(DASH), key)
        cmd.set("dash_radius", 0.07, key)
        cmd.set("dash_gap", 0.13, key)
        cmd.set("dash_length", 0.18, key)
        records.append(
            {
                "label": f"{dist:.1f} \u00c5",
                "dist": dist,
                "xyz_a": xyz_a,
                "xyz_b": xyz_b,
                "name": row["name"],
                "atoms": row["atoms"],
            }
        )
        print(f"    {row['name']} {row['atoms']} {dist:.3f} A -> label {dist:.1f} A", flush=True)
    return records


def render_pocket(
    path: Path,
    pdb: Path,
    bonds: list[dict],
    atoms: list[dict],
    quality: dict,
    width: int,
    height: int,
    vertical_A: float,
) -> dict:
    cmd.reinitialize()
    studio(quality)
    cmd.load(str(pdb), "mol")
    cmd.remove("solvent")
    cmd.remove("hydro")
    focus = " or ".join(_sel_atom(row[key]) for row in bonds for key in ("a", "b"))
    cmd.select("focus", focus)
    rec_ids = "+".join(str(resi) for resi in sorted({row["a"]["resi"] for row in bonds}))
    bnd_ids = "+".join(str(resi) for resi in sorted({row["b"]["resi"] for row in bonds}))
    cmd.select("shell", "byres (mol and polymer within 8.0 of focus)")
    cmd.select("tgt_if", f"mol and chain A and resi {rec_ids}")
    cmd.select("bin_if", f"mol and chain B and resi {bnd_ids}")
    cmd.select("tgt_body", "shell and chain A and not tgt_if")
    cmd.select("bin_body", "shell and chain B and not bin_if")
    cmd.hide("everything", "mol")
    cmd.show("cartoon", "shell")
    cmd.show("surface", "shell")
    paint("tgt_body", BODY_SURF, SLATE_CART, 0.76)
    paint("bin_body", BIN_SURF, BIN_CART, 0.72)
    paint("tgt_if", GOLD, SLATE_CART, 0.36)
    paint("bin_if", CRIMSON, BIN_CART, 0.34)
    cmd.hide("cartoon", "tgt_if or bin_if or (mol within 4.2 of focus)")
    stick_sel = _show_residue_sticks(bonds)
    camera = pocket_camera(bonds, atoms)
    view, scale, toward = apply_fov(
        camera["right"], camera["up"], camera["origin"], width, height, vertical_A,
    )
    cmd.select("stick_at", "mol and (rep sticks or rep spheres)")
    cmd.select("near_stick", "shell within 2.15 of stick_at")
    cmd.select("collar_rec", "shell and chain A within 4.5 of stick_at and not near_stick")
    cmd.select("collar_bin", "shell and chain B within 4.5 of stick_at and not near_stick")
    paint("collar_rec", GOLD, SLATE_CART, 0.22)
    paint("collar_bin", CRIMSON, BIN_CART, 0.20)
    hidden = hide_front_cap(camera["origin"], toward, "stick_at", radius=4.6)
    records = _draw_dashes(bonds)
    view = ray_png(path, width, height)
    scale = px_per_angstrom(view, height)
    print(
        f"  fov {vertical_A:.2f} A vertical  px/A {scale:.4f}  "
        f"horizontal {vertical_A * width / height:.2f} A  cutaway {hidden}",
        flush=True,
    )
    residues = []
    seen = set()
    for row in bonds:
        for key, side in (("a", "rec"), ("b", "bin")):
            atom = row[key]
            ident = (side, atom["resi"], atom["resn"])
            if ident in seen:
                continue
            seen.add(ident)
            pix = project_points(atom["xyz"], view, width, height)[0]
            residues.append(
                {
                    "text": aa_name(atom["resn"], atom["resi"]),
                    "side": side,
                    "x": float(pix[0]),
                    "y": float(pix[1]),
                }
            )
    bond_labels = []
    for row in records:
        pa = project_points(row["xyz_a"], view, width, height)[0]
        pb = project_points(row["xyz_b"], view, width, height)[0]
        bond_labels.append(
            {
                "label": row["label"],
                "dist": row["dist"],
                "name": row["name"],
                "atoms": row["atoms"],
                "x1": float(pa[0]),
                "y1": float(pa[1]),
                "x2": float(pb[0]),
                "y2": float(pb[1]),
            }
        )
    del stick_sel
    return {
        "image": str(path),
        "width": width,
        "height": height,
        "px_per_A": float(scale),
        "vertical_A": float(vertical_A),
        "residues": residues,
        "bonds": bond_labels,
    }


def panel_overview(path: Path, quality: dict, width: int, height: int, views: dict) -> dict:
    print("Panel A: predicted C1-IL-7Ra complex", flush=True)
    cmd.reinitialize()
    studio(quality)
    cmd.load(str(C1_PDB), "c1")
    cmd.load(str(CRYSTAL), "g3")
    cmd.remove("solvent")
    cmd.remove("hydro")
    cmd.remove("not alt ''+A")
    aligned = cmd.align(
        "g3 and chain B and polymer and name CA",
        "c1 and chain A and name CA",
        cycles=0,
        quiet=1,
    )
    print(f"  3DI3 onto C1 RMSD {aligned[0]:.3f} A over {aligned[1]} CA", flush=True)
    cmd.remove("g3 and not resn NAG")
    cmd.hide("everything", "c1")
    cmd.show("cartoon", "c1 and polymer")
    cmd.show("surface", "c1 and polymer")
    paint("c1 and chain A and polymer", SLATE_SURF, SLATE_CART, 0.42)
    paint("c1 and chain B and polymer", BIN_SURF, BIN_CART, 0.78)
    cmd.set("cartoon_transparency", 0.0, "c1")

    glycan_marks = []
    keep_chains = set()
    for chain in ("C", "D", "E", "F", "G"):
        sel = f"g3 and chain {chain} and resn NAG"
        if cmd.count_atoms(sel) == 0:
            continue
        center = centroid(sel)
        best_resi, best_d = None, 1e9
        for resi in (29, 45, 131, 162):
            if cmd.count_atoms(f"c1 and chain A and resi {resi} and name ND2") == 0:
                continue
            nd2 = atom_xyz(f"c1 and chain A and resi {resi} and name ND2")
            dist = float(np.linalg.norm(center - nd2))
            if dist < best_d:
                best_resi, best_d = resi, dist
        print(f"  glycan chain {chain} nearest Asn{best_resi} ND2 {best_d:.2f} A", flush=True)
        if best_resi in (29, 131):
            keep_chains.add(chain)
            glycan_marks.append({"name": f"N{best_resi}", "xyz": center, "resi": int(best_resi)})
    if keep_chains != {"C", "D", "E", "F", "G"}:
        drop = [
            chain for chain in ("C", "D", "E", "F", "G")
            if cmd.count_atoms(f"g3 and chain {chain}") and chain not in keep_chains
        ]
        if drop:
            cmd.remove("g3 and chain " + "+".join(drop))
    # One marker per asparagine, the closest glycan copy.
    best_by_resi: dict[int, dict] = {}
    for mark in glycan_marks:
        prev = best_by_resi.get(mark["resi"])
        if prev is None:
            best_by_resi[mark["resi"]] = mark
    glycan_marks = [best_by_resi[resi] for resi in (29, 131) if resi in best_by_resi]
    if len(glycan_marks) < 2:
        raise RuntimeError(f"Expected N29 and N131 glycans, found {[m['name'] for m in glycan_marks]}")

    cmd.show("sticks", "g3 and resn NAG")
    cmd.show("spheres", "g3 and resn NAG")
    cmd.set("stick_radius", 0.14, "g3")
    cmd.set("sphere_scale", 0.34, "g3")
    cmd.color("glycan_c", "g3 and elem C")
    cmd.util.cnc("g3")
    cmd.color("glycan_c", "g3 and elem C")

    cmd.create("ile_sph", "c1 and chain A and resi 46 and name CB")
    cmd.hide("everything", "ile_sph")
    cmd.show("spheres", "ile_sph")
    cmd.set("sphere_scale", 0.95, "ile_sph")
    cmd.color("wine_c", "ile_sph")

    glycan = min_heavy("g3 and resn NAG", "c1 and chain B and polymer")
    ile = min_heavy("c1 and chain A and resi 46 and not hydro", "c1 and chain B and polymer")
    print(f"  clearance glycan {glycan:.2f} A  Ile66 (resi 46) {ile:.2f} A", flush=True)
    if glycan < 8.0 or ile < 18.0:
        raise RuntimeError(f"Interface clearance collapsed: glycan {glycan:.2f}, Ile66 {ile:.2f}")

    d1 = centroid("c1 and chain A and resi 1-102 and name CA")
    d2 = centroid("c1 and chain A and resi 103-219 and name CA")
    binder = centroid("c1 and chain B and name CA")
    ile_c = centroid("c1 and chain A and resi 46 and name CA")
    hot = centroid("c1 and chain A and resi 58+80+139 and name CA")
    up = norm(d2 - d1)
    approach = binder - hot
    approach = approach - up * float(np.dot(approach, up))
    right0 = norm(approach)
    receptor = centroid("c1 and chain A and name CA")
    nag = [mark["xyz"] for mark in glycan_marks]
    best_theta, best_score = 0, -1e9
    for theta in range(-80, 85, 5):
        right = norm(rodrigues(right0, up, theta))
        toward = np.cross(right, up)
        seps = [
            _screen(binder, ile_c, right, up),
            _screen(ile_c, hot, right, up),
        ]
        seps.extend(_screen(binder, xyz, right, up) for xyz in nag)
        front = min(float(np.dot(xyz - receptor, toward)) for xyz in nag)
        front = min(front, float(np.dot(ile_c - receptor, toward)))
        if front < 0.0:
            continue
        side = float(np.dot(binder - receptor, right))
        score = min(seps) + 0.12 * front + (1.4 if side > 0.0 else -6.0)
        if score > best_score:
            best_theta, best_score = theta, score
    print(f"  overview orbit {best_theta} deg", flush=True)
    origin = (d1 + d2) / 2.0
    right = norm(rodrigues(right0, up, best_theta))
    matrix = np.column_stack([right, up, norm(np.cross(right, up))])
    view = list(cmd.get_view())
    view[0:9] = matrix.flatten().tolist()
    view[12:15] = [float(origin[0]), float(origin[1]), float(origin[2])]
    cmd.set_view(view)
    cmd.zoom("c1 or g3 or ile_sph", buffer=3.6)
    view = list(cmd.get_view())
    view[15] = float(view[15]) - 30.0
    view[16] = float(view[16]) + 36.0
    cmd.set_view(view)
    view = ray_png(path, width, height)
    scale = px_per_angstrom(view, height)
    crop = crop_white(path, pad=18)
    shift = np.array([crop["dx"], crop["dy"]], dtype=float)

    def project_xyz(xyz: np.ndarray) -> list[float]:
        pix = project_points(np.asarray(xyz, dtype=float), view, width, height)[0] + shift
        return [float(pix[0]), float(pix[1])]

    boxes = []
    for key, number in (("salt", "1"), ("hot", "2")):
        points = []
        for row in views[key]:
            points.append(project_xyz(row["a"]["xyz"]))
            points.append(project_xyz(row["b"]["xyz"]))
        boxes.append({"num": number, "points": points})
    marks = []
    for mark in glycan_marks:
        pix = project_xyz(mark["xyz"])
        marks.append({"text": mark["name"], "x": pix[0], "y": pix[1], "color": GLYCAN})
    ile_pix = project_xyz(atom_xyz("c1 and chain A and resi 46 and name CB"))
    marks.append({"text": "Ile66", "x": ile_pix[0], "y": ile_pix[1], "color": WINE})
    print(f"  overview px/A {scale:.4f}  crop {crop['width']} x {crop['height']}", flush=True)
    return {
        "image": str(path),
        "width": crop["width"],
        "height": crop["height"],
        "px_per_A": float(scale),
        "boxes": boxes,
        "marks": marks,
        "glycan_A": glycan,
        "ile66_A": ile,
    }


def _leaflet(name: str = "leaflet") -> None:
    from pymol.cgo import CYLINDER

    tmd = np.asarray(cmd.get_coords("m and chain A+C and resi 240-266 and name CA"), dtype=float)
    center = tmd.mean(axis=0)
    center[2] = 0.0
    span = 78.0
    rgb = hex_rgb("#E4D3BC")
    obj = []
    for y in np.linspace(-16.0, 16.0, 7):
        start = center + np.array([-span, y, 0.0])
        stop = center + np.array([span, y, 0.0])
        obj.extend(
            [
                CYLINDER,
                float(start[0]), float(start[1]), 0.0,
                float(stop[0]), float(stop[1]), 0.0,
                0.42, *rgb, *rgb,
            ]
        )
    cmd.load_cgo(obj, name)
    cmd.set("cgo_transparency", 0.72, name)


def panel_membrane(path: Path, quality: dict, width: int, height: int) -> dict:
    print("Supplement: 9XEA membrane-anchored 2:2", flush=True)
    cmd.reinitialize()
    studio(quality)
    cmd.load(str(MEMBRANE_PDB), "m")
    cmd.remove("hydro")
    cmd.remove("solvent")
    pro = centroid("m and chain A+C and resi 240 and name CA")
    if abs(float(pro[2])) > 0.5:
        raise RuntimeError(f"Pro240 centroid z is {pro[2]:.3f}, expected the z = 0 leaflet")
    cmd.hide("everything", "m")
    cmd.show("cartoon", "m and polymer")
    cmd.show("surface", "m and polymer")
    paint("m and chain A+C and resi 21-239 and polymer", SLATE_SURF, SLATE_CART, 0.42)
    paint("m and chain A+C and resi 240-266 and polymer", SAND, SAND_DEEP, 0.35)
    paint("m and chain B+D and polymer", BIN_SURF, BIN_CART, 0.72)
    cmd.color(pymol_hex("#D9822B"), "m and chain A+C and resi 253")
    cmd.set("cartoon_transparency", 0.0, "m")
    _leaflet()
    up = np.array([0.0, 0.0, 1.0])
    left_b = centroid("m and chain B and name CA")
    right_b = centroid("m and chain D and name CA")
    lateral = right_b - left_b
    lateral[2] = 0.0
    right = norm(rodrigues(norm(lateral), up, 16.0))
    origin = np.array([float(pro[0]), float(pro[1]), 36.0])
    matrix = np.column_stack([right, up, norm(np.cross(right, up))])
    view = list(cmd.get_view())
    view[0:9] = matrix.flatten().tolist()
    view[12:15] = [float(origin[0]), float(origin[1]), float(origin[2])]
    cmd.set_view(view)
    cmd.zoom("m", buffer=7.2)
    view = list(cmd.get_view())
    view[15] = float(view[15]) - 50.0
    view[16] = float(view[16]) + 70.0
    cmd.set_view(view)
    view = ray_png(path, width, height)
    scale = px_per_angstrom(view, height)
    crop = crop_white(path, pad=14)
    shift = np.array([crop["dx"], crop["dy"]], dtype=float)
    tmd = np.asarray(cmd.get_coords("m and chain A+C and resi 236-244 and name CA"), dtype=float)
    horiz = (tmd - origin) @ right
    pad = 8.0
    p0 = origin + right * float(horiz.min() - pad)
    p1 = origin + right * float(horiz.max() + pad)
    p0[2] = 0.0
    p1[2] = 0.0
    z0 = project_points(np.stack([p0, p1]), view, width, height) + shift
    print(f"  membrane px/A {scale:.4f}", flush=True)
    return {
        "image": str(path),
        "width": crop["width"],
        "height": crop["height"],
        "px_per_A": float(scale),
        "z0": z0.tolist(),
    }


def fp(size: float, bold: bool = False):
    return fm.FontProperties(fname=LATO_B if bold else LATO, size=size)


def _open_image(path: str) -> np.ndarray:
    """Open PyMOL render as full-size uncropped RGBA with transparent exterior background."""
    from scipy import ndimage

    with Image.open(path) as image:
        arr = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
    if int(arr[:, :, 3].min()) < 32:
        return arr
    rgb = arr[:, :, :3].astype(np.float32)
    min_c = rgb.min(axis=2)
    max_diff = rgb.max(axis=2) - min_c
    near_white = (min_c >= 242.0) & (max_diff <= 14.0)
    labeled, _ = ndimage.label(near_white)
    b_lbls = set(np.unique(labeled[0, :]).tolist()) | set(np.unique(labeled[-1, :]).tolist()) | set(np.unique(labeled[:, 0]).tolist()) | set(np.unique(labeled[:, -1]).tolist())
    b_lbls.discard(0)
    ext_bg = np.isin(labeled, list(b_lbls)) if b_lbls else np.zeros(rgb.shape[:2], dtype=bool)
    edge_band = ndimage.binary_dilation(ext_bg, iterations=2) & (~ext_bg)
    alpha = np.ones(rgb.shape[:2], dtype=np.float32)
    alpha[ext_bg] = 0.0
    if edge_band.any():
        a_edge = np.clip((255.0 - rgb[edge_band]).max(axis=1) / 26.0, 0.0, 1.0)
        alpha[edge_band] = a_edge
        rgb[edge_band] = np.clip((rgb[edge_band] - (1.0 - a_edge[:, None]) * 255.0) / np.maximum(a_edge[:, None], 0.08), 0.0, 255.0)
    out = np.empty_like(arr)
    out[:, :, :3] = np.round(rgb).astype(np.uint8)
    out[:, :, 3] = np.round(alpha * 255.0).astype(np.uint8)
    return out


def content_mask(image: np.ndarray, thresh: int = 248) -> np.ndarray:
    if image.ndim == 3 and image.shape[2] == 4 and int(image[:, :, 3].min()) < 32:
        return image[:, :, 3] > 12
    return np.any(image[:, :, :3] < int(thresh), axis=2)


def content_edge(mask: np.ndarray, y: float, side: str) -> float:
    height, width = mask.shape
    yy = int(np.clip(round(y), 0, height - 1))
    y0, y1 = max(0, yy - 18), min(height, yy + 19)
    band = mask[y0:y1].any(axis=0)
    xs = np.flatnonzero(band)
    if len(xs) == 0:
        return 0.0 if side == "left" else float(width - 1)
    return float(xs[0] if side == "left" else xs[-1])


def text_width_data(ax, text: str, fontsize: float) -> float:
    artist = ax.text(0.0, 0.0, text, fontsize=fontsize, fontproperties=fp(fontsize))
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    box = artist.get_window_extent(renderer)
    artist.remove()
    p0 = ax.transData.inverted().transform((0.0, 0.0))
    p1 = ax.transData.inverted().transform((box.width, 0.0))
    return abs(float(p1[0] - p0[0]))


def _heading(ax, letter: str, title: str) -> None:
    ax.text(
        0.0, 1.018, letter,
        transform=ax.transAxes,
        fontproperties=fp(20.5, bold=True),
        color=INK, ha="left", va="bottom", clip_on=False,
    )
    ax.annotate(
        title,
        xy=(0.0, 1.018),
        xycoords=ax.transAxes,
        xytext=(30, 1.2),
        textcoords="offset points",
        fontproperties=fp(15.2, bold=True),
        color=INK, ha="left", va="bottom", annotation_clip=False,
    )


def _spread_ys(ys: list[float], gap: float, y0: float, y1: float) -> list[float]:
    if not ys:
        return []
    order = list(np.argsort(ys))
    placed = [float(ys[i]) for i in order]
    for _ in range(12):
        for index in range(1, len(placed)):
            floor = placed[index - 1] + gap
            if placed[index] < floor:
                placed[index] = floor
        overflow = placed[-1] - y1
        if overflow > 0:
            placed = [value - overflow for value in placed]
        underflow = y0 - placed[0]
        if underflow > 0:
            placed = [value + underflow for value in placed]
    out = [0.0] * len(ys)
    for index, src in enumerate(order):
        out[src] = placed[index]
    return out


REC_LBL_COL = "#92400E"
BIN_LBL_COL = "#0B4F6C"
REC_PIN_COL = "#D97706"
BIN_PIN_COL = "#0E7490"
HOT_BG = "#FEF3C7"
HOT_EDGE = "#D97706"
HOT_TXT = "#78350F"


# Curated literature-style direct callout layout on v2_assets pocket renders:
# Each entry maps residue text -> (label_x, label_y, ha, target_x, target_y)
V2_RESIDUE_CALLOUTS = {
    "B": {
        # Receptor (IL-7Ra, amber sticks)
        "Thr104": (470.0, 685.0, "right", 756.0, 704.0),
        "Asp102": (1085.0, 560.0, "left", 896.0, 668.0),
        "Gly55":  (1195.0, 150.0, "right", 1402.0, 234.0),
        # Binder (Lead C1, teal sticks)
        "Lys93":  (635.0, 965.0, "right", 838.0, 854.0),
        "Gln65":  (1915.0, 235.0, "left", 1612.0, 272.0),
    },
    "C": {
        # Receptor (IL-7Ra, amber sticks + golden triad pocket)
        "Phe79":  (285.0, 330.0, "right", 726.0, 342.0),
        "Leu80":  (285.0, 595.0, "right", 806.0, 590.0),
        "Val58":  (285.0, 888.0, "right", 782.0, 888.0),
        "Leu81":  (815.0, -24.0, "center", 1026.0, 338.0),
        "Tyr139": (1955.0, 375.0, "left", 1378.0, 442.0),
        # Binder (Lead C1, teal sticks)
        "Ala8":   (420.0, 1082.0, "right", 814.0, 1081.0),
        "Asn16":  (1265.0, -24.0, "center", 1114.0, 486.0),
        "Val20":  (1955.0, 185.0, "left", 1514.0, 224.0),
        "Leu17":  (1955.0, 565.0, "left", 1606.0, 529.0),
    },
    "C42": {
        # Clockwise radial placement around pocket center (zero crossings)
        "Tyr139": (115.0, 455.0, "right",  515.0, 492.0),
        "Lys138": (325.0, 135.0, "right",  644.0, 273.0),
        "Glu44":  (835.0, 38.0,  "center", 796.0, 243.0),
        "Arg45":  (1085.0, 62.0, "center", 770.0, 492.0),
        "Val58":  (1325.0, 175.0, "left",  893.0, 625.0),
        "Glu59":  (1495.0, 355.0, "left",  1082.0, 485.0),
        "Asp4":   (1595.0, 685.0, "left",  1152.0, 686.0),
        "Asn7":   (1525.0, 935.0, "left",  1006.0, 890.0),
        "Leu57":  (1045.0, 1155.0, "center", 916.0, 814.0),
        "Asn42":  (665.0, 1155.0, "center", 826.0, 731.0),
        "Leu80":  (215.0, 845.0, "right",  694.0, 795.0),
    },
}

# Curated polar contact distance callouts: bond name -> (label_x, label_y)
V2_BOND_CALLOUTS = {
    "B": {
        "A:102:OD2-B:93:NZ": (1005.0, 780.0),
        "A:104:OG1-B:93:NZ": (675.0, 800.0),
        "A:55:O-B:65:NE2":   (1498.0, 365.0),
    },
    "C": {
        "A:81:N-B:16:OD1":   (1175.0, 225.0),
        "A:79:O-B:16:ND2":   (1035.0, 655.0),
    },
    "C42": {
        "A:138:NZ-B:44:OE1": (685.0, 155.0),
        "A:59:N-B:4:OD1":    (1315.0, 560.0),
        "A:80:O-B:42:ND2":   (435.0, 985.0),
        "A:57:O-B:7:ND2":    (1285.0, 1055.0),
    },
}


def draw_v2_pocket_annotations(
    ax,
    key: str,
    residues: list[dict],
    bonds: list[dict],
    res_fontsize: float = 17.5,
    dist_fontsize: float = 16.2,
) -> None:
    """Literature-standard direct-to-sidechain pointers & crisp H-bond distances."""
    res_map = V2_RESIDUE_CALLOUTS[key]
    bond_map = V2_BOND_CALLOUTS[key]
    stroke_fx = [pe.withStroke(linewidth=4.2, foreground="white")]

    text_artists = []
    leader_segs = []

    for row in residues:
        name = row["text"]
        if name not in res_map:
            continue
        lx, ly, ha, tx, ty = res_map[name]
        is_rec = row["side"] == "rec"
        is_hot = bool(row.get("is_hot", False))
        pin_col = REC_PIN_COL if is_rec else BIN_PIN_COL
        txt_col = HOT_TXT if is_hot else (REC_LBL_COL if is_rec else BIN_LBL_COL)

        disp_name = f"{name}*" if is_hot else name
        bbox_kw = None
        if is_hot:
            bbox_kw = dict(
                boxstyle="round,pad=0.22,rounding_size=0.30",
                facecolor=HOT_BG,
                edgecolor=HOT_EDGE,
                linewidth=1.25,
            )

        art = ax.text(
            lx, ly, disp_name,
            fontproperties=fp(res_fontsize, bold=True),
            color=txt_col, ha=ha, va="center",
            bbox=bbox_kw, zorder=9, clip_on=False,
        )
        if not is_hot:
            art.set_path_effects(stroke_fx)
        text_artists.append((f"res:{name}", art))

    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    inv = ax.transData.inverted()

    for (tag, art), row in zip(text_artists, [r for r in residues if r["text"] in res_map]):
        name = row["text"]
        lx, ly, ha, tx, ty = res_map[name]
        is_rec = row["side"] == "rec"
        pin_col = REC_PIN_COL if is_rec else BIN_PIN_COL

        ext = art.get_window_extent(renderer)
        d0 = inv.transform((ext.x0, ext.y0))
        d1 = inv.transform((ext.x1, ext.y1))
        x_min, x_max = min(d0[0], d1[0]), max(d0[0], d1[0])
        y_min, y_max = min(d0[1], d1[1]), max(d0[1], d1[1])

        if ha == "right":
            sx, sy = x_max + 10.0, 0.5 * (y_min + y_max)
        elif ha == "left":
            sx, sy = x_min - 10.0, 0.5 * (y_min + y_max)
        else:
            sx = 0.5 * (x_min + x_max)
            sy = max(y_min, y_max) + 8.0 if ty > ly else min(y_min, y_max) - 8.0

        dx, dy = tx - sx, ty - sy
        dist = float(np.hypot(dx, dy)) or 1.0
        ux, uy = dx / dist, dy / dist
        ex, ey = tx - ux * 10.0, ty - uy * 10.0

        ax.plot(
            [sx, ex], [sy, ey],
            color="white", lw=3.2, alpha=0.86, solid_capstyle="round", zorder=6,
        )
        ax.plot(
            [sx, ex], [sy, ey],
            color=pin_col, lw=1.45, alpha=0.92, solid_capstyle="round", zorder=7,
        )
        ax.scatter(
            [ex], [ey], s=22, facecolor=pin_col, edgecolor="white", linewidth=0.9, zorder=8,
        )
        leader_segs.append((name, (sx, sy), (ex, ey)))

    for bond in bonds:
        bname = bond["name"]
        if bname not in bond_map:
            continue
        bx, by = bond_map[bname]
        mx = 0.5 * (float(bond["x1"]) + float(bond["x2"]))
        my = 0.5 * (float(bond["y1"]) + float(bond["y2"]))

        bart = ax.text(
            bx, by, bond["label"],
            fontproperties=fp(dist_fontsize, bold=True),
            color=DASH, ha="center", va="center",
            bbox=dict(
                boxstyle="round,pad=0.16,rounding_size=0.25",
                facecolor=(1.0, 1.0, 1.0, 0.93),
                edgecolor="#CBD5E1",
                linewidth=0.85,
            ),
            zorder=9, clip_on=False,
        )
        text_artists.append((f"bond:{bname}", bart))

        ax.figure.canvas.draw()
        ext = bart.get_window_extent(renderer)
        d0 = inv.transform((ext.x0, ext.y0))
        d1 = inv.transform((ext.x1, ext.y1))
        pw = abs(float(d1[0] - d0[0]))
        ph = abs(float(d1[1] - d0[1]))
        dx, dy = bx - mx, by - my
        dr = float(np.hypot(dx, dy)) or 1.0
        stop_r = max(12.0, dr - 0.52 * max(pw * abs(dx / dr), ph * abs(dy / dr)) - 8.0)
        if dr > 48.0 and stop_r > 16.0:
            ux, uy = dx / dr, dy / dr
            ax.plot(
                [mx, mx + ux * stop_r], [my, my + uy * stop_r],
                color="white", lw=2.8, alpha=0.85, solid_capstyle="round", zorder=6,
            )
            ax.plot(
                [mx, mx + ux * stop_r], [my, my + uy * stop_r],
                color=DASH, lw=1.30, alpha=0.88, solid_capstyle="round", zorder=7,
            )
            ax.scatter([mx], [my], s=16, color=DASH, zorder=8)

    ax.figure.canvas.draw()
    exts = [(tag, a.get_window_extent(renderer)) for tag, a in text_artists]
    for i in range(len(exts)):
        for j in range(i + 1, len(exts)):
            t1, e1 = exts[i]
            t2, e2 = exts[j]
            if not (e1.x1 <= e2.x0 + 2.0 or e1.x0 >= e2.x1 - 2.0 or e1.y1 <= e2.y0 + 2.0 or e1.y0 >= e2.y1 - 2.0):
                raise RuntimeError(f"Label overlap in {key}: {t1} vs {t2}")
    for i in range(len(leader_segs)):
        for j in range(i + 1, len(leader_segs)):
            n1, p1, p2 = leader_segs[i]
            n2, q1, q2 = leader_segs[j]
            if _segments_cross(p1, p2, q1, q2):
                raise RuntimeError(f"Pointer lines cross in {key}: {n1} vs {n2}")


def _segments_cross(p1, p2, q1, q2) -> bool:
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) > (b[1] - a[1]) * (c[0] - a[0])
    return (ccw(p1, q1, q2) != ccw(p2, q1, q2)) and (ccw(p1, p2, q1) != ccw(p1, p2, q2))


def _seg_hits_rect(p1, p2, rect) -> bool:
    rx0, ry0, rx1, ry1 = rect
    for t in np.linspace(0.05, 0.95, 11):
        px = p1[0] + t * (p2[0] - p1[0])
        py = p1[1] + t * (p2[1] - p1[1])
        if rx0 <= px <= rx1 and ry0 <= py <= ry1:
            return True
    return False


def draw_distance_labels(ax, bonds: list[dict], img_w: int = 2400, img_h: int = 1090, image: np.ndarray | None = None, fontsize: float = 17.2) -> None:
    """Place large frameless white-halo distance callouts in clean open bays outside the stick cluster."""
    if not bonds:
        return
    stroke_fx = [pe.withStroke(linewidth=4.2, foreground="white")]
    probe = ax.text(
        0.0, 0.0, "3.9 \u00c5",
        fontproperties=fp(fontsize, bold=True),
        ha="center", va="center",
    )
    probe.set_path_effects(stroke_fx)
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    patch_ext = probe.get_window_extent(renderer)
    probe.remove()
    inv = ax.transData.inverted()
    d0 = inv.transform((patch_ext.x0, patch_ext.y0))
    d1 = inv.transform((patch_ext.x1, patch_ext.y1))
    pill_w = abs(float(d1[0] - d0[0])) + 10.0
    pill_h = abs(float(d1[1] - d0[1])) + 8.0
    pad_x, pad_y = 18.0, 14.0

    dark_mask = None
    if image is not None:
        # Sticks, spheres, dark cartoon ribbons, and dashes have min RGB channel < 175
        dark_mask = np.min(image[:, :, :3], axis=2) < 175

    atom_pts = []
    mid_pts = []
    bond_segs = []
    for b in bonds:
        p1 = (float(b["x1"]), float(b["y1"]))
        p2 = (float(b["x2"]), float(b["y2"]))
        atom_pts.append(p1)
        atom_pts.append(p2)
        mid_pts.append((0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])))
        bond_segs.append((p1, p2))

    crowd = []
    for idx, (mx, my) in enumerate(mid_pts):
        near = sum(1.0 / (25.0 + float(np.hypot(mx - ox, my - oy))) for j, (ox, oy) in enumerate(mid_pts) if j != idx)
        crowd.append((-near, idx))
    crowd.sort()

    placed_rects: list[tuple[float, float, float, float]] = []
    placed_leaders: list[tuple[tuple[float, float], tuple[float, float]]] = []
    placements: dict[int, tuple[float, float]] = {}

    angles = np.linspace(0.0, 2.0 * np.pi, 60, endpoint=False)
    radii = (118.0, 148.0, 180.0, 214.0, 250.0, 288.0, 328.0, 370.0, 415.0)

    for _neg_crowd, idx in crowd:
        bond = bonds[idx]
        x1, y1 = float(bond["x1"]), float(bond["y1"])
        x2, y2 = float(bond["x2"]), float(bond["y2"])
        mx, my = mid_pts[idx]
        dx, dy = x2 - x1, y2 - y1
        blen = float(np.hypot(dx, dy)) or 1.0
        ux, uy = dx / blen, dy / blen

        best_cost = float("inf")
        best_xy = None
        for r in radii:
            for ang in angles:
                tx = mx + r * float(np.cos(ang))
                ty = my + r * float(np.sin(ang))
                rx0 = tx - 0.5 * pill_w - pad_x
                ry0 = ty - 0.5 * pill_h - pad_y
                rx1 = tx + 0.5 * pill_w + pad_x
                ry1 = ty + 0.5 * pill_h + pad_y
                if rx0 < 20.0 or rx1 > float(img_w) - 20.0 or ry0 < 24.0 or ry1 > float(img_h) - 24.0:
                    continue
                if any(not (rx1 < ox0 or rx0 > ox1 or ry1 < oy0 or ry0 > oy1) for ox0, oy0, ox1, oy1 in placed_rects):
                    continue

                vx, vy = (tx - mx) / r, (ty - my) / r
                along_cos = abs(vx * ux + vy * uy)
                cost = r * 0.65 + along_cos * 24.0

                if dark_mask is not None:
                    ix0 = max(0, int(round(tx - 0.5 * pill_w - 6.0)))
                    ix1 = min(int(img_w), int(round(tx + 0.5 * pill_w + 6.0)))
                    iy0 = max(0, int(round(ty - 0.5 * pill_h - 6.0)))
                    iy1 = min(int(img_h), int(round(ty + 0.5 * pill_h + 6.0)))
                    if ix1 > ix0 and iy1 > iy0:
                        dark_frac = float(dark_mask[iy0:iy1, ix0:ix1].mean())
                        cost += 5400.0 * dark_frac

                for ax_p, ay_p in atom_pts:
                    if (tx - 0.5 * pill_w - 34.0) <= ax_p <= (tx + 0.5 * pill_w + 34.0) and (ty - 0.5 * pill_h - 30.0) <= ay_p <= (ty + 0.5 * pill_h + 30.0):
                        cost += 2200.0
                for j, (omx, omy) in enumerate(mid_pts):
                    if j != idx and (tx - 0.5 * pill_w - 28.0) <= omx <= (tx + 0.5 * pill_w + 28.0) and (ty - 0.5 * pill_h - 28.0) <= omy <= (ty + 0.5 * pill_h + 28.0):
                        cost += 1600.0
                for j, (bp1, bp2) in enumerate(bond_segs):
                    if _seg_hits_rect(bp1, bp2, (tx - 0.5 * pill_w - 8.0, ty - 0.5 * pill_h - 8.0, tx + 0.5 * pill_w + 8.0, ty + 0.5 * pill_h + 8.0)):
                        cost += 950.0
                for rect in placed_rects:
                    if _seg_hits_rect((mx, my), (tx, ty), rect):
                        cost += 1400.0
                for lp1, lp2 in placed_leaders:
                    if _segments_cross((mx, my), (tx, ty), lp1, lp2):
                        cost += 1200.0

                if cost < best_cost:
                    best_cost = cost
                    best_xy = (tx, ty, rx0, ry0, rx1, ry1)

        if best_xy is None:
            raise RuntimeError(f"Could not place non-overlapping distance label for {bond['name']}")
        tx, ty, rx0, ry0, rx1, ry1 = best_xy
        placed_rects.append((rx0, ry0, rx1, ry1))
        placed_leaders.append(((mx, my), (tx, ty)))
        placements[idx] = (tx, ty)

    artists = []
    for idx, bond in enumerate(bonds):
        tx, ty = placements[idx]
        mx, my = mid_pts[idx]
        dist_r = float(np.hypot(tx - mx, ty - my))
        if dist_r > 42.0:
            ux_l = (tx - mx) / dist_r
            uy_l = (ty - my) / dist_r
            stop_r = max(14.0, dist_r - 0.46 * pill_w)
            ax.plot(
                [mx, mx + ux_l * stop_r], [my, my + uy_l * stop_r],
                color=DASH, lw=1.35, alpha=0.82, solid_capstyle="round", zorder=6,
            )
            ax.scatter([mx], [my], s=16, color=DASH, zorder=6)
        art = ax.text(
            tx, ty, bond["label"],
            fontproperties=fp(fontsize, bold=True),
            color=DASH, ha="center", va="center", zorder=8, clip_on=False,
        )
        art.set_path_effects(stroke_fx)
        artists.append(art)

    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    exts = [a.get_window_extent(renderer) for a in artists]
    for i in range(len(exts)):
        for j in range(i + 1, len(exts)):
            e1, e2 = exts[i], exts[j]
            if not (e1.x1 <= e2.x0 + 1.0 or e1.x0 >= e2.x1 - 1.0 or e1.y1 <= e2.y0 + 1.0 or e1.y0 >= e2.y1 - 1.0):
                raise RuntimeError(f"Distance label overlap detected between bond {i} and bond {j}!")


def draw_scale_bar(ax, px_per_A: float, img_w: int, img_h: int) -> None:
    bar = 10.0 * float(px_per_A)
    y_line = float(img_h) + 22.0
    x0 = (float(img_w) - bar) / 2.0
    ax.plot([x0, x0 + bar], [y_line, y_line], color=INK, lw=2.5, solid_capstyle="butt", zorder=6)
    ax.text(
        x0 + bar / 2.0, y_line + 12.0, "10 \u00c5",
        fontproperties=fp(17.5, bold=True), color=INK, ha="center", va="top", zorder=6, clip_on=False,
    )


def show_molecule(ax, image: np.ndarray, pad_left: float, pad_right: float, band: float = 82.0, top_pad: float = 56.0) -> dict:
    img_h, img_w = image.shape[:2]
    ax.imshow(image, interpolation="lanczos")
    ax.set_axis_off()
    ax.set_facecolor("white")
    ax.set_xlim(-0.5 - pad_left, img_w - 0.5 + pad_right)
    ax.set_ylim(img_h - 0.5 + band, -0.5 - top_pad)
    ax.set_aspect("equal", adjustable="box")
    return {"left": pad_left, "right": pad_right, "band": band}


def draw_zoom_boxes(ax, boxes: list[dict], img_w: int, img_h: int) -> None:
    prepared = []
    for box in boxes:
        pts = np.asarray(box["points"], dtype=float)
        if box["num"] == "1" and len(pts) >= 4:
            # Anchor Box 1 on the primary Asp102/Thr104--Lys93 lower polar clamp so it does not span across Box 2
            med_y = float(np.median(pts[:, 1]))
            lower_pts = pts[pts[:, 1] >= med_y - 18.0]
            if len(lower_pts) >= 2:
                pts = lower_pts
        pad = 28.0
        x0, y0 = pts.min(axis=0) - pad
        x1, y1 = pts.max(axis=0) + pad
        if x1 - x0 < 72:
            mid = 0.5 * (x0 + x1)
            x0, x1 = mid - 36.0, mid + 36.0
        if y1 - y0 < 72:
            mid = 0.5 * (y0 + y1)
            y0, y1 = mid - 36.0, mid + 36.0
        x0 = float(np.clip(x0, 4, img_w - 44))
        x1 = float(np.clip(x1, x0 + 44, img_w - 4))
        y0 = float(np.clip(y0, 4, img_h - 44))
        y1 = float(np.clip(y1, y0 + 44, img_h - 4))
        prepared.append({**box, "x0": x0, "y0": y0, "x1": x1, "y1": y1})

    prepared_sorted = sorted(prepared, key=lambda b: 0.5 * (float(b["y0"]) + float(b["y1"])))
    if len(prepared_sorted) >= 2:
        top_b, bot_b = prepared_sorted[0], prepared_sorted[1]
        if top_b["y1"] > bot_b["y0"] - 18.0:
            sep = 0.5 * (top_b["y1"] + bot_b["y0"])
            top_b["y1"] = sep - 9.0
            bot_b["y0"] = sep + 9.0

    for rank, box in enumerate(prepared_sorted):
        ax.add_patch(
            Rectangle(
                (box["x0"], box["y0"]),
                box["x1"] - box["x0"],
                box["y1"] - box["y0"],
                fill=False,
                linestyle=(0, (3.2, 2.2)),
                edgecolor=BOX_EDGE,
                linewidth=1.9,
                zorder=5,
            )
        )
        cy = 0.5 * (box["y0"] + box["y1"])
        bx, by = box["x0"] - 36.0, cy
        badge = Circle(
            (bx, by),
            34.0,
            facecolor="white",
            edgecolor=BOX_EDGE,
            linewidth=1.8,
            zorder=9,
        )
        ax.add_patch(badge)
        ax.text(
            bx, by, box["num"],
            fontproperties=fp(16.2, bold=True),
            color=INK, ha="center", va="center", zorder=10,
        )


def draw_margin_marks(ax, marks: list[dict], mask: np.ndarray, img_w: int, img_h: int, gutter: dict) -> None:
    fontsize = 14.6
    left = [row for row in marks if row["x"] <= img_w * 0.5]
    right = [row for row in marks if row["x"] > img_w * 0.5]
    if not left or not right:
        pool = sorted(marks, key=lambda row: row["y"])
        left, right = pool[::2], pool[1::2]
    for side, group in (("left", left), ("right", right)):
        ys = _spread_ys([float(row["y"]) for row in group], 56.0, 28.0, float(img_h) - 28.0)
        for row, y in zip(group, ys):
            width = text_width_data(ax, row["text"], fontsize)
            atom_y = float(row["y"])
            if side == "left":
                text_x = -float(gutter["left"]) + 8.0 + width
                ha = "right"
                edge = content_edge(mask, atom_y, "left")
                x_text_edge = text_x + 10.0
                x_mol = edge - 5.0
            else:
                text_x = float(img_w) + float(gutter["right"]) - 8.0 - width
                ha = "left"
                edge = content_edge(mask, atom_y, "right")
                x_text_edge = text_x - 10.0
                x_mol = edge + 5.0
            ax.plot([x_text_edge, x_mol], [atom_y, atom_y], color=HAIR, lw=1.5, solid_capstyle="butt", zorder=5)
            if abs(y - atom_y) > 2.0:
                ax.plot([x_text_edge, x_text_edge], [y, atom_y], color=HAIR, lw=1.5, solid_capstyle="butt", zorder=5)
            ax.text(
                text_x, y, row["text"],
                fontproperties=fp(fontsize, bold=True),
                color=row["color"], ha=ha, va="center", zorder=6, clip_on=False,
            )


def legend_bar(fig, ax) -> None:
    """Clean horizontal material swatch legend right below Panels A-C."""
    fig.canvas.draw()
    items = [
        ("swatch", SLATE_SURF, "#475569", "IL-7R\u03b1"),
        ("swatch", BIN_CART, "#0B3E73", "Lead C1"),
        ("swatch", REC_PIN_COL, "#92400E", "IL-7R\u03b1 sidechains"),
        ("swatch", BIN_PIN_COL, "#0B4F6C", "C1 sidechains"),
        ("swatch", HOT_BG, HOT_EDGE, "Hotspot triad (*)"),
        ("dash", DASH, DASH, "H-bond / salt bridge"),
        ("swatch", GLYCAN, "#4C1D95", "N-glycan"),
    ]
    x = 0.022
    y = 0.500
    for kind, color, edge_col, text in items:
        if kind == "swatch":
            fig.patches.append(
                Rectangle(
                    (x, y), 0.015, 0.012,
                    transform=fig.transFigure,
                    facecolor=color, edgecolor=edge_col, linewidth=0.9, zorder=5, clip_on=False,
                )
            )
            x += 0.020
        else:
            fig.add_artist(
                Line2D(
                    [x, x + 0.022], [y + 0.006, y + 0.006],
                    transform=fig.transFigure, color=color, linewidth=2.1,
                    linestyle=(0, (2.6, 1.5)), solid_capstyle="butt", zorder=5,
                )
            )
            x += 0.026
        txt = fig.text(x, y + 0.006, text, fontproperties=fp(10.5, bold=True), color=INK, ha="left", va="center", zorder=5)
        fig.canvas.draw()
        ext = txt.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        x = float(ext.x1) + 0.016


def _read_dcd_heavy(dcd_path: Path) -> np.ndarray:
    data = dcd_path.read_bytes()
    pos = 0

    def rec() -> bytes:
        nonlocal pos
        (nb,) = struct.unpack_from("<i", data, pos)
        pos += 4
        blob = data[pos : pos + nb]
        pos += nb
        (end,) = struct.unpack_from("<i", data, pos)
        pos += 4
        if nb != end:
            raise RuntimeError("Invalid DCD frame")
        return blob

    hdr = rec()
    nframes = struct.unpack("<21i", hdr)[1]
    rec()
    natom = struct.unpack("<i", rec()[:4])[0]
    xyz = np.empty((nframes, natom, 3), dtype=np.float32)
    for f in range(nframes):
        rec()
        xyz[f, :, 0] = np.frombuffer(rec(), dtype="<f4")
        xyz[f, :, 1] = np.frombuffer(rec(), dtype="<f4")
        xyz[f, :, 2] = np.frombuffer(rec(), dtype="<f4")
    return xyz


def _despine_q(ax, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.spines["left"].set_linewidth(1.25)
    ax.spines["bottom"].set_linewidth(1.25)
    ax.tick_params(direction="out", length=3.8, width=1.1, colors=INK, labelsize=11.0)
    if grid:
        ax.grid(True, color="#E2E8F0", alpha=0.58, linewidth=0.70, zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def _qheading(ax, letter: str, title: str, x_let: float = -0.14, y: float = 1.07) -> None:
    ax.text(
        x_let, y, letter,
        transform=ax.transAxes, fontproperties=fp(19.5, bold=True),
        color=INK, ha="left", va="baseline", clip_on=False,
    )
    ax.text(
        0.0, y, title,
        transform=ax.transAxes, fontproperties=fp(13.2, bold=True),
        color=INK, ha="left", va="baseline", clip_on=False,
    )


def _draw_bottom_quant_panels(fig, meta: dict) -> None:
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from scipy.stats import gaussian_kde

    # ------------------------------------------------------------------
    # Tier 2 (Asymmetric 53% : 47%): Dual-Encoded MD Bubble Contact Matrix (D)
    #                                + 2D Boltzmann Free-Energy Landscape (E)
    # ------------------------------------------------------------------
    gs_t2 = fig.add_gridspec(
        1, 2,
        width_ratios=[1.14, 1.00],
        left=0.072, right=0.975, top=0.452, bottom=0.258,
        wspace=0.26,
    )

    # Load 500-frame explicit-solvent MD trajectory of Lead C1 once for both D and E
    c1_id = "boltz2_core_L96_b011_r0__mpnn_surf_6"
    dry_pdb = PORT / f"p1_md_openmm/{c1_id}/{c1_id}_dry.pdb"
    dcd_file = PORT / f"p1_md_openmm/{c1_id}/{c1_id}_prod.dcd"
    xyz_md = _read_dcd_heavy(dcd_file)[1:]  # 500 production frames

    rec_res_list = [55, 58, 79, 80, 81, 102, 104, 139]
    bin_res_list = [8, 13, 16, 17, 20, 62, 65, 93]
    rec_md_idx: dict[int, list[int]] = {r: [] for r in rec_res_list}
    bin_md_idx: dict[int, list[int]] = {b: [] for b in bin_res_list}
    bin_all_heavy: list[int] = []

    atom_i = 0
    with dry_pdb.open() as fh:
        for line in fh:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            elem = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
            ch = line[21]
            resi = int(line[22:26])
            if elem != "H":
                if ch == "A" and resi in rec_md_idx:
                    rec_md_idx[resi].append(atom_i)
                elif ch == "B":
                    bin_all_heavy.append(atom_i)
                    if resi in bin_md_idx:
                        bin_md_idx[resi].append(atom_i)
            atom_i += 1

    # --- Panel D: Dual-Encoded Static Distance + 10 ns MD Occupancy Bubble Matrix ---
    gs_d = gs_t2[0, 0].subgridspec(1, 2, width_ratios=[1.0, 0.042], wspace=0.05)
    ax_d = fig.add_subplot(gs_d[0, 0])
    cax_d = fig.add_subplot(gs_d[0, 1])

    atoms = [a for a in read_atoms(C1_PDB) if a["elem"] != "H"]
    rec_names = []
    for r_id in rec_res_list:
        rn = next(a["resn"] for a in atoms if a["chain"] == "A" and a["resi"] == r_id)
        star = "*" if r_id in HOT_RES else ""
        rec_names.append(f"{AA.get(rn, rn)}{r_id}{star}")

    bin_names = []
    for b_id in bin_res_list:
        bn = next(a["resn"] for a in atoms if a["chain"] == "B" and a["resi"] == b_id)
        bin_names.append(f"{AA.get(bn, bn)}{b_id}")

    dist_mat = np.full((len(rec_res_list), len(bin_res_list)), 6.5, dtype=float)
    occ_mat = np.zeros((len(rec_res_list), len(bin_res_list)), dtype=float)
    polar_hit = np.zeros_like(dist_mat, dtype=bool)

    for i_r, r_id in enumerate(rec_res_list):
        ra = [a for a in atoms if a["chain"] == "A" and a["resi"] == r_id]
        r_xyz = np.stack([a["xyz"] for a in ra])
        rmd = xyz_md[:, rec_md_idx[r_id], :]
        for j_b, b_id in enumerate(bin_res_list):
            ba = [a for a in atoms if a["chain"] == "B" and a["resi"] == b_id]
            b_xyz = np.stack([a["xyz"] for a in ba])
            dmin = float(np.linalg.norm(r_xyz[:, None, :] - b_xyz[None, :, :], axis=2).min())
            dist_mat[i_r, j_b] = dmin

            bmd = xyz_md[:, bin_md_idx[b_id], :]
            diff_md = rmd[:, :, None, :] - bmd[:, None, :, :]
            d_frames = np.sqrt((diff_md * diff_md).sum(axis=-1)).min(axis=(1, 2))
            occ_mat[i_r, j_b] = float((d_frames < 4.5).mean())

            rn_o = [a["xyz"] for a in ra if a["elem"] in ("N", "O")]
            bn_o = [a["xyz"] for a in ba if a["elem"] in ("N", "O")]
            if rn_o and bn_o:
                dp = float(np.linalg.norm(np.stack(rn_o)[:, None, :] - np.stack(bn_o)[None, :, :], axis=2).min())
                if dp <= 3.60:
                    polar_hit[i_r, j_b] = True

    cmap_d = LinearSegmentedColormap.from_list("contact_inv", ["#0B2545", "#1D4ED8", "#60A5FA", "#DBEAFE"])
    norm_d = Normalize(vmin=2.2, vmax=4.8)

    ax_d.set_facecolor("#F8FAFC")
    for k_line in range(9):
        ax_d.axhline(k_line - 0.5, color="white", lw=1.1, zorder=1)
        ax_d.axvline(k_line - 0.5, color="white", lw=1.1, zorder=1)

    xs_b, ys_b, sz_b, col_b, pol_b = [], [], [], [], []
    for i_r in range(len(rec_res_list)):
        for j_b in range(len(bin_res_list)):
            occ = occ_mat[i_r, j_b]
            val = dist_mat[i_r, j_b]
            if occ >= 0.04 or val <= 4.3:
                eff_occ = max(occ, 0.25 if val <= 4.2 else 0.0)
                xs_b.append(j_b)
                ys_b.append(i_r)
                sz_b.append(36.0 + 310.0 * eff_occ)
                col_b.append(np.clip(val, 2.2, 4.8))
                pol_b.append(bool(polar_hit[i_r, j_b]))

    sc_d = ax_d.scatter(
        xs_b, ys_b, s=sz_b, c=col_b, cmap=cmap_d, norm=norm_d,
        edgecolors=["#E69F00" if p else "#0F172A" for p in pol_b],
        linewidths=[1.8 if p else 0.7 for p in pol_b],
        zorder=4,
    )
    for xb, yb, val_c, is_p in zip(xs_b, ys_b, col_b, pol_b):
        if val_c <= 3.95:
            tag = f"{val_c:.1f}" + ("*" if is_p else "")
            ax_d.text(xb, yb, tag, fontproperties=fp(7.6, bold=True), color="white" if val_c < 3.6 else INK, ha="center", va="center", zorder=5)

    ax_d.set_xlim(-0.5, 7.5)
    ax_d.set_ylim(7.5, -0.5)
    ax_d.set_xticks(np.arange(len(bin_names)))
    ax_d.set_xticklabels(bin_names, rotation=32, ha="right", fontproperties=fp(9.2, bold=True), color=BIN_LBL_COL)
    ax_d.set_yticks(np.arange(len(rec_names)))
    ax_d.set_yticklabels(rec_names, fontproperties=fp(9.2, bold=True), color=REC_LBL_COL)
    ax_d.set_xlabel("Lead C1 interface residue (circle area = 10 ns MD occupancy)", fontproperties=fp(10.0, bold=True), color=INK)
    ax_d.set_ylabel("IL-7R\u03b1 pocket residue", fontproperties=fp(10.2, bold=True), color=INK)
    for sp in ax_d.spines.values():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(0.85)
    _qheading(ax_d, "D", "Atomic distance & MD occupancy matrix", x_let=-0.20, y=1.06)

    cb_d = fig.colorbar(sc_d, cax=cax_d)
    cax_d.grid(False)
    cb_d.outline.set_linewidth(0.75)
    cb_d.outline.set_edgecolor("#94A3B8")
    cb_d.ax.tick_params(labelsize=8.5)
    cb_d.set_label("Heavy-atom dist. (\u00c5)", fontproperties=fp(9.5, bold=True))

    # --- Panel E: 2D Boltzmann Conformational Free-Energy Landscape DeltaG (k_B T) ---
    gs_e = gs_t2[0, 1].subgridspec(2, 2, height_ratios=[0.18, 0.82], width_ratios=[0.83, 0.17], hspace=0.05, wspace=0.05)
    ax_et = fig.add_subplot(gs_e[0, 0])
    ax_em = fig.add_subplot(gs_e[1, 0], sharex=ax_et)
    ax_er = fig.add_subplot(gs_e[1, 1], sharey=ax_em)

    b_all = xyz_md[:, bin_all_heavy, :]
    # Coordinate 1: Mean minimum heavy-atom distance across the hydrophobic hotspot triad (V58*, L80*, Y139*)
    d_triad_parts = []
    for rh in (58, 80, 139):
        hc = xyz_md[:, rec_md_idx[rh], :]
        df_h = hc[:, :, None, :] - b_all[:, None, :, :]
        d_triad_parts.append(np.sqrt((df_h * df_h).sum(axis=-1)).min(axis=(1, 2)))
    x_triad = np.mean(np.vstack(d_triad_parts), axis=0)

    # Coordinate 2: Mean minimum heavy-atom distance across polar clamp & bidentate anchors (Asp102-Lys93 & Leu81-Asn16)
    d_clamp_parts = []
    for rp_id, bp_id in ((102, 93), (81, 16)):
        rc_p = xyz_md[:, rec_md_idx[rp_id], :]
        bc_p = xyz_md[:, bin_md_idx[bp_id], :]
        df_p = rc_p[:, :, None, :] - bc_p[:, None, :, :]
        d_clamp_parts.append(np.sqrt((df_p * df_p).sum(axis=-1)).min(axis=(1, 2)))
    y_clamp = np.mean(np.vstack(d_clamp_parts), axis=0)

    x_lo, x_hi = max(2.4, float(x_triad.min()) - 0.35), min(4.8, float(x_triad.max()) + 0.40)
    y_lo, y_hi = max(2.1, float(y_clamp.min()) - 0.35), min(4.7, float(y_clamp.max()) + 0.45)
    gx_e, gy_e = np.mgrid[x_lo:x_hi:90j, y_lo:y_hi:90j]
    kde_fe = gaussian_kde(np.vstack([x_triad, y_clamp]), bw_method=0.34)
    pz = kde_fe(np.vstack([gx_e.ravel(), gy_e.ravel()])).reshape(gx_e.shape)
    pz = np.maximum(pz / max(float(pz.max()), 1e-12), 1e-3)
    dg_kbt = -np.log(pz)  # Delta G / (k_B T), minimum = 0.0

    cmap_fe = LinearSegmentedColormap.from_list("boltz_fe", ["#0B2545", "#1D4ED8", "#38BDF8", "#BAE6FD", "#F8FAFC"])
    levels_fe = [0.0, 0.5, 1.0, 1.6, 2.3, 3.2, 4.2]
    ax_em.contourf(gx_e, gy_e, np.clip(dg_kbt, 0.0, 4.19), levels=levels_fe, cmap=cmap_fe, alpha=0.86, zorder=1)
    ax_em.contour(gx_e, gy_e, dg_kbt, levels=[0.5, 1.2, 2.2, 3.2], colors="#0F172A", linewidths=0.65, alpha=0.48, zorder=2)
    ax_em.scatter(x_triad[::2], y_clamp[::2], s=9, facecolor="white", edgecolor="#0F4D92", lw=0.45, alpha=0.65, zorder=3)

    min_idx = np.unravel_index(np.argmin(dg_kbt), dg_kbt.shape)
    mx_fe, my_fe = float(gx_e[min_idx]), float(gy_e[min_idx])
    ax_em.scatter([mx_fe], [my_fe], s=140, marker="*", facecolor="#E69F00", edgecolor="#0B2545", lw=1.1, zorder=6)
    t_well = ax_em.annotate(
        f"Native basin (< 1 kBT)\n({mx_fe:.2f} \u00c5, {my_fe:.2f} \u00c5)",
        xy=(mx_fe, my_fe), xytext=(14, 16), textcoords="offset points",
        fontproperties=fp(8.4, bold=True), color="#0B2545",
        arrowprops={"arrowstyle": "-", "lw": 0.9, "color": "#0B2545"}, zorder=7,
    )
    t_well.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])

    _despine_q(ax_em, grid=False)
    ax_em.tick_params(labelsize=9.2)
    ax_em.set_xlim(x_lo, x_hi)
    ax_em.set_ylim(y_lo, y_hi)
    ax_em.set_xlabel("Hotspot triad mean distance (\u00c5)", fontproperties=fp(10.2, bold=True), color=INK)
    ax_em.set_ylabel("Polar clamp mean dist. (\u00c5)", fontproperties=fp(10.2, bold=True), color=INK)

    xx_et = np.linspace(x_lo, x_hi, 120)
    det = gaussian_kde(x_triad, bw_method=0.32)(xx_et)
    ax_et.fill_between(xx_et, 0, det, color="#1D4ED8", alpha=0.30)
    ax_et.plot(xx_et, det, color="#0B2545", lw=1.2)
    ax_et.set_axis_off()
    _qheading(ax_et, "E", "10 ns MD free-energy landscape (\u0394G)", x_let=-0.18, y=1.24)

    yy_er = np.linspace(y_lo, y_hi, 120)
    der = gaussian_kde(y_clamp, bw_method=0.32)(yy_er)
    ax_er.fill_betweenx(yy_er, 0, der, color="#0284C7", alpha=0.30)
    ax_er.plot(der, yy_er, color="#0B2545", lw=1.2)
    ax_er.set_axis_off()

    # ------------------------------------------------------------------
    # Tier 3 (100% width, Asymmetric 38% : 62%): 3D 9XEA Membrane Cutaway
    #                                            + 300-Assembly Clearance (F)
    # ------------------------------------------------------------------
    gs_t3 = fig.add_gridspec(
        1, 2,
        width_ratios=[0.74, 1.20],
        left=0.055, right=0.975, top=0.205, bottom=0.036,
        wspace=0.14,
    )
    ax_fm = fig.add_subplot(gs_t3[0, 0])
    ax_fq = fig.add_subplot(gs_t3[0, 1])
    ax_fm.set_axis_off()

    mem_rgba = _open_image(meta["membrane"]["image"]).copy()
    mh, mw = mem_rgba.shape[:2]
    px_a = float(meta["membrane"]["px_per_A"])
    pad_l, pad_r = mw * 0.72, mw * 0.56
    z0 = np.asarray(meta["membrane"]["z0"], dtype=float)
    y_z0 = float(z0[:, 1].mean())
    y_in = min(float(mh - 4), y_z0 + 30.0 * px_a)

    # Draw lipid bilayer slab BEHIND transparent RGBA 9XEA transmembrane homodimer!
    slab_x0, slab_x1 = -pad_l * 0.32, mw + pad_r * 0.36
    ax_fm.add_patch(Rectangle((slab_x0, y_z0), slab_x1 - slab_x0, y_in - y_z0, facecolor="#F5E8D3", edgecolor="none", alpha=0.75, zorder=0))
    show_molecule(ax_fm, mem_rgba, pad_left=pad_l, pad_right=pad_r, band=16)
    ax_fm.plot([slab_x0, slab_x1], [y_z0, y_z0], color=SAND_DEEP, lw=1.6, ls=(0, (3.2, 1.6)), zorder=4)
    ax_fm.plot([slab_x0, slab_x1], [y_in, y_in], color="#C4A882", lw=1.1, ls=(0, (2.2, 1.8)), zorder=3)

    t_m1 = ax_fm.text(-pad_l * 0.94, mh * 0.22, "Bound C1\n(2:2)", fontproperties=fp(9.4, bold=True), color=BIN_CART, ha="left", va="center", zorder=6)
    t_m1.set_path_effects([pe.withStroke(linewidth=2.5, foreground="white")])
    t_m2 = ax_fm.text(-pad_l * 0.94, mh * 0.82, "9XEA TM\nhomodimer", fontproperties=fp(9.2, bold=True), color=SAND_DEEP, ha="left", va="center", zorder=6)
    t_m2.set_path_effects([pe.withStroke(linewidth=2.5, foreground="white")])

    b_mask = (mem_rgba[:, :, 3] > 30) & ((mem_rgba[:, :, 2].astype(int) - mem_rgba[:, :, 0].astype(int)) > 35)
    ys_bm = np.flatnonzero(b_mask.any(axis=1))
    y_c1_low = float(ys_bm[-1]) if len(ys_bm) else mh * 0.36
    x_br = mw + pad_r * 0.14
    ax_fm.add_patch(FancyArrowPatch((x_br, y_z0 - 2.0), (x_br, y_c1_low + 2.0), arrowstyle="<->", mutation_scale=10.5, lw=1.45, color=BIN_CART, zorder=6))
    ax_fm.text(x_br + 14.0, 0.5 * (y_z0 + y_c1_low), "+55.4 \u00c5", fontproperties=fp(9.6, bold=True), color=BIN_CART, ha="left", va="center", zorder=6)
    _qheading(ax_fm, "F", "Full-length 9XEA membrane homodimer placement & 300-assembly clearance", x_let=-0.11, y=1.06)

    # Right subpanel of F: 20 leads x 15 NMR states = 300 assemblies elevation intervals + KDE background
    _despine_q(ax_fq, grid=True)
    ax_fq.yaxis.grid(False)
    ax_fq.tick_params(labelsize=9.2)

    mem_tsv = PORT / "exp_9xea_tmd/9xea_membrane_summary_20.tsv"
    mem_rows = list(csv.DictReader(mem_tsv.open(), delimiter="\t"))
    mem_rows.sort(key=lambda r: float(r["min_binder_to_membrane_A_median"]))
    yf = np.arange(len(mem_rows))
    meds = np.array([float(r["min_binder_to_membrane_A_median"]) for r in mem_rows])
    mins = np.array([float(r["min_binder_to_membrane_A_min"]) for r in mem_rows])
    maxs = np.array([float(r["min_binder_to_membrane_A_max"]) for r in mem_rows])
    cids = [int(r["cluster_raw"]) for r in mem_rows]

    ax_fq.axvspan(-4.0, 0.0, color="#F5E8D3", alpha=0.85, zorder=0)
    ax_fq.axvline(0.0, color=SAND_DEEP, lw=1.5, ls=(0, (3.2, 1.6)), zorder=2)
    ax_fq.text(1.3, 1.0, "Outer leaflet (z = 0 \u00c5)", rotation=90, fontproperties=fp(8.8, bold=True), color=SAND_DEEP, ha="left", va="bottom")

    # Subtle filled envelope across [min, max] over the ranked 20 leads
    ax_fq.fill_betweenx(yf, mins, maxs, color="#DBEAFE", alpha=0.55, zorder=1)

    for i_m in range(len(mem_rows)):
        is_c1 = (cids[i_m] == 1)
        col_m = "#0F4D92" if is_c1 else "#475569"
        ax_fq.plot([mins[i_m], maxs[i_m]], [yf[i_m], yf[i_m]], color=col_m, lw=2.1 if is_c1 else 1.2, zorder=3)
        ax_fq.scatter(
            [meds[i_m]], [yf[i_m]],
            s=130 if is_c1 else 30,
            marker="*" if is_c1 else "o",
            facecolor="#0F4D92" if is_c1 else "#2563EB",
            edgecolor="#E69F00" if is_c1 else "white",
            linewidth=1.1 if is_c1 else 0.5,
            zorder=5 if is_c1 else 4,
        )
        if is_c1:
            ann_m = ax_fq.annotate(
                f"Lead C1 (+{meds[i_m]:.1f} \u00c5)",
                xy=(meds[i_m], yf[i_m]), xytext=(-14, -10), textcoords="offset points",
                fontproperties=fp(9.2, bold=True), color="#0F4D92", ha="right", va="top",
                arrowprops={"arrowstyle": "-", "lw": 0.9, "color": "#0F4D92"}, zorder=6,
            )
            ann_m.set_path_effects([pe.withStroke(linewidth=2.5, foreground="white")])

    ax_fq.set_xlim(-3.5, 65.0)
    ax_fq.set_ylim(-1.0, len(mem_rows))
    ax_fq.set_yticks([0, 9, 19])
    ax_fq.set_yticklabels(["1", "10", "20"], fontproperties=fp(9.2, bold=False))
    ax_fq.set_xlabel("Extracellular elevation above outer leaflet (\u00c5, 20 leads \u00d7 15 NMR states)", fontproperties=fp(10.2, bold=True), color=INK)
    ax_fq.set_ylabel("Ranked portfolio leads", fontproperties=fp(10.2, bold=True), color=INK)


def compose_main(meta: dict, out_png: Path, out_pdf: Path, dpi: int) -> None:
    f4p_style.apply_f4p_style("compact")
    plt.rcParams["axes.grid"] = False
    plt.rcParams["font.family"] = "Lato"
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi, facecolor="white")
    grid = fig.add_gridspec(
        2, 2,
        width_ratios=[0.36, 0.64],
        height_ratios=[1.0, 1.0],
        left=0.018, right=0.982, top=0.964, bottom=0.532,
        wspace=0.024, hspace=0.15,
    )
    ax_a = fig.add_subplot(grid[:, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 1])
    for ax in (ax_a, ax_b, ax_c):
        ax.set_axis_off()
        ax.patch.set_alpha(0.0)

    _heading(ax_a, "A", "Predicted C1\u2013IL-7R\u03b1 complex")
    _heading(ax_b, "B", "1   Polar salt-bridge & H-bond clamp")
    _heading(ax_c, "C", "2   Hydrophobic hotspot triad & H-bonds")

    hero = _open_image(meta["A"]["image"])
    gutter_a = show_molecule(ax_a, hero, pad_left=hero.shape[1] * 0.24, pad_right=hero.shape[1] * 0.22, band=92)
    mask_a = content_mask(hero)
    draw_zoom_boxes(ax_a, meta["A"]["boxes"], hero.shape[1], hero.shape[0])
    draw_margin_marks(ax_a, meta["A"]["marks"], mask_a, hero.shape[1], hero.shape[0], gutter_a)
    draw_scale_bar(ax_a, meta["A"]["px_per_A"], hero.shape[1], hero.shape[0])

    for ax, key in ((ax_b, "B"), (ax_c, "C")):
        image = _open_image(meta[key]["image"])
        pad = image.shape[1] * 0.068
        show_molecule(ax, image, pad_left=pad, pad_right=pad, band=92)
        draw_v2_pocket_annotations(
            ax, key, meta[key]["residues"], meta[key]["bonds"],
            res_fontsize=13.8, dist_fontsize=12.8,
        )
        draw_scale_bar(ax, meta[key]["px_per_A"], image.shape[1], image.shape[0])

    legend_bar(fig, ax_a)
    _draw_bottom_quant_panels(fig, meta)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, facecolor="white")
    fig.savefig(out_pdf, dpi=dpi, facecolor="white")
    plt.close(fig)


def _draw_aligned_fig_scale_bar(fig, ax, px_per_A: float, img_w: int, y_fig: float = 0.092) -> None:
    """Draw a 10 A scale bar at a shared figure-y baseline across side-by-side panels."""
    fig.canvas.draw()
    p0 = ax.transData.transform((0.0, 0.0))
    p1 = ax.transData.transform((10.0 * float(px_per_A), 0.0))
    pc = ax.transData.transform((0.5 * float(img_w), 0.0))
    inv_fig = fig.transFigure.inverted()
    w_fig = abs(float(inv_fig.transform(p1)[0] - inv_fig.transform(p0)[0]))
    xc_fig = float(inv_fig.transform(pc)[0])
    x0 = xc_fig - 0.5 * w_fig
    fig.add_artist(
        Line2D(
            [x0, x0 + w_fig], [y_fig, y_fig],
            transform=fig.transFigure, color=INK, lw=2.3, solid_capstyle="butt", zorder=6,
        )
    )
    fig.text(
        xc_fig, y_fig - 0.010, "10 \u00c5",
        fontproperties=fp(14.2, bold=True), color=INK, ha="center", va="top", zorder=6,
    )


def supp_legend_bar(fig) -> None:
    """Bottom legend & clearly separated per-panel MD summary bar."""
    fig.canvas.draw()
    items = [
        ("swatch", SLATE_SURF, "#475569", "IL-7R\u03b1"),
        ("swatch", BIN_CART, "#0B3E73", "C1 / C42"),
        ("swatch", HOT_BG, HOT_EDGE, "Hotspot triad (*)"),
        ("swatch", SAND, "#8C7355", "9XEA TM dimer"),
        ("dash", SAND_DEEP, SAND_DEEP, "Outer leaflet"),
    ]
    x = 0.018
    y = 0.018
    for kind, color, edge_col, text in items:
        if kind == "swatch":
            fig.patches.append(
                Rectangle(
                    (x, y), 0.013, 0.022,
                    transform=fig.transFigure,
                    facecolor=color, edgecolor=edge_col, linewidth=0.9, zorder=5, clip_on=False,
                )
            )
            x += 0.017
        else:
            fig.add_artist(
                Line2D(
                    [x, x + 0.020], [y + 0.011, y + 0.011],
                    transform=fig.transFigure, color=color, linewidth=2.0,
                    linestyle=(0, (2.8, 1.6)), solid_capstyle="butt", zorder=5,
                )
            )
            x += 0.024
        txt = fig.text(x, y + 0.011, text, fontproperties=fp(12.2, bold=True), color=INK, ha="left", va="center", zorder=5)
        fig.canvas.draw()
        ext = txt.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        x = float(ext.x1) + 0.014

    fig.add_artist(
        Line2D([x - 0.004, x - 0.004], [y + 0.001, y + 0.022], transform=fig.transFigure, color="#CBD5E1", lw=1.3, zorder=5)
    )
    fig.text(
        x + 0.005, y + 0.011,
        "A (C1): 90.9% MD contacts, \u0394ipTM 0.000  |  B (C42): 0.76 \u00c5 RMSD, 9.2 H-bonds, 3.9 salt bridges",
        fontproperties=fp(11.0, bold=False), color=MUTED, ha="left", va="center", zorder=5,
    )


def compose_supp(meta: dict, out_png: Path, out_pdf: Path, dpi: int) -> None:
    f4p_style.apply_f4p_style("compact")
    plt.rcParams["axes.grid"] = False
    plt.rcParams["font.family"] = "Lato"
    fig = plt.figure(figsize=(SUPP_W, SUPP_H), dpi=dpi, facecolor="white")
    grid = fig.add_gridspec(
        1, 2,
        width_ratios=[0.45, 0.55],
        left=0.018, right=0.985, top=0.905, bottom=0.115,
        wspace=0.040,
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    for ax in (ax_a, ax_b):
        ax.set_axis_off()
        ax.set_facecolor("white")
        ax.set_anchor("C")
    # Put headings on full-slot invisible axes so A and B share identical top baselines
    head_a = fig.add_subplot(grid[0, 0], frameon=False)
    head_b = fig.add_subplot(grid[0, 1], frameon=False)
    for h_ax in (head_a, head_b):
        h_ax.set_axis_off()
    _heading(head_a, "A", "C1 ectodomain placed on 9XEA TM dimer")
    _heading(head_b, "B", "Candidate C42 binding interface")

    membrane = _open_image(meta["membrane"]["image"]).copy()
    mh, mw = membrane.shape[:2]
    px_a = float(meta["membrane"]["px_per_A"])
    pad_l = mw * 0.84
    pad_r = mw * 0.66

    z0 = np.asarray(meta["membrane"]["z0"], dtype=float)
    y_z0 = float(z0[:, 1].mean())
    y_in = min(float(mh - 4), y_z0 + 30.0 * px_a)

    show_molecule(ax_a, membrane, pad_left=pad_l, pad_right=pad_r, band=24)
    mask_m = content_mask(membrane)

    slab_x0 = -pad_l * 0.30
    slab_x1 = mw + pad_r * 0.36
    ax_a.add_patch(
        Rectangle(
            (slab_x0, y_z0), slab_x1 - slab_x0, y_in - y_z0,
            facecolor="#F8EFE0", edgecolor="none", alpha=0.52, zorder=2,
        )
    )
    ax_a.plot([slab_x0, slab_x1], [y_z0, y_z0], color=SAND_DEEP, lw=2.0, ls=(0, (3.6, 1.8)), zorder=4)
    ax_a.plot([slab_x0, slab_x1], [y_in, y_in], color="#C4A882", lw=1.3, ls=(0, (2.2, 2.0)), zorder=3)
    ax_a.text(
        slab_x0 + 6.0, y_z0 - 10.0, "Outer leaflet (z = 0)",
        fontproperties=fp(12.6, bold=True), color=SAND_DEEP, ha="left", va="bottom", zorder=6,
    )

    anat = [
        (mh * 0.21, "Bound C1 (2:2)", BIN_CART),
        (mh * 0.47, "IL-7R\u03b1 ectodomain", SLATE_CART),
        (mh * 0.82, "9XEA TM dimer", SAND_DEEP),
    ]
    for y_at, label, col in anat:
        w_lbl = text_width_data(ax_a, label, 14.0)
        x_left = -pad_l + 14.0
        x_line_start = x_left + w_lbl + 14.0
        edge_x = content_edge(mask_m, y_at, "left")
        ax_a.plot([x_line_start, edge_x - 8.0], [y_at, y_at], color=HAIR, lw=1.45, solid_capstyle="round", zorder=5)
        ax_a.text(
            x_left, y_at, label,
            fontproperties=fp(14.0, bold=True), color=col, ha="left", va="center", zorder=6, clip_on=False,
        )

    b_mask = (membrane[:, :, 2].astype(int) - membrane[:, :, 0].astype(int)) > 35
    ys_b = np.flatnonzero(b_mask.any(axis=1))
    y_c1_low = float(ys_b[-1]) if len(ys_b) else mh * 0.36
    x_br = mw + pad_r * 0.16
    edge_c1 = content_edge(mask_m, y_c1_low, "right")
    ax_a.plot([edge_c1 + 8.0, x_br + 14.0], [y_c1_low, y_c1_low], color=BIN_CART, lw=1.2, ls=(0, (2.4, 1.6)), zorder=4)
    ax_a.add_patch(
        FancyArrowPatch(
            (x_br, y_z0 - 2.0), (x_br, y_c1_low + 2.0),
            arrowstyle="<->", mutation_scale=13, linewidth=1.7, color=BIN_CART, zorder=6,
        )
    )
    y_mid_br = 0.5 * (y_z0 + y_c1_low)
    ax_a.text(
        x_br + 18.0, y_mid_br - 12.0, "+55.4 \u00c5",
        fontproperties=fp(15.0, bold=True), color=BIN_CART, ha="left", va="bottom", zorder=6, clip_on=False,
    )
    ax_a.text(
        x_br + 18.0, y_mid_br + 6.0, "above outer\nleaflet",
        fontproperties=fp(12.4, bold=False), color=MUTED, ha="left", va="top", linespacing=1.15, zorder=6, clip_on=False,
    )

    pocket = _open_image(meta["C42"]["image"])
    pad = pocket.shape[1] * 0.115
    show_molecule(ax_b, pocket, pad_left=pad, pad_right=pad, band=24)
    draw_v2_pocket_annotations(
        ax_b, "C42", meta["C42"]["residues"], meta["C42"]["bonds"],
        res_fontsize=15.6, dist_fontsize=14.8,
    )

    _draw_aligned_fig_scale_bar(fig, ax_a, px_a, mw, y_fig=0.095)
    _draw_aligned_fig_scale_bar(fig, ax_b, meta["C42"]["px_per_A"], pocket.shape[1], y_fig=0.095)

    supp_legend_bar(fig)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=dpi, facecolor="white")
    fig.savefig(out_pdf, dpi=dpi, facecolor="white")
    plt.close(fig)


def _banned_tokens() -> tuple[str, ...]:
    parts = (
        ("509", "0"),
        ("sub", "agent"),
        ("Gro", "k"),
        ("Ast", "ra"),
        ("Cod", "ex"),
        ("Cur", "sor"),
        ("Venus", "G"),
        ("Net", "SolP"),
        ("Mat", "wings"),
        ("Aster", "fire"),
    )
    return tuple(left + right for left, right in parts)


def assert_english_source() -> None:
    source = Path(__file__).read_text(encoding="utf-8")
    for char in source:
        if "\u4e00" <= char <= "\u9fff":
            raise RuntimeError("Chinese character found in the figure script")
    for word in _banned_tokens():
        if word in source:
            raise RuntimeError("Forbidden token in the figure script")


def assert_outputs(png: Path, pdf: Path, width_in: float, height_in: float) -> None:
    if png.stat().st_size < 80_000 or pdf.stat().st_size < 40_000:
        raise RuntimeError(f"Figure file is unexpectedly small: {png.name}")
    raw = pdf.read_bytes().decode("latin1", errors="ignore")
    for char in raw:
        if "\u4e00" <= char <= "\u9fff":
            raise RuntimeError(f"Chinese character found in {pdf.name}")
    for word in _banned_tokens():
        if word in raw:
            raise RuntimeError(f"Forbidden token in {pdf.name}")
    expected = (int(round(width_in * 300)), int(round(height_in * 300)))
    with Image.open(png) as image:
        if image.size != expected:
            raise RuntimeError(f"Unexpected PNG size {image.size}, expected {expected}")
        print(
            f"  png {image.size[0]} x {image.size[1]} mode {image.mode} bytes {png.stat().st_size}",
            flush=True,
        )
    print(f"  pdf bytes {pdf.stat().st_size}", flush=True)


def _jsonable(value):
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def quality_for(preview: bool) -> dict:
    if preview:
        return {"aa": 0, "surf": 0, "cartoon": 6, "scale": 0.46}
    return {"aa": 1, "surf": 1, "cartoon": 12, "scale": 1.0}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--compose-only", action="store_true")
    parser.add_argument("--rerender-membrane", action="store_true")
    args = parser.parse_args()
    assert_english_source()
    quality = quality_for(args.preview)
    out_dir = REND / "preview" if args.preview else REND
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "fig2_atomic_layout.json"
    dpi = 120 if args.preview else 300

    c1_atoms = read_atoms(C1_PDB)
    c42_atoms = read_atoms(C42_PDB)
    views = c1_views(c1_atoms)
    c42_drawn = select_c42(c42_atoms)
    stats = load_performance()
    print_contacts(c1_atoms, views, c42_drawn)
    print(
        f"Metrics C1 ESM {stats['esm']:.3f}  ipAE {stats['ipae']:.2f}  "
        f"epi {100 * stats['epi1']:.1f}%  HB {stats['hb1']:.1f}  SB {stats['sb1']:.1f}  "
        f"9XEA +{stats['height']:.1f} A  delta ipTM {stats['delta']:.3f}",
        flush=True,
    )
    print(
        f"Metrics C42 fold {stats['fold42']:.2f} A  epi {100 * stats['epi42']:.1f}%  "
        f"HB {stats['hb42']:.1f}  SB {stats['sb42']:.1f}",
        flush=True,
    )

    if args.compose_only:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if args.rerender_membrane:
            scale = float(quality["scale"])
            meta["membrane"] = panel_membrane(out_dir / "panel_membrane.png", quality, int(1500 * scale), int(2200 * scale))
            meta_path.write_text(json.dumps(_jsonable(meta), indent=2), encoding="utf-8")
        meta["c1_metrics"] = c1_metric_lines(stats)
        meta["c42_metrics"] = c42_metric_lines(stats)
    else:
        scale = float(quality["scale"])
        paths = {
            "A": out_dir / "panel_a.png",
            "B": out_dir / "panel_b.png",
            "C": out_dir / "panel_c.png",
            "membrane": out_dir / "panel_membrane.png",
            "C42": out_dir / "panel_c42.png",
        }
        hero = panel_overview(paths["A"], quality, int(1500 * scale), int(2340 * scale), views)
        print("Rendering polar anchor", flush=True)
        panel_b = render_pocket(
            paths["B"], C1_PDB, views["salt"], c1_atoms, quality,
            int(2400 * scale), int(1090 * scale), POCKET_FOV_A,
        )
        print("Rendering hotspot core", flush=True)
        panel_c = render_pocket(
            paths["C"], C1_PDB, views["hot"], c1_atoms, quality,
            int(2400 * scale), int(1090 * scale), POCKET_FOV_A,
        )
        membrane = panel_membrane(paths["membrane"], quality, int(1500 * scale), int(2200 * scale))
        print("Rendering C42 pocket", flush=True)
        panel_c42 = render_pocket(
            paths["C42"], C42_PDB, c42_drawn, c42_atoms, quality,
            int(1500 * scale), int(1180 * scale), 22.0,
        )
        if abs(panel_b["px_per_A"] - panel_c["px_per_A"]) / panel_b["px_per_A"] > 0.01:
            raise RuntimeError(
                f"Pocket scales differ: B {panel_b['px_per_A']:.4f} C {panel_c['px_per_A']:.4f}"
            )
        meta = {
            "A": hero,
            "B": panel_b,
            "C": panel_c,
            "membrane": membrane,
            "C42": panel_c42,
            "c1_metrics": c1_metric_lines(stats),
            "c42_metrics": c42_metric_lines(stats),
            "layout": {
                "fig_in": [FIG_W, FIG_H],
                "width_ratios": list(WIDTH_RATIOS),
                "pocket_fov_A": POCKET_FOV_A,
                "note": "Stacked panoramic pockets. A tall side-by-side split cannot keep a 20 A vertical field and a left-center-right pocket in the same frame.",
            },
        }
        meta_path.write_text(json.dumps(_jsonable(meta), indent=2), encoding="utf-8")

    v2_coords_path = REND / "v2_assets/v2_pocket_coords.json"
    if v2_coords_path.exists():
        v2_meta = json.loads(v2_coords_path.read_text(encoding="utf-8"))
        for k in ("B", "C", "C42"):
            if k in v2_meta:
                meta[k] = v2_meta[k]

    if args.preview:
        png = out_dir / "fig2_preview.png"
        pdf = out_dir / "fig2_preview.pdf"
        supp_png = out_dir / "supp_preview.png"
        supp_pdf = out_dir / "supp_preview.pdf"
    else:
        png, pdf = FINAL_PNG, FINAL_PDF
        supp_png, supp_pdf = SUPP_PNG, SUPP_PDF
    print("Composing main figure", flush=True)
    compose_main(meta, png, pdf, dpi)
    print("Composing supplement", flush=True)
    compose_supp(meta, supp_png, supp_pdf, dpi)
    if not args.preview:
        assert_outputs(png, pdf, FIG_W, FIG_H)
        assert_outputs(supp_png, supp_pdf, SUPP_W, SUPP_H)
    for path in (png, pdf, supp_png, supp_pdf):
        print(f"  wrote {path}  {path.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    main()
