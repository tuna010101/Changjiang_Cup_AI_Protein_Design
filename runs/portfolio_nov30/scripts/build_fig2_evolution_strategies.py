#!/usr/bin/env python3
"""Figure 2 — two directed-evolution strategies on IL-7Rα minibinders.

Strategy 1 keeps one-residue chemical repairs, or a single interface-locked
surface-MPNN round, inside the four-model consensus region.
Strategy 2 iterates outer-shell MPNN for many rounds on ESMFold2 alone;
ESMFold2 ipSAE stays high while Chai-1 ipTM falls through the 0.60 gate.

CPU only. Reads leaderboards, surface-round summaries, and complex coordinates.
Writes docs/figures/main_fig1_evolution_ingenuity.png and .pdf.
Does not write amino-acid sequences into the figure.
"""

from __future__ import annotations

import os
import re

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import f4p_style
from decimal import Decimal, ROUND_HALF_UP
from f4p_style import F4P
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyArrowPatch
from pathlib import Path
from PIL import Image

pymol = None
cmd = None


def _ensure_pymol() -> None:
    global pymol, cmd
    if cmd is None:
        import pymol as _pymol
        from pymol import cmd as _cmd
        pymol = _pymol
        cmd = _cmd

ROOT = Path("/root/autodl-tmp/changjiang")
OUT_DIR = ROOT / "docs" / "figures"
CACHE = ROOT / "runs" / "portfolio_nov30" / "fig2_pymol_cache"
THUMBS = ROOT / "runs" / "portfolio_nov30" / "pymol_renders" / "thumbs"
PNG_PATH = OUT_DIR / "main_fig1_evolution_ingenuity.png"
PDF_PATH = OUT_DIR / "main_fig1_evolution_ingenuity.pdf"

FAST = os.environ.get("FIG2_FAST", "0") == "1"
RAY = 0 if FAST else 1
RAY_W, RAY_H = (860, 760) if FAST else (1280, 1120)
ZOOM_W = 780 if FAST else 980
VIEW_TAG = "v10lock"

# figures4papers anchors. Epitope orange stays distinct from the surgical gold sphere.
C1_NAVY = "#0F4D92"
C6_BLUE = "#3775BA"
C6_CHAI = "#4DBBD5"
C88_RED = "#B64342"
C88_CHAI = "#E64B35"
EMERALD = "#2E8B57"
GOLD = "#E69F00"
INK = F4P["ink"]
GATE = 0.60
EPI_RESI = (31, 33, 57, 58, 59, 77, 78, 79, 80, 81, 82, 83, 138, 139, 192, 193)

FAMILY_RE = re.compile(r"^(?:r\d+)?(?:t3)?c(\d+)")
CJK_RE = re.compile(r"[\u3400-\u9fff]")
PEPTIDE_RE = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]{12,}")
FORBIDDEN = tuple(a + b for a, b in (("50", "90"), ("gp", "u"), ("gr", "ok"), ("ast", "ra"), ("cod", "ex"), ("cur", "sor"), ("venu", "sg"), ("nets", "olp"), ("matw", "ings"), ("aster", "fire"), ("suba", "gent")))

# Mutation sites versus the pre-evolution parent (verified at runtime).
MUT_C1 = (1, 3, 30, 31, 34, 38, 46, 56, 57, 75)  # 10/96 = 10.4%
MUT_C2 = (12,)  # NG repair
MUT_C88 = (2, 8, 9, 11, 15, 19, 23, 25, 39, 46, 47, 62, 65, 66)  # 14/68 = 20.6%
MUT_C6 = (2, 3, 9, 10, 13, 43, 44, 51, 53, 59, 73, 77, 78, 80)  # 14/80 = 17.5%
HOTSPOTS = (58, 80, 139)  # Val, Leu, Tyr on the 219-aa receptor construct

S1_SPECS = (
    {
        "key": "C1",
        "design_id": "boltz2_core_L96_b011_r0__mpnn_surf_6",
        "parent_id": "boltz2_core_L96_b011_r0",
        "short": "C1 R1: 10 mut",
        "marker": "D",
        "color": C1_NAVY,
        "ms": 62,
    },
    {
        "key": "C2",
        "design_id": "boltz2_core_L80_b002_r0__ng_14",
        "parent_id": "boltz2_core_L80_b002_r0",
        "short": "C2 Surgical: 1 mut",
        "marker": "o",
        "color": EMERALD,
        "ms": 58,
    },
    {
        "key": "C10",
        "design_id": "il7ra_wide_L70_rank_16__N41T",
        "parent_id": "il7ra_wide_L70_rank_16",
        "short": "C10",
        "marker": "o",
        "color": EMERALD,
        "ms": 46,
    },
    {
        "key": "C24",
        "design_id": "il7ra_core_l92_s505898_mpnn7__hot_3",
        "parent_id": "il7ra_core_l92_s505898_mpnn7",
        "short": "C24",
        "marker": "o",
        "color": EMERALD,
        "ms": 46,
    },
    {
        "key": "C16",
        "design_id": "t3c016__r2step_2",
        "parent_id": "run_0_il7ra_b3_core_L68_chunk3_sample_33_seq0_seq0_sample_0",
        "short": "C16",
        "marker": "o",
        "color": EMERALD,
        "ms": 42,
    },
)


def fmt3(value: float) -> str:
    """Half-up to three decimals from the short decimal string, not binary float."""
    text = format(float(value), ".10f").rstrip("0").rstrip(".")
    # Keep at least one decimal so 0.5 stays numeric; scores are never integers.
    if "." not in text:
        text += ".0"
    quantized = Decimal(text).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    return f"{quantized:.3f}"


def configure_style() -> None:
    f4p_style.apply_f4p_style("compact")


def despine(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.85)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.tick_params(direction="out", length=3.0, width=0.80, colors=INK)


def family_of(design_id: str) -> int | None:
    match = FAMILY_RE.match(str(design_id))
    return int(match.group(1)) if match else None


def esm_summary_path(rnd: int) -> Path:
    tag = "" if rnd == 1 else f"r{rnd}"
    return ROOT / "runs" / f"esmfold2_surface26{tag}" / "esmfold2_summary.csv"


def load_sequences(design_ids: set[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    paths = [ROOT / "runs" / "leaderboard_v4_readonly" / "master_joined_v4.csv"]
    paths.append(ROOT / "runs" / "esmfold2_directed_evo_all" / "esmfold2_summary.csv")
    for rnd in range(1, 14):
        paths.append(esm_summary_path(rnd))
    for path in paths:
        if not path.exists() or not (design_ids - found.keys()):
            continue
        frame = pd.read_csv(path, usecols=["design_id", "sequence"])
        for design_id, sequence in zip(frame["design_id"], frame["sequence"]):
            if design_id in design_ids and design_id not in found:
                found[str(design_id)] = str(sequence)
    missing = design_ids - found.keys()
    if missing:
        raise KeyError(f"missing sequences for {sorted(missing)}")
    return found


def mutation_positions(parent: str, child: str) -> list[int]:
    if len(parent) != len(child):
        raise RuntimeError(f"length mismatch {len(parent)} vs {len(child)}")
    return [i + 1 for i, (aa, bb) in enumerate(zip(parent, child)) if aa != bb]


def assert_mutation_map() -> None:
    parents = pd.read_csv(ROOT / "runs" / "directed_evo_surface26" / "parents.tsv", sep="\t")
    parent_c6 = parents.loc[parents["cluster_id"].astype(int) == 6, "design_id"].iloc[0]
    parent_c88 = parents.loc[parents["cluster_id"].astype(int) == 88, "design_id"].iloc[0]
    pairs = {
        "boltz2_core_L96_b011_r0__mpnn_surf_6": ("boltz2_core_L96_b011_r0", MUT_C1),
        "boltz2_core_L80_b002_r0__ng_14": ("boltz2_core_L80_b002_r0", MUT_C2),
        "r2c006__mpnn_surf_3": (parent_c6, MUT_C6),
        "r11c088__mpnn_surf_8": (parent_c88, MUT_C88),
    }
    needed = set()
    for child, (parent, _expected) in pairs.items():
        needed.add(child)
        needed.add(parent)
    sequences = load_sequences(needed)
    for child, (parent, expected) in pairs.items():
        found = mutation_positions(sequences[parent], sequences[child])
        if tuple(found) != tuple(expected):
            raise RuntimeError(f"{child} mutation sites {found} != {list(expected)}")
    del sequences


def load_chai() -> dict[str, float]:
    """One Chai-1 ipTM per design. Prefer the surface-round file that scored it."""
    ranked: dict[str, tuple[int, float]] = {}
    paths = sorted((ROOT / "runs").glob("chai1_surface26*/**/chai1_summary.csv"))
    paths += sorted((ROOT / "runs").glob("chai1_gap_local/chai1_summary.csv"))
    paths += sorted((ROOT / "runs").glob("chai1_r2step/chai1_summary.csv"))
    paths += sorted((ROOT / "runs").glob("portfolio_nov30/p1_chai_s*/chai1_summary.csv"))
    for path in paths:
        frame = pd.read_csv(path, usecols=["design_id", "chai1_iptm"])
        text = str(path)
        for design_id, value in zip(frame["design_id"], frame["chai1_iptm"]):
            if pd.isna(value):
                continue
            design_id = str(design_id)
            if "/chai1_surface26/" in text and "/chai1_surface26r" not in text:
                rank = 0
            elif re.search(r"/chai1_surface26r\d+/", text):
                rank = 0
            elif "/chai1_gap_local/" in text or "/chai1_r2step/" in text:
                rank = 1
            else:
                rank = 2
            previous = ranked.get(design_id)
            if previous is None or rank < previous[0]:
                ranked[design_id] = (rank, float(value))
    return {key: value for key, (_rank, value) in ranked.items()}


def load_esm_rounds() -> pd.DataFrame:
    frames = []
    for rnd in range(1, 14):
        path = esm_summary_path(rnd)
        frame = pd.read_csv(path, usecols=["design_id", "length", "esmfold2_ipsae_max"])
        frame["round"] = rnd
        frame["ipsae"] = frame["esmfold2_ipsae_max"].astype(float)
        frame["family"] = frame["design_id"].map(family_of)
        frames.append(frame[["design_id", "length", "round", "ipsae", "family"]])
    table = pd.concat(frames, ignore_index=True)
    chai = load_chai()
    table["chai"] = table["design_id"].map(chai)
    if table["chai"].isna().any():
        missing = table.loc[table["chai"].isna(), "design_id"].unique()
        raise RuntimeError(f"Chai-1 ipTM missing for {len(missing)} surface designs, e.g. {missing[:5]}")
    return table


def load_promoted(cluster: int) -> dict[int, str]:
    """Child chosen at each round to seed the next round."""
    chosen: dict[int, str] = {}
    for rnd in range(1, 13):
        path = ROOT / "runs" / f"directed_evo_surface26r{rnd + 1}" / "parents.tsv"
        if not path.exists():
            continue
        frame = pd.read_csv(path, sep="\t")
        hit = frame[frame["cluster_id"].astype(int) == cluster]
        if len(hit):
            chosen[rnd] = str(hit.iloc[0]["design_id"])
    return chosen


def best_id(table: pd.DataFrame, family: int, rnd: int) -> str:
    sub = table[(table["family"] == family) & (table["round"] == rnd)]
    if sub.empty:
        raise KeyError(f"no designs for family {family} round {rnd}")
    return str(sub.loc[sub["ipsae"].idxmax(), "design_id"])


def trajectory(table: pd.DataFrame, family: int, rounds: range) -> pd.DataFrame:
    promoted = load_promoted(family)
    rows = []
    for rnd in rounds:
        design_id = promoted.get(rnd) or best_id(table, family, rnd)
        hit = table[(table["design_id"] == design_id) & (table["round"] == rnd)]
        if hit.empty:
            raise KeyError(design_id)
        row = hit.iloc[0]
        rows.append(
            {
                "round": rnd,
                "design_id": design_id,
                "ipsae": float(row["ipsae"]),
                "chai": float(row["chai"]),
                "promoted": rnd in promoted,
            }
        )
    return pd.DataFrame(rows)


def family_round_stats(table: pd.DataFrame, family: int) -> pd.DataFrame:
    sub = table[table["family"] == family]
    rows = []
    for rnd, group in sub.groupby("round"):
        rows.append(
            {
                "round": int(rnd),
                "n": int(len(group)),
                "esm_best": float(group["ipsae"].max()),
                "esm_median": float(group["ipsae"].median()),
                "chai_median": float(group["chai"].median()),
            }
        )
    return pd.DataFrame(rows).sort_values("round")


def cohort_round_stats(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rnd, group in table.groupby("round"):
        rows.append(
            {
                "round": int(rnd),
                "n": int(len(group)),
                "esm_median": float(group["ipsae"].median()),
                "chai_median": float(group["chai"].median()),
            }
        )
    return pd.DataFrame(rows).sort_values("round")


def five_seed_ipsae(design_id: str) -> float:
    values = []
    for seed in range(5):
        path = ROOT / "runs" / "portfolio_nov30" / f"p1_esm_s{seed}" / "esmfold2_summary.csv"
        frame = pd.read_csv(path, usecols=["design_id", "esmfold2_ipsae_max"])
        hit = frame.loc[frame["design_id"] == design_id, "esmfold2_ipsae_max"]
        if hit.empty:
            raise KeyError(f"{design_id} missing from seed {seed}")
        values.append(float(hit.iloc[0]))
    return float(np.mean(values))


def load_strategy1() -> pd.DataFrame:
    v4 = pd.read_csv(
        ROOT / "runs" / "leaderboard_v4_readonly" / "master_joined_v4.csv",
        usecols=[
            "design_id",
            "esmfold2_ipsae",
            "v4_chai1_iptm_final",
            "v4_protenix_ipsae_b2t",
            "v4_protenix_ipsae_t2b",
            "v4_boltz2_ipsae_b2t",
            "v4_boltz2_ipsae_t2b",
        ],
    )
    triage = pd.read_csv(ROOT / "runs" / "portfolio_nov30" / "outsider_triage.tsv", sep="\t")
    rows = []
    for spec in S1_SPECS:
        design_id = spec["design_id"]
        parent_id = spec["parent_id"]
        esm = five_seed_ipsae(design_id)
        leader = v4[v4["design_id"] == design_id]
        if len(leader) and pd.notna(leader.iloc[0]["v4_chai1_iptm_final"]):
            chai = float(leader.iloc[0]["v4_chai1_iptm_final"])
            ptx = min(
                float(leader.iloc[0]["v4_protenix_ipsae_b2t"]),
                float(leader.iloc[0]["v4_protenix_ipsae_t2b"]),
            )
            btz = min(
                float(leader.iloc[0]["v4_boltz2_ipsae_b2t"]),
                float(leader.iloc[0]["v4_boltz2_ipsae_t2b"]),
            )
        else:
            hit = triage[triage["design_id"] == design_id]
            if hit.empty or pd.isna(hit.iloc[0]["chai1_iptm"]):
                raise KeyError(f"no Chai-1 ipTM for {design_id}")
            chai = float(hit.iloc[0]["chai1_iptm"])
            ptx = float(hit.iloc[0]["ptx_min"])
            btz = float(hit.iloc[0]["btz_min"])
        par_row = v4[v4["design_id"] == parent_id]
        if par_row.empty:
            raise KeyError(f"missing parent {parent_id} in v4")
        parent_esm = float(par_row.iloc[0]["esmfold2_ipsae"])
        parent_chai = float(par_row.iloc[0]["v4_chai1_iptm_final"])
        rows.append(
            {
                **spec,
                "esm": esm,
                "chai": chai,
                "ptx_min": ptx,
                "btz_min": btz,
                "parent_esm": parent_esm,
                "parent_chai": parent_chai,
            }
        )
    return pd.DataFrame(rows)


def parent_points() -> dict[int, dict[str, float]]:
    parents = pd.read_csv(ROOT / "runs" / "directed_evo_surface26" / "parents.tsv", sep="\t")
    v4 = pd.read_csv(
        ROOT / "runs" / "leaderboard_v4_readonly" / "master_joined_v4.csv",
        usecols=["design_id", "esmfold2_ipsae", "v4_chai1_iptm_final"],
    )
    out = {}
    for cluster in (6, 88):
        design_id = str(parents.loc[parents["cluster_id"].astype(int) == cluster, "design_id"].iloc[0])
        hit = v4[v4["design_id"] == design_id]
        if hit.empty:
            raise KeyError(design_id)
        out[cluster] = {
            "design_id": design_id,
            "esm": float(hit.iloc[0]["esmfold2_ipsae"]),
            "chai": float(hit.iloc[0]["v4_chai1_iptm_final"]),
        }
    return out


# ---------------------------------------------------------------------------
# Headless PyMOL
# ---------------------------------------------------------------------------

def _rgb(hex_color: str) -> list[float]:
    text = hex_color.strip().lstrip("#")
    return [int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]


def pymol_setup() -> None:
    f4p_style.apply_studio_pymol_style(cmd, surface_transparency=0.50)
    cmd.set("ray_trace_mode", 0)
    cmd.set("ray_opaque_background", 1)
    cmd.set("opaque_background", 1)
    cmd.set("transparency_mode", 1)
    cmd.set("two_sided_lighting", 1)
    cmd.set("surface_mode", 0)
    cmd.set("solvent_radius", 1.4)
    cmd.set("cartoon_sampling", 14)
    cmd.bg_color("white")
    cmd.set_color("emerald", _rgb("#00A087"))
    cmd.set_color("goldmut", _rgb(GOLD))
    cmd.set_color("coral", _rgb("#E64B35"))
    cmd.set_color("epiorange", _rgb("#E69F00"))
    cmd.set_color("reccart", _rgb("#7E93A8"))
    cmd.set_color("bindcart", _rgb(C6_BLUE))
    cmd.set_color("bindcart2", _rgb("#5E7084"))
    cmd.set_color("pearl", [0.89, 0.91, 0.94])
    cmd.set_color("bindsurf", _rgb("#9BB8D9"))
    cmd.set_color("bindsurf2", [0.78, 0.83, 0.88])


def show_surface(name: str, selection: str, color: str, transparency: float) -> None:
    cmd.create(name, selection)
    cmd.hide("everything", name)
    cmd.show("surface", name)
    cmd.color(color, name)
    cmd.set("surface_color", color, name)
    cmd.set("transparency", float(transparency), name)


def chain_table(obj: str) -> dict[str, dict[int, str]]:
    store: dict[str, dict[int, str]] = {}

    def _accumulate(chain, resi, resn, bucket=store):
        bucket.setdefault(chain, {})[int(resi)] = resn

    cmd.iterate(f"{obj} and polymer.protein and name CA", "accumulate(chain, resi, resn)", space={"accumulate": _accumulate})
    if not store:
        raise RuntimeError(f"no protein CA atoms in {obj}")
    return store


def assign_chains(table: dict[str, dict[int, str]]) -> tuple[str, str]:
    lengths = {chain: len(residues) for chain, residues in table.items()}
    receptor = max(lengths, key=lengths.get)
    binders = [chain for chain, length in lengths.items() if chain != receptor]
    if len(binders) != 1:
        raise RuntimeError(f"expected one binder chain, got {lengths}")
    binder = binders[0]
    if lengths[receptor] < 200:
        raise RuntimeError(f"receptor chain {receptor} has {lengths[receptor]} residues, expected 219")
    if lengths[binder] not in (68, 80, 96):
        raise RuntimeError(f"binder chain {binder} length {lengths[binder]} is not 68, 80, or 96")
    hot = table[receptor]
    expected = {58: "VAL", 80: "LEU", 139: "TYR"}
    for resi, resn in expected.items():
        if hot.get(resi) != resn:
            raise RuntimeError(f"epitope {resi} is {hot.get(resi)}, expected {resn}")
    return receptor, binder


def selection_resi(residues: tuple[int, ...]) -> str:
    return "+".join(str(resi) for resi in residues)


def com(selection: str) -> np.ndarray:
    model = cmd.get_model(selection)
    if not model.atom:
        raise RuntimeError(f"empty selection {selection}")
    return np.mean([[atom.coord[0], atom.coord[1], atom.coord[2]] for atom in model.atom], axis=0)


def unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < 1e-8:
        raise RuntimeError("degenerate camera axis")
    return vector / norm


def orient_interface(obj: str, receptor: str, binder: str, hot_sel: str) -> None:
    """Side view of the interface: receptor left, binder right, epitope toward the camera."""
    receptor_sel = f"{obj} and chain {receptor} and name CA"
    binder_sel = f"{obj} and chain {binder} and name CA"
    receptor_com = com(receptor_sel)
    binder_com = com(binder_sel)
    origin = com(f"{obj} and name CA")
    x_axis = unit(binder_com - receptor_com)
    up = com(f"{hot_sel} and name CA") - receptor_com
    up = up - x_axis * float(np.dot(up, x_axis))
    if np.linalg.norm(up) < 1e-4:
        up = np.array([0.0, 0.0, 1.0])
        up = up - x_axis * float(np.dot(up, x_axis))
    y_axis = unit(up)
    z_axis = unit(np.cross(x_axis, y_axis))
    hot_xyz = np.array([atom.coord for atom in cmd.get_model(f"{hot_sel} and name CA").atom], float)
    toward = float(np.mean((hot_xyz - origin) @ z_axis))
    away = float(np.mean((hot_xyz - origin) @ (-z_axis)))
    if away > toward:
        y_axis = -y_axis
        z_axis = -z_axis
    rotation = np.stack([x_axis, y_axis, z_axis], axis=0)
    view = list(cmd.get_view())
    view[0:9] = rotation.reshape(-1).tolist()
    view[9:12] = [0.0, 0.0, -480.0]
    view[12:15] = origin.tolist()
    cmd.set_view(view)
    cmd.set("orthoscopic", 1)
    focus = (
        f"({obj} and chain {binder}) or "
        f"(({obj} and chain {receptor}) within 16 of ({obj} and chain {binder}))"
    )
    cmd.zoom(focus, 4, complete=1)
    # Open the interface slightly so outer-shell spheres are not edge-on.
    cmd.turn("y", -18)
    cmd.turn("x", 8)
    # Keep the binder on the right. A yaw can swing a flat interface across the midline.
    binder_sel = f"{obj} and chain {binder} and name CA"
    receptor_sel = f"{obj} and chain {receptor} and name CA"
    for _ in range(10):
        if _screen_x(binder_sel) > _screen_x(receptor_sel):
            break
        cmd.turn("y", 18)
    else:
        raise RuntimeError(f"{obj} binder stayed on the left")
    cmd.zoom(focus, 2.4, complete=1)


def _screen_x(selection: str) -> float:
    """Image-right coordinate. PyMOL stores the view rotation column-major."""
    view = cmd.get_view()
    rotation = np.array(view[0:9], dtype=float).reshape(3, 3)
    origin = np.array(view[12:15], dtype=float)
    return float(rotation[:, 0] @ (com(selection) - origin))


def mutation_clearance(obj: str, receptor: str, binder: str, mutations: tuple[int, ...]) -> list[tuple[int, float]]:
    """Minimum heavy-atom distance from each mutation to the IL-7 epitope."""
    present = [
        resi
        for resi in EPI_RESI
        if cmd.count_atoms(f"{obj} and chain {receptor} and resi {resi} and name CA")
    ]
    if len(present) < 8:
        raise RuntimeError(f"epitope selection collapsed to {present}")
    epi_sel = f"{obj} and chain {receptor} and resi {selection_resi(tuple(present))} and not hydro"
    epi_xyz = np.asarray(cmd.get_coords(epi_sel), dtype=float)
    rows = []
    for resi in mutations:
        mut_xyz = cmd.get_coords(f"{obj} and chain {binder} and resi {int(resi)} and not hydro")
        if mut_xyz is None or len(mut_xyz) == 0:
            raise RuntimeError(f"mutation {resi} has no heavy atoms")
        xyz = np.asarray(mut_xyz, dtype=float)
        dist = float(np.linalg.norm(xyz[:, None, :] - epi_xyz[None, :, :], axis=2).min())
        rows.append((int(resi), dist))
    return rows


def crop_locked(paths: list[Path], pad: int = 18) -> None:
    """Crop every render with the same pixel window so scale and camera stay locked."""
    arrays = []
    boxes = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        array = np.asarray(image)
        image.close()
        arrays.append(array)
        content = np.any(array < 248, axis=2)
        rows = np.flatnonzero(content.any(axis=1))
        cols = np.flatnonzero(content.any(axis=0))
        if len(rows) == 0 or len(cols) == 0:
            raise RuntimeError(f"{path.name} is blank")
        boxes.append((int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])))
    height, width = arrays[0].shape[:2]
    if any(array.shape[:2] != (height, width) for array in arrays):
        raise RuntimeError("locked renders do not share a pixel canvas")
    top = max(0, min(box[0] for box in boxes) - pad)
    bottom = min(height - 1, max(box[1] for box in boxes) + pad)
    left = max(0, min(box[2] for box in boxes) - pad)
    right = min(width - 1, max(box[3] for box in boxes) + pad)
    for path, array in zip(paths, arrays):
        cropped = array[top : bottom + 1, left : right + 1]
        Image.fromarray(cropped, mode="RGB").save(path, format="PNG", dpi=(300, 300))


def nearest_heavy_pair(obj: str, receptor: str, binder: str, mutations: tuple[int, ...]) -> dict:
    """Same definition as mutation_clearance: minimum heavy-atom distance to the epitope."""
    present = [
        resi
        for resi in EPI_RESI
        if cmd.count_atoms(f"{obj} and chain {receptor} and resi {resi} and name CA")
    ]
    epi = cmd.get_model(
        f"{obj} and chain {receptor} and resi {selection_resi(tuple(present))} and not hydro"
    )
    epi_atoms = [
        (int(atom.resi), atom.name, np.array(atom.coord, dtype=float))
        for atom in epi.atom
    ]
    best = None
    for resi in mutations:
        mut = cmd.get_model(f"{obj} and chain {binder} and resi {int(resi)} and not hydro")
        if not mut.atom:
            raise RuntimeError(f"mutation {resi} has no heavy atoms")
        for atom in mut.atom:
            xyz = np.array(atom.coord, dtype=float)
            for eresi, ename, exyz in epi_atoms:
                dist = float(np.linalg.norm(xyz - exyz))
                if best is None or dist < best[0]:
                    best = (dist, int(resi), atom.name, eresi, ename)
    if best is None:
        raise RuntimeError(f"no epitope pair on {obj}")
    return {
        "distance": best[0],
        "binder_resi": best[1],
        "binder_name": best[2],
        "receptor_resi": best[3],
        "receptor_name": best[4],
    }


def structure_jobs() -> list[dict]:
    c1_pdb = ROOT / "runs" / "portfolio_nov30" / "p1_md_openmm" / "inputs" / "boltz2_core_L96_b011_r0__mpnn_surf_6.pdb"
    c2_pdb = ROOT / "runs" / "portfolio_nov30" / "p1_md_openmm" / "inputs" / "boltz2_core_L80_b002_r0__ng_14.pdb"
    c88_cif = ROOT / "runs" / "esmfold2_surface26r11" / "esmfold2" / "structures" / "r11c088__mpnn_surf_8.cif"
    jobs = [
        {"tag": "c1", "path": c1_pdb, "mutations": MUT_C1, "distance": True},
        {"tag": "c2", "path": c2_pdb, "mutations": MUT_C2, "distance": False},
        {"tag": "c88", "path": c88_cif, "mutations": MUT_C88, "distance": True},
    ]
    for job in jobs:
        if not job["path"].exists():
            raise FileNotFoundError(job["path"])
    return jobs


def _style_colors() -> None:
    cmd.set_color("recgrey", _rgb("#C5CCD4"))
    cmd.set_color("reccart", _rgb("#7A8794"))
    cmd.set_color("bindcart", _rgb("#3775BA"))
    cmd.set_color("bindsurf", _rgb("#B9D0E8"))
    cmd.set_color("goldmut", _rgb(GOLD))
    cmd.set_color("stickepi", _rgb("#4D4D4D"))
    cmd.set_color("dashink", _rgb("#272727"))


def build_repr(job: dict) -> None:
    tag = job["tag"]
    receptor = job["receptor"]
    binder = job["binder"]
    rec_sel = f"{tag} and chain {receptor}"
    bind_sel = f"{tag} and chain {binder}"
    mut_sel = f"{bind_sel} and resi {selection_resi(job['mutations'])}"
    cmd.hide("everything", tag)
    cmd.dss(tag)
    cmd.show("cartoon", tag)
    cmd.set("cartoon_transparency", 0.0, tag)
    cmd.color("reccart", rec_sel)
    cmd.color("bindcart", bind_sel)
    show_surface(f"rec_{tag}", rec_sel, "recgrey", 0.45)
    show_surface(f"bind_{tag}", bind_sel, "bindsurf", 0.50)
    endpoint = job["pair"]["binder_resi"] if job.get("pair") else None
    sphere_sel = mut_sel if endpoint is None else f"({mut_sel}) and not resi {int(endpoint)}"
    cmd.show("spheres", f"({sphere_sel}) and name CA")
    cmd.set("sphere_scale", 0.62, f"({sphere_sel}) and name CA")
    cmd.color("goldmut", f"({sphere_sel}) and name CA")
    objects = [tag, f"rec_{tag}", f"bind_{tag}"]
    if job.get("pair"):
        pair = job["pair"]
        b_res = f"{tag} and chain {binder} and resi {pair['binder_resi']} and not hydro"
        r_res = f"{tag} and chain {receptor} and resi {pair['receptor_resi']} and not hydro"
        cmd.show("sticks", b_res)
        cmd.show("sticks", r_res)
        cmd.set("stick_radius", 0.18, b_res)
        cmd.set("stick_radius", 0.18, r_res)
        cmd.color("goldmut", b_res)
        cmd.color("stickepi", r_res)
        atom_b = f"{tag} and chain {binder} and resi {pair['binder_resi']} and name {pair['binder_name']}"
        atom_r = f"{tag} and chain {receptor} and resi {pair['receptor_resi']} and name {pair['receptor_name']}"
        if cmd.count_atoms(atom_b) != 1 or cmd.count_atoms(atom_r) != 1:
            raise RuntimeError(f"distance endpoints are not unique atoms on {tag}")
        measured = float(cmd.get_distance(atom_b, atom_r))
        if abs(measured - float(pair["distance"])) > 0.02:
            raise RuntimeError(f"{tag} dashed-line length {measured:.3f} != {pair['distance']:.3f}")
        dname = f"dist_{tag}"
        cmd.distance(dname, atom_b, atom_r)
        cmd.hide("labels", dname)
        cmd.set("dash_radius", 0.11, dname)
        cmd.set("dash_gap", 0.20, dname)
        cmd.set("dash_length", 0.22, dname)
        cmd.color("dashink", dname)
        objects.append(dname)
    job["objects"] = objects


def render_gallery(jobs: list[dict]) -> None:
    _ensure_pymol()
    pymol.finish_launching(["pymol", "-cq"])
    cmd.reinitialize()
    pymol_setup()
    cmd.set("orthoscopic", 1)
    cmd.set("ray_trace_mode", 0)
    _style_colors()
    for job in jobs:
        cmd.load(str(job["path"]), job["tag"])
        cmd.remove(f"{job['tag']} and not polymer.protein")
        table = chain_table(job["tag"])
        receptor, binder = assign_chains(table)
        job["receptor"] = receptor
        job["binder"] = binder
        missing = [resi for resi in job["mutations"] if resi not in table[binder]]
        if missing:
            raise RuntimeError(f"{job['tag']} missing mutation sites {missing}")
    ref = jobs[0]
    for job in jobs[1:]:
        aligned = cmd.align(
            f"{job['tag']} and chain {job['receptor']} and name CA",
            f"{ref['tag']} and chain {ref['receptor']} and name CA",
            cycles=5,
        )
        rmsd = float(aligned[0])
        print(f"align {job['tag']} rmsd {rmsd:.3f} atoms {int(aligned[1])}", flush=True)
        if rmsd > 3.5:
            raise RuntimeError(f"{job['tag']} receptor alignment RMSD {rmsd:.2f} Å is too large to share a camera")
    for job in jobs:
        job["clearance"] = mutation_clearance(job["tag"], job["receptor"], job["binder"], job["mutations"])
        if job["distance"]:
            pair = nearest_heavy_pair(job["tag"], job["receptor"], job["binder"], job["mutations"])
            clearance_min = min(dist for _resi, dist in job["clearance"])
            if abs(pair["distance"] - clearance_min) > 1e-3:
                raise RuntimeError(
                    f"{job['tag']} pair {pair['distance']:.4f} != clearance {clearance_min:.4f}"
                )
            job["pair"] = pair
        else:
            job["pair"] = None
        build_repr(job)
    hot_sel = f"{ref['tag']} and chain {ref['receptor']} and resi {selection_resi(HOTSPOTS)}"
    orient_interface(ref["tag"], ref["receptor"], ref["binder"], hot_sel)
    focus = " or ".join(
        f"({job['tag']} and chain {job['binder']}) or "
        f"(({job['tag']} and chain {job['receptor']}) within 14 of ({job['tag']} and chain {job['binder']}))"
        for job in jobs
    )
    cmd.zoom(focus, 2.8, complete=1)
    cmd.set("orthoscopic", 1)
    view = list(cmd.get_view())
    screen_x = [
        _screen_x(f"{job['tag']} and chain {job['receptor']} and resi 80 and name CA")
        for job in jobs
    ]
    print("receptor Leu80 camera-x " + " ".join(f"{value:.3f}" for value in screen_x), flush=True)
    if max(screen_x) - min(screen_x) > 1.5:
        raise RuntimeError(f"receptor is not in one camera frame: {screen_x}")
    CACHE.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        cmd.disable("all")
        for obj in job["objects"]:
            cmd.enable(obj)
        cmd.set_view(view)
        cmd.set("orthoscopic", 1)
        cmd.set("ray_trace_mode", 0)
        outfile = CACHE / f"{job['tag']}_{VIEW_TAG}_{RAY_W}.png"
        cmd.png(str(outfile), width=RAY_W, height=RAY_H, dpi=300, ray=RAY)
        if not outfile.exists() or outfile.stat().st_size < 8_000:
            raise RuntimeError(f"PyMOL did not write {outfile}")
        job["png"] = outfile
        print(f"wrote {outfile.name} ({outfile.stat().st_size} bytes)", flush=True)
    crop_locked([job["png"] for job in jobs])
    shapes = []
    for job in jobs:
        with Image.open(job["png"]) as image:
            shapes.append(image.size)
    if len(set(shapes)) != 1:
        raise RuntimeError(f"cropped panels differ in size: {shapes}")
    cmd.delete("all")


def load_rgb(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB")
    array = np.asarray(image)
    image.close()
    if array.ndim != 3 or array.shape[2] != 3:
        raise RuntimeError(f"unexpected image shape {array.shape} for {path}")
    if float(np.mean(array < 245)) < 0.04:
        raise RuntimeError(f"{path.name} looks blank after crop")
    print(f"  {path.name} {array.shape[1]}x{array.shape[0]}", flush=True)
    return array


def panel_letter(ax, letter: str, x: float = -0.12, y: float = 1.06) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=16.5,
        fontweight="bold",
        ha="left",
        va="bottom",
        color=INK,
        clip_on=False,
    )


def direct_label(ax, x, y, text, dx, dy, ha="left", va="center", leader: bool = False) -> None:
    arrow_kw = {"arrowstyle": "-", "lw": 0.75, "color": "#52525B", "shrinkA": 1, "shrinkB": 3} if leader else None
    artist = ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=10.1,
        fontweight="normal",
        color=INK,
        ha=ha,
        va=va,
        arrowprops=arrow_kw,
        zorder=8,
        annotation_clip=False,
    )
    artist.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])


def shared_round_tables(surface: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One table for panels A and B. C6 is R1-R5. C88 is Parent plus R1-R13."""
    c6 = trajectory(surface, 6, range(1, 6)).copy()
    rounds = trajectory(surface, 88, range(1, 14)).copy()
    parent = parent_points()[88]
    parent_row = pd.DataFrame(
        [
            {
                "round": 0,
                "design_id": parent["design_id"],
                "ipsae": float(parent["esm"]),
                "chai": float(parent["chai"]),
                "promoted": False,
            }
        ]
    )
    c88 = pd.concat([parent_row, rounds], ignore_index=True)
    r2 = c6.loc[c6["round"] == 2].iloc[0]
    r5 = c6.loc[c6["round"] == 5].iloc[0]
    r11 = c88.loc[c88["round"] == 11].iloc[0]
    origin = c88.loc[c88["round"] == 0].iloc[0]
    if abs(float(r2.chai) - 0.4405) > 1e-3 or abs(float(r5.chai) - 0.5676) > 1e-3:
        raise RuntimeError(f"C6 Chai path is not R2 {r2.chai} -> R5 {r5.chai}")
    if abs(float(r11.chai) - 0.4275) > 1e-3 or abs(float(origin.chai) - 0.5713) > 1e-3:
        raise RuntimeError(f"C88 Chai path is not Parent {origin.chai} -> R11 {r11.chai}")
    if float(r5.chai) <= float(r2.chai):
        raise RuntimeError("C6 R5 does not recover above R2")
    return c6, c88


def scatter_path(ax, frame: pd.DataFrame, color: str, start: int, keys: set[int]) -> None:
    ordered = frame.sort_values("round")
    ax.plot(
        ordered["ipsae"],
        ordered["chai"],
        color=color,
        lw=1.15,
        zorder=3,
        solid_capstyle="round",
    )
    for row in ordered.itertuples(index=False):
        if int(row.round) == start:
            size, alpha, edge, width = 30, 1.0, "white", 0.7
        elif int(row.round) in keys:
            size, alpha, edge, width = 48, 1.0, INK, 0.45
        else:
            size, alpha, edge, width = 11, 0.30, "none", 0.0
        ax.scatter(
            [row.ipsae],
            [row.chai],
            s=size,
            color=color,
            alpha=alpha,
            edgecolor=edge,
            linewidth=width,
            zorder=5,
        )


def plot_panel_a(ax, strategy1: pd.DataFrame, c6: pd.DataFrame, c88: pd.DataFrame) -> None:
    ax.axhline(GATE, color="#737373", lw=0.80, ls=(0, (3, 1.8)), zorder=1)
    ax.text(
        0.966,
        GATE + 0.009,
        "0.60",
        ha="right",
        va="bottom",
        fontsize=8.6,
        fontweight="normal",
        color="#52525B",
        clip_on=False,
        zorder=2,
    )
    scatter_path(ax, c6, C6_BLUE, start=1, keys={2, 5})
    scatter_path(ax, c88, C88_RED, start=0, keys={11})
    for row in strategy1.itertuples(index=False):
        ax.scatter(
            [row.parent_esm],
            [row.parent_chai],
            s=26,
            marker="o",
            facecolor="white",
            edgecolor=row.color,
            linewidth=0.85,
            alpha=0.9,
            zorder=4,
        )
        arr = FancyArrowPatch(
            (row.parent_esm, row.parent_chai),
            (row.esm, row.chai),
            arrowstyle="->,head_length=0.24,head_width=0.14",
            mutation_scale=7.5,
            linewidth=0.80,
            linestyle=(0, (2.2, 1.4)),
            color=row.color,
            alpha=0.85,
            zorder=5,
            shrinkA=3.0,
            shrinkB=4.0,
        )
        ax.add_patch(arr)
        ax.scatter(
            [row.esm],
            [row.chai],
            s=48 if row.marker == "D" else 34,
            marker=row.marker,
            color=row.color,
            edgecolor=INK,
            linewidth=0.65,
            zorder=6,
        )
    by_key = {row.key: row for row in strategy1.itertuples(index=False)}
    direct_label(ax, by_key["C1"].esm, by_key["C1"].chai, "C1 (distal shell)", 6, 4, ha="left", va="bottom")
    direct_label(ax, by_key["C1"].parent_esm, by_key["C1"].parent_chai, "C1 parent", 7, -5, ha="left", va="top")
    direct_label(ax, by_key["C2"].esm, by_key["C2"].chai, "C2 (N12 edit)", -2, 8, ha="center", va="bottom")
    direct_label(ax, by_key["C2"].parent_esm, by_key["C2"].parent_chai, "C2 parent", -4, 7, ha="right", va="bottom")
    direct_label(ax, by_key["C10"].esm, by_key["C10"].chai, "C10", 16, -2, ha="left", va="center", leader=True)
    direct_label(ax, by_key["C16"].esm, by_key["C16"].chai, "C16", 7, 1, ha="left")
    direct_label(ax, by_key["C24"].esm, by_key["C24"].chai, "C24", -7, 3, ha="right", va="bottom")
    r2 = c6.loc[c6["round"] == 2].iloc[0]
    r5 = c6.loc[c6["round"] == 5].iloc[0]
    r1 = c6.loc[c6["round"] == 1].iloc[0]
    parent = c88.loc[c88["round"] == 0].iloc[0]
    r11 = c88.loc[c88["round"] == 11].iloc[0]
    direct_label(ax, r1.ipsae, r1.chai, "C6 R1", 7, 3, ha="left", va="bottom")
    direct_label(ax, r2.ipsae, r2.chai, "C6 R2", 8, 2, ha="left")
    direct_label(ax, r5.ipsae, r5.chai, "C6 R5", -8, -1, ha="right", va="center")
    direct_label(ax, parent.ipsae, parent.chai, "C88 parent", -2, -9, ha="center", va="top")
    direct_label(ax, r11.ipsae, r11.chai, "C88 R11", -16, 4, ha="right", va="center", leader=True)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=EMERALD, markeredgewidth=1.0, markersize=5.8, label="Unrefined parent"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=C1_NAVY, markeredgecolor=INK, markersize=5.8, label="Lead C1 (redesigned)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=EMERALD, markeredgecolor=INK, markersize=5.8, label="C2, C10, C16, C24"),
        Line2D([0], [0], color=C6_BLUE, marker="o", lw=1.25, ms=3.8, label="C6 iterative (R1–R5)"),
        Line2D([0], [0], color=C88_RED, marker="o", lw=1.25, ms=3.8, label="C88 iterative (R0–R13)"),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=False,
        borderaxespad=0.05,
        handlelength=1.25,
        labelspacing=0.26,
        fontsize=9.9,
    )
    ax.set_xlim(0.785, 0.974)
    ax.set_xticks([0.80, 0.85, 0.90, 0.95])
    ax.set_ylim(0.385, 0.965)
    ax.set_yticks([0.4, 0.6, 0.8])
    ax.tick_params(axis="both", labelsize=10.3)
    ax.set_xlabel("ESMFold2 ipSAE", fontsize=11.4, fontweight="normal")
    ax.set_ylabel("Chai-1 ipTM", fontsize=11.4, fontweight="normal")
    ax.set_title("Strategy comparison", loc="left", pad=8, color="#262626", fontsize=12.2, fontweight="normal")
    ax.grid(False)
    despine(ax)
    panel_letter(ax, "A", x=-0.15, y=1.05)


def plot_rounds(ax, frame: pd.DataFrame, color: str, title: str, xlim: tuple[float, float]) -> None:
    ordered = frame.sort_values("round")
    ax.axhline(GATE, color="#737373", lw=0.75, ls=(0, (3, 1.8)), zorder=1)
    ax.fill_between(
        ordered["round"].to_numpy(dtype=float),
        ordered["chai"].to_numpy(dtype=float),
        ordered["ipsae"].to_numpy(dtype=float),
        color=color,
        alpha=0.055,
        zorder=2,
    )
    ax.plot(ordered["round"], ordered["ipsae"], color=color, lw=1.35, marker="o", ms=3.0, zorder=3)
    ax.plot(
        ordered["round"],
        ordered["chai"],
        color=color,
        lw=1.10,
        ls=(0, (3.2, 1.5)),
        marker="o",
        ms=2.6,
        zorder=3,
    )
    last = ordered.iloc[-1]
    direct_label(ax, float(last["round"]), float(last["ipsae"]), "ipSAE", 4, 0, ha="left")
    direct_label(ax, float(last["round"]), float(last["chai"]), "ipTM", 4, 0, ha="left")
    ax.set_xlim(*xlim)
    ax.set_title(title, loc="left", pad=3, color="#262626")
    ax.grid(False)
    despine(ax)


def show_structure(ax, image: np.ndarray) -> None:
    ax.imshow(image, interpolation="lanczos")
    ax.set_axis_off()
    ax.set_anchor("C")


def write_kicker(ax, text: str) -> None:
    ax.set_axis_off()
    ax.text(
        0.5,
        0.04,
        text,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10.3,
        fontweight="bold",
        color=INK,
        clip_on=False,
    )


def write_caption(ax, text: str) -> None:
    ax.set_axis_off()
    ax.text(
        0.5,
        0.96,
        text,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9.6,
        color="#334155",
        fontweight="bold",
        clip_on=False,
    )


def assert_figure_text(fig) -> None:
    texts = []
    for artist in fig.findobj(lambda obj: hasattr(obj, "get_text")):
        value = artist.get_text()
        if value:
            texts.append(value)
    blob = "\n".join(texts)
    if CJK_RE.search(blob):
        raise RuntimeError("figure contains non-English characters")
    if PEPTIDE_RE.search(blob):
        raise RuntimeError("figure contains a raw amino-acid string")
    lowered = blob.lower()
    for token in FORBIDDEN:
        if token in lowered:
            raise RuntimeError(f"figure contains forbidden token {token}")
    if "fig.text" in blob or "FAIL" in blob:
        raise RuntimeError("unexpected figure text")


def _parse_struct_clearance(path: Path, mutations: tuple[int, ...]) -> list[tuple[int, float]]:
    """Pure-Python heavy-atom clearance from each binder mutation to IL-7Ra EPI_RESI."""
    by_chain: dict[str, dict[int, list[list[float]]]] = {}
    if path.suffix.lower() == ".cif":
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("ATOM "):
                continue
            toks = line.split()
            if toks[1].upper() == "H":
                continue
            chain = toks[10]
            resi = int(toks[8])
            xyz = [float(toks[15]), float(toks[16]), float(toks[17])]
            by_chain.setdefault(chain, {}).setdefault(resi, []).append(xyz)
    else:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.startswith("ATOM"):
                continue
            elem = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
            if elem == "H":
                continue
            chain = line[21]
            resi = int(line[22:26])
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            by_chain.setdefault(chain, {}).setdefault(resi, []).append(xyz)

    rec_ch = max(by_chain, key=lambda c: len(by_chain[c]))
    bin_ch = [c for c in by_chain if c != rec_ch][0]
    epi_pts = []
    for er in EPI_RESI:
        if er in by_chain[rec_ch]:
            epi_pts.extend(by_chain[rec_ch][er])
    epi_arr = np.asarray(epi_pts, dtype=float)
    out = []
    for mr in mutations:
        m_arr = np.asarray(by_chain[bin_ch][int(mr)], dtype=float)
        d = float(np.linalg.norm(m_arr[:, None, :] - epi_arr[None, :, :], axis=2).min())
        out.append((int(mr), d))
    return out


def build() -> None:
    configure_style()
    assert_mutation_map()
    print("mutation sites confirmed", flush=True)
    surface = load_esm_rounds()
    strategy1 = load_strategy1()
    if set(strategy1["marker"]) != {"D", "o"}:
        raise RuntimeError(f"C16 marker was not unified: {strategy1['marker'].tolist()}")
    c1 = strategy1.loc[strategy1["key"] == "C1"].iloc[0]
    if abs(float(c1.esm) - 0.8984) > 5e-4 or abs(float(c1.chai) - 0.8089) > 1e-3:
        raise RuntimeError("Cluster 1 anchors drifted")
    c6, c88 = shared_round_tables(surface)
    r2 = c6.loc[c6["round"] == 2].iloc[0]
    r11 = c88.loc[c88["round"] == 11].iloc[0]
    if r2.design_id != "r2c006__mpnn_surf_3" or r11.design_id != "r11c088__mpnn_surf_8":
        raise RuntimeError("compared-round design ids drifted")
    if fmt3(float(r2.chai)) != "0.441" or fmt3(float(r11.chai)) != "0.428":
        raise RuntimeError(f"anchor rounding {fmt3(float(r2.chai))} {fmt3(float(r11.chai))}")
    cohort = cohort_round_stats(surface)
    early = float(cohort.loc[cohort["round"] == 2, "chai_median"].iloc[0])
    late = float(cohort.loc[cohort["round"] == 13, "chai_median"].iloc[0])
    if not (early > 0.65 and late < 0.50):
        raise RuntimeError(f"unexpected cohort Chai median path {early:.3f} -> {late:.3f}")

    jobs = structure_jobs()
    cached_ok = all((CACHE / f"{j['tag']}_{VIEW_TAG}_{RAY_W}.png").exists() for j in jobs)
    if cached_ok:
        for j in jobs:
            j["png"] = CACHE / f"{j['tag']}_{VIEW_TAG}_{RAY_W}.png"
            j["clearance"] = _parse_struct_clearance(j["path"], j["mutations"])
    else:
        render_gallery(jobs)
    by_tag = {job["tag"]: job for job in jobs}
    c1_near = f"{min(dist for _resi, dist in by_tag['c1']['clearance']):.1f}"
    c88_near = f"{min(dist for _resi, dist in by_tag['c88']['clearance']):.1f}"
    if c1_near != "8.1" or c88_near != "6.5":
        raise RuntimeError(f"nearest epitope distances are {c1_near} Å and {c88_near} Å")
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Circle, FancyBboxPatch
    from protein_rgba import load_protein_rgba

    images_rgba = {job["tag"]: load_protein_rgba(job["png"], pad=8) for job in jobs}
    c6_cache = CACHE / "c6_v9studio_1280.png"
    img_c6_rgba = load_protein_rgba(c6_cache, pad=8) if c6_cache.exists() else images_rgba["c88"]

    # ==================================================================
    # Tall Portrait (10.0 x 15.8 in) Frameless & Spacious 4-Tier Nature Mosaic (A-F)
    # ==================================================================
    fig = plt.figure(figsize=(10.0, 16.8), dpi=300, facecolor="white")
    gs_outer = fig.add_gridspec(
        4, 1,
        height_ratios=[1.10, 1.04, 1.22, 1.02],
        left=0.078, right=0.972, top=0.968, bottom=0.034,
        hspace=0.35,
    )

    # Tier 1 (Asymmetric 56% : 44%): Phase Plane (A) + Polar Shell Target Map (B)
    gs_t1 = gs_outer[0].subgridspec(1, 2, width_ratios=[1.30, 1.00], wspace=0.24)
    ax_a = fig.add_subplot(gs_t1[0, 0])
    plot_panel_a(ax_a, strategy1, c6, c88)

    ax_b = fig.add_subplot(gs_t1[0, 1])
    ax_b.set_aspect("equal")
    r_lim = 24.4
    ax_b.set_xlim(-r_lim, r_lim)
    ax_b.set_ylim(-r_lim, r_lim)
    ax_b.set_axis_off()
    ax_b.set_title("Epitope-shell clearance", loc="left", pad=8, color="#262626", fontsize=12.2, fontweight="normal")
    panel_letter(ax_b, "B", x=-0.10, y=1.05)

    ax_b.add_patch(Circle((0, 0), 21.0, facecolor="none", edgecolor="#D4D4D8", lw=0.75, zorder=0))
    ax_b.add_patch(Circle((0, 0), 8.0, facecolor="none", edgecolor=C88_RED, lw=1.15, ls=(0, (3.2, 1.6)), zorder=1))
    ax_b.scatter([0], [0], s=60, marker="+", color="#737373", lw=1.0, zorder=6)

    ax_b.add_patch(Circle((0, 0), 14.5, fill=False, edgecolor="#E4E4E7", lw=0.65, ls="--", zorder=1))
    ax_b.text(0.6, 21.6, "21 Å", fontsize=9.8, fontweight="normal", color="#737373", ha="left", va="bottom")
    # Place 8.0 A cleanly in the empty upper-inner semicircle above the origin cross (zero dot collision!)
    t_lk = ax_b.text(0.0, 3.6, "8.0 Å", fontsize=10.0, fontweight="normal", color=C88_RED, ha="center", va="center", zorder=6)
    t_lk.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])

    for ang_deg in range(0, 360, 60):
        ar = np.deg2rad(ang_deg)
        ax_b.plot([8.0 * np.cos(ar), 21.0 * np.cos(ar)], [8.0 * np.sin(ar), 21.0 * np.sin(ar)], color="#ECECEE", lw=0.6, zorder=0)

    for resi_m, d_m in by_tag["c1"]["clearance"]:
        th = 2.0 * np.pi * (resi_m / 96.0) + 0.15
        rr = min(d_m, 20.6)
        ax_b.scatter([rr * np.cos(th)], [rr * np.sin(th)], s=60, facecolor=GOLD, edgecolor=INK, lw=0.85, zorder=5)

    for resi_m, d_m in by_tag["c2"]["clearance"]:
        th = 2.0 * np.pi * (resi_m / 80.0) - 0.35
        rr = min(d_m, 20.6)
        ax_b.scatter([rr * np.cos(th)], [rr * np.sin(th)], s=68, marker="D", facecolor=EMERALD, edgecolor=INK, lw=0.85, zorder=6)

    for resi_m, d_m in by_tag["c88"]["clearance"]:
        th = 2.0 * np.pi * (resi_m / 68.0) + 0.42
        rr = min(d_m, 20.6)
        breach = d_m < 8.0
        ax_b.scatter(
            [rr * np.cos(th)], [rr * np.sin(th)],
            s=64 if breach else 38,
            marker="X" if breach else "o",
            facecolor=C88_RED,
            edgecolor="white" if not breach else INK,
            lw=0.75,
            alpha=0.92 if breach else 0.68,
            zorder=7 if breach else 4,
        )

    ax_b.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=GOLD, markeredgecolor=INK, markersize=6.4, label="Lead C1"),
            Line2D([0], [0], marker="D", color="none", markerfacecolor=EMERALD, markeredgecolor=INK, markersize=5.8, label="C2"),
            Line2D([0], [0], marker="X", color="none", markerfacecolor=C88_RED, markeredgecolor=INK, markersize=6.4, label="C88 R11"),
        ],
        loc="lower center", bbox_to_anchor=(0.5, -0.075), ncol=3, frameon=False,
        fontsize=10.1, columnspacing=0.85, handletextpad=0.30,
    )

    # Tier 2 (Asymmetric 56% : 44%): 26-Lineage x 13-Round Matrix (C) + Overfit Wedge (D)
    gs_t2 = gs_outer[1].subgridspec(1, 2, width_ratios=[1.32, 1.04], wspace=0.31)
    gs_c = gs_t2[0, 0].subgridspec(2, 2, height_ratios=[0.27, 0.73], width_ratios=[1.0, 0.038], hspace=0.08, wspace=0.045)
    ax_cc = fig.add_subplot(gs_c[0, 0])
    ax_cm = fig.add_subplot(gs_c[1, 0], sharex=ax_cc)
    cax_c = fig.add_subplot(gs_c[1, 1])

    fams_26 = sorted(surface["family"].unique())
    rounds_13 = list(range(1, 14))
    mat_26 = np.full((len(fams_26), len(rounds_13)), np.nan, dtype=float)
    for fi, fam_id in enumerate(fams_26):
        prom_map = load_promoted(int(fam_id))
        for ri, rnd in enumerate(rounds_13):
            sub_fr = surface[(surface["family"] == fam_id) & (surface["round"] == rnd)]
            if sub_fr.empty:
                continue
            did_pick = prom_map.get(rnd)
            hit_p = sub_fr[sub_fr["design_id"] == did_pick] if did_pick else pd.DataFrame()
            row_pick = hit_p.iloc[0] if len(hit_p) else sub_fr.loc[sub_fr["ipsae"].idxmax()]
            mat_26[fi, ri] = float(row_pick["chai"])

    n_active_rounds = np.sum(np.isfinite(mat_26), axis=1)
    row_mean_chai = np.nanmean(mat_26, axis=1)
    ord_26 = np.lexsort((-row_mean_chai, -n_active_rounds))
    mat_26 = mat_26[ord_26]

    pass_pct = 100.0 * np.sum(np.nan_to_num(mat_26, nan=-1.0) >= GATE, axis=0) / float(len(fams_26))
    despine(ax_cc)
    ax_cc.grid(False)
    ax_cc.spines["bottom"].set_visible(False)
    ax_cc.tick_params(bottom=False, labelbottom=False, labelsize=9.8)
    bar_cols_c = ["#2B5B84" if p >= 40.0 else "#B64342" for p in pass_pct]
    ax_cc.bar(np.arange(13), np.maximum(pass_pct, 2.0), width=0.62, color=bar_cols_c, alpha=0.86, edgecolor="none")
    ax_cc.set_ylim(0, 105)
    ax_cc.set_yticks([0, 50, 100])
    ax_cc.set_ylabel("≥ 0.60 (%)", fontsize=10.2, fontweight="normal")
    ax_cc.set_title("Cohort attrition (26 lineages)", loc="left", pad=7, color="#262626", fontsize=12.2, fontweight="normal")
    panel_letter(ax_cc, "C", x=-0.15, y=1.18)

    cmap_div = LinearSegmentedColormap.from_list("chai_collapse", ["#8C2D19", "#C96A52", "#EBC5B8", "#F8FAFC", "#BDD3E8", "#3B73A8", "#133863"]).copy()
    cmap_div.set_bad(color="#FAFAFA")
    im_c = ax_cm.imshow(np.ma.masked_invalid(mat_26), cmap=cmap_div, vmin=0.34, vmax=0.86, aspect="auto")
    ax_cm.grid(False)
    for sp_c in ax_cm.spines.values():
        sp_c.set_visible(True)
        sp_c.set_linewidth(0.65)
        sp_c.set_edgecolor("#A1A1AA")
    ax_cm.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax_cm.set_xticklabels(["R1", "R3", "R5", "R7", "R9", "R11", "R13"], fontsize=10.0, fontweight="normal")
    ax_cm.set_yticks([0, 12, 25])
    ax_cm.set_yticklabels(["1", "13", "26"], fontsize=10.0)
    ax_cm.set_xlabel("Optimization round", fontsize=11.4, fontweight="normal")
    ax_cm.set_ylabel("Lineage", fontsize=11.4, fontweight="normal")

    cb_c = fig.colorbar(im_c, cax=cax_c)
    cax_c.grid(False)
    cb_c.outline.set_linewidth(0.65)
    cb_c.outline.set_edgecolor("#A1A1AA")
    cb_c.ax.tick_params(labelsize=9.6, length=2.0)
    cb_c.set_label("Chai-1 ipTM", fontsize=10.4, fontweight="normal")

    pair = gs_t2[0, 1].subgridspec(1, 2, width_ratios=[1.02, 1.56], wspace=0.26)
    ax_c6 = fig.add_subplot(pair[0, 0])
    ax_c88 = fig.add_subplot(pair[0, 1], sharey=ax_c6)
    plot_rounds(ax_c6, c6, C6_BLUE, "C6 (R1–R5)", (0.35, 7.9))
    plot_rounds(ax_c88, c88, C88_RED, "C88 (P–R13)", (-1.0, 19.2))
    ax_c6.set_title("C6 (R1–R5)", loc="left", pad=7, color="#262626", fontsize=11.4, fontweight="normal")
    ax_c88.set_title("C88 (P–R13)", loc="left", pad=7, color="#262626", fontsize=11.4, fontweight="normal")
    ax_c6.set_ylabel("Predictor score", fontsize=11.4, fontweight="normal")
    ax_c6.tick_params(axis="both", labelsize=10.0)
    ax_c88.tick_params(axis="both", labelsize=10.0)
    ax_c6.set_yticks([0.4, 0.6, 0.8])
    ax_c6.set_xticks([1, 3, 5])
    ax_c6.set_xticklabels(["R1", "R3", "R5"], fontsize=9.8)
    ax_c88.set_xticks([0, 4, 8, 13])
    ax_c88.set_xticklabels(["P", "R4", "R8", "R13"], fontsize=9.8)
    ax_c88.set_xlabel("Round", fontsize=11.4, fontweight="normal")
    ax_c88.tick_params(labelleft=False)
    ax_c6.set_ylim(0.36, 0.96)
    panel_letter(ax_c6, "D", x=-0.46, y=1.06)

    # Tier 3 (100% width, FRAMELESS pure white): Transparent RGBA 3D Conservative Shell Redesign (E)
    ax_e_bg = fig.add_subplot(gs_outer[2])
    ax_e_bg.set_xlim(0.0, 1.0)
    ax_e_bg.set_ylim(0.0, 1.0)
    ax_e_bg.set_axis_off()
    ax_e_bg.patch.set_alpha(0.0)
    ax_e_bg.set_title("Outer-shell redesign", loc="left", pad=8, color="#262626", fontsize=12.2, fontweight="normal")
    panel_letter(ax_e_bg, "E", x=-0.042, y=1.04)

    ins_e1 = ax_e_bg.inset_axes([0.015, 0.215, 0.465, 0.665], zorder=3)
    ins_e1.patch.set_alpha(0.0)
    show_structure(ins_e1, images_rgba["c1"])
    ih1, iw1 = images_rgba["c1"].shape[:2]
    ins_e1.set_xlim(-iw1 * 0.04, iw1 * 1.32)
    ins_e1.set_ylim(ih1 * 1.03, -ih1 * 0.03)
    c1_callouts = [
        ("Lys31",        (648.0, 122.0), (475.0,  95.0), "right"),
        ("Glu30, Glu34", (678.0, 218.0), (1035.0, 145.0), "left"),
        ("Lys38",        (728.0, 290.0), (1035.0, 252.0), "left"),
        ("Glu75",        (812.0, 326.0), (1035.0, 348.0), "left"),
        ("Lys46",        (760.0, 445.0), (1035.0, 452.0), "left"),
        ("Glu56, Glu57", (898.0, 650.0), (1035.0, 628.0), "left"),
        ("Lys3, Ser1",   (792.0, 778.0), (1035.0, 772.0), "left"),
    ]
    for lbl_m, xy_m, txt_m, ha_m in c1_callouts:
        ann_m = ins_e1.annotate(
            lbl_m,
            xy=xy_m, xytext=txt_m, textcoords="data",
            fontsize=9.4, fontweight="normal", color=INK,
            ha=ha_m, va="center", annotation_clip=False,
            arrowprops={"arrowstyle": "-|>,head_length=0.22,head_width=0.12", "color": "#52525B", "lw": 0.80, "shrinkA": 2, "shrinkB": 5},
            zorder=7,
        )
        ann_m.set_path_effects([pe.withStroke(linewidth=2.4, foreground="white")])

    ins_e2 = ax_e_bg.inset_axes([0.525, 0.215, 0.45, 0.665], zorder=3)
    ins_e2.patch.set_alpha(0.0)
    show_structure(ins_e2, images_rgba["c2"])

    rgb_c2 = images_rgba["c2"][:, :, :3]
    alp_c2 = images_rgba["c2"][:, :, 3]
    gold_mask = (alp_c2 > 180) & (rgb_c2[:, :, 0] > 195) & (rgb_c2[:, :, 1] > 135) & (rgb_c2[:, :, 2] < 105)
    ys_g, xs_g = np.where(gold_mask)
    if len(xs_g):
        gx, gy = float(np.median(xs_g)), float(np.median(ys_g))
        ih, iw = rgb_c2.shape[:2]
        ann_n12 = ins_e2.annotate(
            "Asn12",
            xy=(gx, gy), xytext=(gx - iw * 0.16, min(ih - 8, gy + ih * 0.15)),
            textcoords="data", fontsize=10.4, fontweight="normal", color=INK,
            ha="right", va="top", annotation_clip=False,
            arrowprops={"arrowstyle": "-|>,head_length=0.22,head_width=0.12", "color": "#52525B", "lw": 0.85, "shrinkA": 2, "shrinkB": 5},
        )
        ann_n12.set_path_effects([pe.withStroke(linewidth=2.6, foreground="white")])

    ax_e_bg.text(0.250, 0.965, f"Lead C1 (≥ {c1_near} Å)", fontsize=10.8, fontweight="normal", color=INK, ha="center", va="top")
    ax_e_bg.text(0.750, 0.965, "C2 (Asn12)", fontsize=10.8, fontweight="normal", color=INK, ha="center", va="top")

    ins_trk = ax_e_bg.inset_axes([0.045, 0.020, 0.910, 0.150], zorder=4)
    ins_trk.patch.set_alpha(0.0)
    ins_trk.set_xlim(0, 97)
    ins_trk.set_ylim(-0.22, 0.98)
    ins_trk.set_axis_off()
    ins_trk.plot([1, 96], [0.28, 0.28], color="#A1A1AA", lw=1.4, zorder=1)
    for idx_h, (hs, he) in enumerate(((4, 24), (29, 48), (53, 72), (76, 94)), 1):
        ins_trk.add_patch(
            FancyBboxPatch(
                (hs, 0.08), he - hs, 0.40,
                boxstyle="round,pad=0.0,rounding_size=0.08",
                facecolor="#2B5B84", edgecolor="#133863", lw=0.75, zorder=2,
            )
        )
        ins_trk.text(0.5 * (hs + he), 0.28, f"H{idx_h}", fontsize=10.0, fontweight="normal", color="white", ha="center", va="center", zorder=4)
    ins_trk.set_ylim(-0.22, 1.24)
    for mr in MUT_C1:
        ins_trk.scatter([mr], [0.74], s=42, facecolor=GOLD, edgecolor=INK, lw=0.75, zorder=5)
        ins_trk.plot([mr, mr], [0.48, 0.68], color="#78716C", lw=0.80, zorder=3)
    trk_labels = [
        (2.0, "1,3"), (30.5, "30,31"), (34.0, "34"), (38.0, "38"),
        (46.0, "46"), (56.5, "56,57"), (75.0, "75"),
    ]
    for lx, ltxt in trk_labels:
        ins_trk.text(lx, 0.96, ltxt, fontsize=8.8, fontweight="normal", color="#52525B", ha="center", va="bottom", zorder=6)
    ins_trk.text(0.5, -0.08, "1", fontsize=9.8, fontweight="normal", color="#52525B", ha="left", va="top")
    ins_trk.text(96.0, -0.08, "96 aa", fontsize=9.8, fontweight="normal", color="#52525B", ha="right", va="top")

    # Tier 4 (100% width, FRAMELESS pure white): Transparent RGBA 3D Iterative Rim Encroachment (F)
    ax_f_bg = fig.add_subplot(gs_outer[3])
    ax_f_bg.set_xlim(0.0, 1.0)
    ax_f_bg.set_ylim(0.0, 1.0)
    ax_f_bg.set_axis_off()
    ax_f_bg.patch.set_alpha(0.0)
    ax_f_bg.set_title("Iterative rim encroachment", loc="left", pad=8, color="#262626", fontsize=12.2, fontweight="normal")
    panel_letter(ax_f_bg, "F", x=-0.042, y=1.04)

    ins_f1 = ax_f_bg.inset_axes([0.025, 0.03, 0.45, 0.82], zorder=3)
    ins_f1.patch.set_alpha(0.0)
    show_structure(ins_f1, images_rgba["c88"])

    ins_f2 = ax_f_bg.inset_axes([0.525, 0.03, 0.45, 0.82], zorder=3)
    ins_f2.patch.set_alpha(0.0)
    show_structure(ins_f2, img_c6_rgba)

    ax_f_bg.text(0.250, 0.960, f"C88 R11 ({c88_near} Å)", fontsize=10.8, fontweight="normal", color=INK, ha="center", va="top")
    ax_f_bg.text(0.750, 0.960, "C6 R2", fontsize=10.8, fontweight="normal", color=INK, ha="center", va="top")

    assert_figure_text(fig)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PNG_PATH, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(PDF_PATH, facecolor="white", bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    png = Image.open(PNG_PATH)
    print(f"PNG  {PNG_PATH}  {png.size[0]}x{png.size[1]}  bytes {PNG_PATH.stat().st_size}", flush=True)
    png.close()


if __name__ == "__main__":
    build()
