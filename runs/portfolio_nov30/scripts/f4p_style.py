"""Shared publication style and Studio-PyMOL helpers.

Provenance
----------
Studied from ``ChenLiu-1996/figures4papers`` (cloned house style, not a
vendored copy of their scripts):

* ``scientific-figure-making/references/design-theory.md``
  Minimalist spines (top and right off), Helvetica / Arial sans stack,
  compact figures at font size 15-16 with spine width 2, large comparison
  bars at font size 24 with spine width 3, frameless legends, ``dpi=300``
  (600 only for the densest ImmunoStruct bars), ``tight_layout(pad=2)``,
  and ``svg.fonttype = none`` when vector text must stay editable.
* ``scientific-figure-making/references/api.md``
  Semantic ``PALETTE``: ``blue_main #0F4D92``, ``blue_secondary #3775BA``,
  greens ``#DDF3DE / #AADCA9 / #8BCF8B``, reds ``#F6CFCB / #E9A6A1 / #B64342``,
  neutral ``#CFCECE``, highlight ``#FFD700``, teal ``#42949E``, violet ``#9A4D8E``.
* Script-level neutrals used across ``figure_*``: ``#272727``, ``#4D4D4D``,
  ``#767676``, ``#CFCECE``. Anchor blue ``#0F4D92`` is the method color in
  VIGIL, MACL, RNAGenScape, and CellSpliceNet. ``#2E8B57`` is the positive
  green in ``figure_MACL/plot_overview.py``.
* Seaborn is not a global theme in that repo. The only call is
  ``sns.heatmap`` in ``figure_ophthal_review/plot_composition.py``, so this
  module styles through Matplotlib rcParams (which seaborn inherits) and does
  not import seaborn.

NPG / Nature colors folded into the same semantic roles: sky ``#4DBBD5``,
green ``#00A087``, cinnabar ``#E64B35``. Amber ``#D9822B``, gold ``#E69F00``,
purple ``#6C5B7B``, and magenta ``#882255`` are the warm and cool accents.
Gold and magenta match the Okabe-Ito pair already used for molecular figures
in this portfolio.

This module keeps the figures4papers hierarchy (sans, no top/right spine,
frameless legend, 300 dpi, editable TrueType) and uses thinner journal spines
(1.2 compact / 1.6 wide) plus a faint gray grid. Panel letters sit above the
axes. There is no bottom credit line.

PyMOL is not imported here. Pass an already-constructed ``cmd`` proxy so the
module stays importable on CPU-only machines.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
from PIL import Image

__all__ = [
    "F4P",
    "FONT_STACK",
    "F4P_SCALES",
    "FIGURES4PAPERS_PALETTE",
    "PYMOL_F4P_COLORS",
    "apply_f4p_style",
    "add_panel_label",
    "apply_studio_pymol_style",
    "set_pymol_f4p_colors",
    "tight_crop_png",
]


# figures4papers design-theory.md §9 / api.md, kept under the original names.
FIGURES4PAPERS_PALETTE = {
    "blue_main": "#0F4D92",
    "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE",
    "green_2": "#AADCA9",
    "green_3": "#8BCF8B",
    "red_1": "#F6CFCB",
    "red_2": "#E9A6A1",
    "red_strong": "#B64342",
    "neutral": "#CFCECE",
    "highlight": "#FFD700",
    "teal": "#42949E",
    "violet": "#9A4D8E",
}

# Working palette. Keys are the portfolio names; hex values that also appear
# in figures4papers are the same codes, not approximations.
F4P = {
    # Anchor blues (figures4papers blue_main / blue_secondary + NPG sky).
    "blue_dark": "#0F4D92",
    "blue": "#3775BA",
    "sky": "#4DBBD5",
    "blue_soft": "#CFE2F3",
    # Positive / gain greens (MACL #2E8B57, NPG #00A087, figures4papers greens).
    "green_dark": "#2E8B57",
    "green": "#00A087",
    "green_mid": "#8BCF8B",
    "green_light": "#AADCA9",
    "green_pale": "#DDF3DE",
    # Contrast / warning warms (figures4papers reds + NPG cinnabar).
    "red_dark": "#B64342",
    "red": "#E64B35",
    "red_light": "#E9A6A1",
    "red_pale": "#F6CFCB",
    # Accents.
    "amber": "#D9822B",
    "gold": "#E69F00",
    "purple": "#6C5B7B",
    "magenta": "#882255",
    # Neutrals (figures4papers script grays + a cool page tint).
    "ink": "#272727",
    "dark_gray": "#4D4D4D",
    "mid_gray": "#767676",
    "light_gray": "#CFCECE",
    "bg_tint": "#F7F8FA",
}

# Priority order requested for journal figures. ``font.family = "sans-serif"``
# plus this list is the quiet Matplotlib fallback: Helvetica, then Arial, then
# DejaVu Sans (always present). Putting the same list on ``font.family`` makes
# Matplotlib warn once per missing face.
FONT_STACK = ["Lato", "Helvetica", "Arial", "DejaVu Sans", "sans-serif"]


def _register_lato_fonts() -> None:
    lato_dir = Path("/usr/share/fonts/truetype/lato")
    if not lato_dir.is_dir():
        return
    existing = {Path(f.fname).name for f in mpl.font_manager.fontManager.ttflist if getattr(f, "fname", None)}
    for ttf in sorted(lato_dir.glob("Lato-*.ttf")):
        if ttf.name not in existing:
            try:
                mpl.font_manager.fontManager.addfont(str(ttf))
            except Exception:
                pass


_register_lato_fonts()

# Journal scale. figures4papers uses 16/2 (compact) and 24/3 (large bars);
# these presets keep that hierarchy with the thinner spines requested here.
F4P_SCALES = {
    "compact": {
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.linewidth": 1.2,
        "lines.linewidth": 1.35,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.major.pad": 2.5,
        "ytick.major.pad": 2.5,
        "axes.labelpad": 3.5,
        "axes.titlepad": 6.0,
    },
    "wide": {
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "axes.linewidth": 1.6,
        "lines.linewidth": 1.8,
        "xtick.major.size": 4.2,
        "ytick.major.size": 4.2,
        "xtick.major.width": 1.25,
        "ytick.major.width": 1.25,
        "xtick.major.pad": 3.5,
        "ytick.major.pad": 3.5,
        "axes.labelpad": 5.0,
        "axes.titlepad": 8.0,
    },
}

# PyMOL color name -> F4P key.
# Surface is the pale shell; receptor and mid blue are the structural blue;
# f4p_blue is the dark anchor used for emphasis.
PYMOL_F4P_COLORS = {
    "f4p_surface": "blue_soft",
    "f4p_receptor": "blue",
    "f4p_blue": "blue_dark",
    "f4p_blue_mid": "blue",
    "f4p_green": "green",
    "f4p_red": "red",
    "f4p_amber": "amber",
    "f4p_gold": "gold",
    "f4p_purple": "purple",
}

_CYCLE = [
    "blue_dark",
    "green",
    "red",
    "sky",
    "amber",
    "purple",
    "blue",
    "green_dark",
    "gold",
    "magenta",
]


def _hex_to_rgb01(hex_color: str) -> list[float]:
    text = hex_color.strip().lstrip("#")
    if len(text) != 6:
        raise ValueError(f"Expected a 6-digit hex color, got {hex_color!r}")
    return [int(text[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]


def apply_f4p_style(scale: str = "compact") -> dict:
    """Apply the shared Matplotlib house style.

    Parameters
    ----------
    scale
        ``"compact"`` for paper subpanels (spine width 1.2) or ``"wide"``
        for comparison strips (spine width 1.6).

    Returns
    -------
    dict
        The rcParams that were written. Call this before creating figures.
        Open figures are left untouched. No footer text is added.
    """
    key = str(scale).strip().lower()
    if key not in F4P_SCALES:
        known = ", ".join(sorted(F4P_SCALES))
        raise ValueError(f"Unknown scale {scale!r}. Expected one of: {known}")

    sized = F4P_SCALES[key]
    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": list(FONT_STACK),
        "font.size": sized["font.size"],
        "text.color": F4P["ink"],
        "axes.unicode_minus": False,
        "axes.titlesize": sized["axes.titlesize"],
        "axes.titleweight": "regular",
        "axes.titlepad": sized["axes.titlepad"],
        "axes.labelsize": sized["axes.labelsize"],
        "axes.labelcolor": F4P["ink"],
        "axes.labelpad": sized["axes.labelpad"],
        "axes.linewidth": sized["axes.linewidth"],
        "axes.edgecolor": F4P["ink"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.facecolor": "white",
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=[F4P[name] for name in _CYCLE]),
        "grid.color": F4P["light_gray"],
        "grid.alpha": 0.28,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.labelsize": sized["xtick.labelsize"],
        "ytick.labelsize": sized["ytick.labelsize"],
        "xtick.color": F4P["ink"],
        "ytick.color": F4P["ink"],
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.top": False,
        "ytick.right": False,
        "xtick.bottom": True,
        "ytick.left": True,
        "xtick.major.size": sized["xtick.major.size"],
        "ytick.major.size": sized["ytick.major.size"],
        "xtick.major.width": sized["xtick.major.width"],
        "ytick.major.width": sized["ytick.major.width"],
        "xtick.major.pad": sized["xtick.major.pad"],
        "ytick.major.pad": sized["ytick.major.pad"],
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "lines.linewidth": sized["lines.linewidth"],
        "patch.linewidth": 0.6,
        "legend.frameon": False,
        "legend.fontsize": sized["legend.fontsize"],
        "legend.fancybox": False,
        "legend.edgecolor": "none",
        "figure.facecolor": "white",
        "figure.edgecolor": "white",
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "savefig.dpi": 300,
        "savefig.transparent": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
    mpl.rcParams.update(rc)
    return rc


def add_panel_label(ax, letter, x=-0.10, y=1.06, fontsize=13):
    """Place a bold panel letter above the axes.

    The anchor is axes-fraction coordinates. The default ``(-0.10, 1.06)``
    sits in the upper-left margin. Nothing is written along the bottom edge:
    publication panels do not carry a footer credit line.

    Returns the ``Text`` artist.
    """
    return ax.text(
        x,
        y,
        str(letter),
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color=F4P["ink"],
        ha="left",
        va="bottom",
        clip_on=False,
        zorder=10,
    )


def set_pymol_f4p_colors(cmd) -> dict[str, list[float]]:
    """Define Studio-PyMOL colors that match :data:`F4P`.

    Names defined: ``f4p_surface``, ``f4p_receptor``, ``f4p_blue``,
    ``f4p_blue_mid``, ``f4p_green``, ``f4p_red``, ``f4p_amber``,
    ``f4p_gold``, ``f4p_purple``.

    Returns a mapping of PyMOL name to RGB triples in 0-1.
    """
    applied: dict[str, list[float]] = {}
    for name, key in PYMOL_F4P_COLORS.items():
        rgb = _hex_to_rgb01(F4P[key])
        cmd.set_color(name, rgb)
        applied[name] = rgb
    return applied


def apply_studio_pymol_style(cmd, surface_transparency=0.45) -> None:
    """Smooth sculptural PyMOL shading for publication ray traces.

    ``ray_trace_mode 0`` is required. Mode 1 draws a black ink outline that
    breaks translucent surfaces into jagged dark edges. Ambient occlusion,
    four lights, and a soft specular keep the form readable without that
    outline. The background is forced opaque white so exported PNGs can be
    cropped by :func:`tight_crop_png`.

    Also registers the ``f4p_*`` colors from :func:`set_pymol_f4p_colors`.
    """
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("opaque_background", 1)
    cmd.set("ray_trace_mode", 0)  # CRITICAL: smooth sculptural shading, NO ugly black ink outline!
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
    cmd.set("cartoon_oval_length", 1.30)
    cmd.set("cartoon_oval_width", 0.28)
    cmd.set("cartoon_loop_radius", 0.22)
    cmd.set("cartoon_smooth_loops", 1)
    cmd.set("stick_radius", 0.22)
    cmd.set("sphere_scale", 0.55)
    cmd.set("transparency", surface_transparency)
    set_pymol_f4p_colors(cmd)


def tight_crop_png(path, pad=22, white_thresh=250):
    """Trim excess white margin from a ray-traced PyMOL PNG.

    Foreground is any pixel with a channel below ``white_thresh``. The crop
    is the foreground bounding box plus a uniform ``pad``-pixel white border.
    The file is overwritten as RGB (alpha is composited onto pure white) and
    the original DPI metadata is kept when present.

    Returns the path that was written. A fully white image is resaved as
    exact RGB white and otherwise left at its original size.
    """
    if pad < 0:
        raise ValueError(f"pad must be >= 0, got {pad}")
    if not 0 <= int(white_thresh) <= 255:
        raise ValueError(f"white_thresh must be in 0..255, got {white_thresh}")

    destination = Path(path)
    image = Image.open(destination)
    dpi = image.info.get("dpi", (300, 300))
    if image.mode == "RGBA":
        flat = Image.new("RGB", image.size, (255, 255, 255))
        flat.paste(image, mask=image.getchannel("A"))
        image.close()
        image = flat
    else:
        converted = image.convert("RGB")
        if converted is not image:
            image.close()
        image = converted

    pixels = np.asarray(image, dtype=np.uint8)
    content = np.any(pixels < int(white_thresh), axis=2)
    if not bool(content.any()):
        blank = Image.new("RGB", image.size, (255, 255, 255))
        blank.save(destination, format="PNG", dpi=dpi)
        image.close()
        return destination

    rows = np.flatnonzero(content.any(axis=1))
    cols = np.flatnonzero(content.any(axis=0))
    top = int(rows[0])
    bottom = int(rows[-1])
    left = int(cols[0])
    right = int(cols[-1])
    cropped = pixels[top : bottom + 1, left : right + 1]
    height, width = cropped.shape[:2]
    border = int(pad)
    canvas = np.full((height + 2 * border, width + 2 * border, 3), 255, dtype=np.uint8)
    canvas[border : border + height, border : border + width] = cropped
    Image.fromarray(canvas, mode="RGB").save(destination, format="PNG", dpi=dpi)
    image.close()
    return destination
