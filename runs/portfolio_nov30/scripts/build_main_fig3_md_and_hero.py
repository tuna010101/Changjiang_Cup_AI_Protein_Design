#!/usr/bin/env python
"""Hero minibinder MD stability and multi-metric scorecard.

Panel A plots binder Cα RMSD from the five finished 10 ns trajectories.
The series is the quantity stored in md_summary.csv: each frame is optimally
superposed on frame 0 by binder Cα, then RMSD is taken, and the reported mean
drops frame 0 (the reference, whose RMSD is zero). That matches md.rmsd.

Panel B is the top-7 hero scorecard. Empty MD and 9XEA cells stay blank of
invented numbers.
"""

from __future__ import annotations

import csv
import struct
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import ConnectionPatch
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import f4p_style

ROOT = Path("/root/autodl-tmp/changjiang")
TRAJ = ROOT / "runs/portfolio_nov30/p1_md_openmm/trajs"
MD_CSV = ROOT / "runs/portfolio_nov30/p1_md_openmm/md_summary.csv"
FUNNEL = ROOT / "runs/portfolio_nov30/funnel_report.tsv"
AF2 = ROOT / "runs/portfolio_nov30/p1_af2ig_true_ig/af2ig_true_summary.csv"
FOLD = ROOT / "runs/portfolio_nov30/exp_9xea_tmd/9xea_folding_summary.tsv"
THUMBS = ROOT / "runs/portfolio_nov30/pymol_renders/thumbs"
OUT_PNG = ROOT / "docs/figures/main_fig3_hero_md_stability.png"
OUT_PDF = ROOT / "docs/figures/main_fig3_hero_md_stability.pdf"

# design_id, cluster, short route tag requested on the trajectory labels.
TRACES = (
    ("il7ra_wide_L92_rank_1", "C42", "PXDesign", "green"),
    ("il7ra_core_L90_rank_5__mpnn_surf_8", "C47", "Evo", "purple"),
    ("boltz2_core_L96_b011_r0__mpnn_surf_6", "C1", "Evo", "blue_dark"),
    ("il7ra_wide_L80_rank_1__mpnn_surf_4", "C6", "Evo", "amber"),
    ("boltz2_core_L80_b002_r0__ng_14", "C2", "Evo", "red"),
)
HERO_ORDER = (1, 42, 2, 6, 47, 26, 16)
DT_NS = 0.020  # 5000 steps x 4 fs


def read_dcd_xyz(path: Path) -> np.ndarray:
    data = path.read_bytes()
    pos = 0

    def record() -> bytes:
        nonlocal pos
        (nbytes,) = struct.unpack_from("<i", data, pos)
        pos += 4
        blob = data[pos : pos + nbytes]
        pos += nbytes
        (end,) = struct.unpack_from("<i", data, pos)
        pos += 4
        if nbytes != end or len(blob) != nbytes:
            raise RuntimeError(f"Broken DCD record in {path.name}")
        return blob

    header = record()
    if header[:4] != b"CORD":
        raise RuntimeError(f"{path.name} is not a CORD DCD")
    nframes = struct.unpack("<21i", header)[1]
    record()
    natom = struct.unpack("<i", record()[:4])[0]
    xyz = np.empty((nframes, natom, 3), dtype=np.float64)
    for frame in range(nframes):
        record()  # periodic cell
        xyz[frame, :, 0] = np.frombuffer(record(), dtype="<f4")
        xyz[frame, :, 1] = np.frombuffer(record(), dtype="<f4")
        xyz[frame, :, 2] = np.frombuffer(record(), dtype="<f4")
    if pos != len(data):
        raise RuntimeError(f"{path.name} has {len(data) - pos} unread bytes")
    return xyz


def ca_indices(pdb: Path, chain: str) -> np.ndarray:
    found = []
    index = 0
    with pdb.open() as handle:
        for line in handle:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if line[12:16].strip() == "CA" and line[21] == chain:
                found.append(index)
            index += 1
    if not found:
        raise RuntimeError(f"No Cα in chain {chain} of {pdb.name}")
    return np.asarray(found, dtype=int)


def binder_ca_rmsd(xyz: np.ndarray, binder: np.ndarray) -> np.ndarray:
    """Optimally aligned binder Cα RMSD versus frame 0, in angstroms."""
    mobile = xyz[:, binder, :]
    target = mobile[0]
    center_m = mobile.mean(axis=1)
    center_t = target.mean(axis=0)
    centered = mobile - center_m[:, None, :]
    cov = np.einsum("fni,nj->fij", centered, target - center_t)
    left, _singular, right = np.linalg.svd(cov)
    rotation = left @ right
    flipped = np.linalg.det(rotation) < 0
    if np.any(flipped):
        left = left.copy()
        left[flipped, :, -1] *= -1.0
        rotation = left @ right
    aligned = np.einsum("fni,fij->fnj", centered, rotation) + center_t
    delta = aligned - target
    return np.sqrt((delta * delta).sum(axis=2).mean(axis=1))


def rolling_mean(values: np.ndarray, window: int = 11) -> np.ndarray:
    if window % 2 == 0 or window < 3:
        raise ValueError("window must be an odd integer >= 3")
    pad = window // 2
    padded = np.pad(values, pad, mode="edge")
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(padded, kernel, mode="valid")


def load_table(path: Path, delimiter: str) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def load_thumbs() -> dict[str, Image.Image]:
    thumbs = {}
    for cluster in HERO_ORDER:
        path = THUMBS / f"C{cluster}.png"
        if not path.is_file():
            continue
        image = Image.open(path).convert("RGBA")
        arr = np.asarray(image)
        visible = (arr[:, :, 3] > 24) & (arr[:, :, :3].min(axis=2) < 248)
        if not bool(visible.any()):
            image.close()
            continue
        rows = np.flatnonzero(visible.any(axis=1))
        cols = np.flatnonzero(visible.any(axis=0))
        crop = arr[int(rows[0]) : int(rows[-1]) + 1, int(cols[0]) : int(cols[-1]) + 1]
        alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
        flat = crop[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        rgb = Image.fromarray(flat.astype(np.uint8), mode="RGB")
        side = max(rgb.size)
        canvas = Image.new("RGB", (side, side), "white")
        canvas.paste(rgb, ((side - rgb.width) // 2, (side - rgb.height) // 2))
        rgb.close()
        image.close()
        thumbs[f"C{cluster}"] = canvas
    return thumbs


def trajectory_series() -> list[dict]:
    summary = {row["design_id"]: row for row in load_table(MD_CSV, ",")}
    series = []
    for design_id, cluster, route, color_key in TRACES:
        folder = TRAJ / design_id
        xyz = read_dcd_xyz(folder / f"{design_id}_prod.dcd")
        binder = ca_indices(folder / f"{design_id}_dry.pdb", "B")
        rmsd = binder_ca_rmsd(xyz, binder)
        if xyz.shape[0] != 500:
            raise RuntimeError(f"{design_id} has {xyz.shape[0]} frames, expected 500")
        body = rmsd[1:]
        official = summary[design_id]
        checks = {
            "mean": (float(body.mean()), float(official["md_binder_rmsd_mean_A"])),
            "max": (float(body.max()), float(official["md_binder_rmsd_max_A"])),
            "last2": (float(rmsd[-100:].mean()), float(official["md_binder_rmsd_last2ns_A"])),
        }
        for name, (got, expect) in checks.items():
            if abs(round(got, 3) - round(expect, 3)) > 1e-9:
                raise RuntimeError(f"{design_id} {name} {got:.4f} != csv {expect:.3f}")
        # Saved every 0.02 ns from 0.02 ns. Index k is at (k + 1) * 0.02 ns.
        # Frame 0 is the alignment reference (RMSD 0) and is omitted, matching the CSV mean.
        time_ns = (np.arange(1, rmsd.size) + 1) * DT_NS
        # Final window is the last 1 ns (through t = 10 ns), not the last frame.
        # The last frame swaps C1 and C47 and makes the callout leaders cross.
        final_rmsd = float(body[time_ns >= 9.0].mean())
        series.append(
            {
                "design_id": design_id,
                "cluster": cluster,
                "route": route,
                "color": f4p_style.F4P[color_key],
                "time": time_ns,
                "rmsd": body,
                "smooth": rolling_mean(body, 11),
                "mean": float(body.mean()),
                "final_rmsd": final_rmsd,
                "persist": float(official["md_epi16_contact_persistence"]),
                "hbond": float(official["md_hbond_mean"]),
                "salt": float(official["md_saltbridge_mean"]),
            }
        )
        print(
            f"  {cluster} {design_id} mean {body.mean():.4f} "
            f"(csv {official['md_binder_rmsd_mean_A']}) "
            f"max {body.max():.4f} last2 {rmsd[-100:].mean():.4f} "
            f"last1 {final_rmsd:.4f}",
            flush=True,
        )
    return series


def hero_matrix(traces: list[dict]) -> tuple[list[dict], list[str]]:
    funnel = {int(row["cluster_raw"]): row for row in load_table(FUNNEL, "\t")}
    af2 = {row["design_id"]: row for row in load_table(AF2, ",")}
    folds = [
        row for row in load_table(FOLD, "\t")
        if row["stoichiometry"] == "1:1" and row["receptor_form"] == "V253G"
    ]
    by_cluster = {int(row["cluster_raw"]): row for row in folds}
    if len(by_cluster) != 6 or any(row["pocket_perturbed"] != "0" for row in folds):
        raise RuntimeError("9XEA V253G pocket audit is not 0/6")
    md_by_cluster = {item["cluster"]: item for item in traces}
    columns = [
        "5-seed\nESMFold2",
        "Protenix /\nBoltz-2 min",
        "Chai-1 ipTM\n(3-seed)",
        "AF2-IG\nipAE (Å)",
        "10 ns MD\npersist. + HB/SB",
        "9XEA V253G\nipSAE",
    ]
    rows = []
    for cluster in HERO_ORDER:
        src = funnel[cluster]
        af2_row = af2[src["design_id"]]
        ipae_funnel = float(src["true_ig_ipae_A_mean"])
        ipae_af2 = float(af2_row["true_ig_ipae_A_mean"])
        if abs(ipae_funnel - ipae_af2) > 0.002:
            raise RuntimeError(f"C{cluster} ipAE disagrees between funnel and AF2-IG")
        orth = min(float(src["ptx_min_med"]), float(src["btz_min_med"]))
        record = {
            "cluster": cluster,
            "label": f"C{cluster}",
            "values": [
                float(src["esm_mean"]),
                orth,
                float(src["chai_med"]),
                ipae_af2,
                None,
                None,
            ],
            "text": ["", "", "", "", "", ""],
            "higher_better": [True, True, True, False, True, True],
        }
        record["text"][0] = f"{record['values'][0]:.3f}"
        record["text"][1] = f"{record['values'][1]:.3f}"
        record["text"][2] = f"{record['values'][2]:.3f}"
        record["text"][3] = f"{record['values'][3]:.2f}"
        md_row = md_by_cluster.get(f"C{cluster}")
        if md_row is None:
            record["text"][4] = "MD queued"
        else:
            record["values"][4] = 100.0 * md_row["persist"]
            record["text"][4] = f"{record['values'][4]:.0f}%\n{md_row['hbond']:.1f} / {md_row['salt']:.1f}"
        fold = by_cluster.get(cluster)
        if fold is None:
            record["text"][5] = "n.d."
        else:
            record["values"][5] = float(fold["ipsae_max"])
            record["text"][5] = f"{record['values'][5]:.3f}"
        rows.append(record)
    esm = [row["values"][0] for row in rows]
    orth = [row["values"][1] for row in rows]
    chai = [row["values"][2] for row in rows]
    ipae = [row["values"][3] for row in rows]
    ipsae = [row["values"][5] for row in rows if row["values"][5] is not None]
    persist = [row["values"][4] for row in rows if row["values"][4] is not None]
    if not (0.847 <= min(esm) and max(esm) <= 0.899):
        raise RuntimeError(f"ESM range {min(esm):.3f}-{max(esm):.3f}")
    if not (0.749 <= min(orth) and max(orth) <= 0.851):
        raise RuntimeError(f"orthogonal range {min(orth):.3f}-{max(orth):.3f}")
    if not (0.633 <= min(chai) and max(chai) <= 0.810):
        raise RuntimeError(f"Chai range {min(chai):.3f}-{max(chai):.3f}")
    if not (4.83 <= min(ipae) and max(ipae) <= 5.66):
        raise RuntimeError(f"ipAE range {min(ipae):.2f}-{max(ipae):.2f}")
    if not (69.0 <= min(persist) and max(persist) <= 91.5):
        raise RuntimeError(f"MD persistence range {min(persist):.1f}-{max(persist):.1f}")
    if not (0.803 <= min(ipsae) and max(ipsae) <= 0.896):
        raise RuntimeError(f"9XEA ipSAE range {min(ipsae):.3f}-{max(ipsae):.3f}")
    if sum(row["text"][4] == "MD queued" for row in rows) != 2:
        raise RuntimeError("expected exactly two MD-queued heroes")
    if sum(row["text"][5] == "n.d." for row in rows) != 1:
        raise RuntimeError("expected exactly one hero without a 9XEA ipSAE")
    return rows, columns


def normalize(rows: list[dict]) -> np.ndarray:
    matrix = np.full((len(rows), 6), np.nan, dtype=float)
    for col in range(6):
        present = [(i, rows[i]["values"][col]) for i in range(len(rows)) if rows[i]["values"][col] is not None]
        vals = np.array([value for _i, value in present], dtype=float)
        lo, hi = float(vals.min()), float(vals.max())
        span = hi - lo
        higher = rows[0]["higher_better"][col]
        for index, value in present:
            if span < 1e-8:
                score = 1.0
            elif higher:
                score = (value - lo) / span
            else:
                score = (hi - value) / span
            matrix[index, col] = score
    return matrix


def add_thumb(ax, image: Image.Image, xy, zoom: float) -> None:
    box = AnnotationBbox(
        OffsetImage(np.asarray(image), zoom=zoom, resample=True),
        xy,
        frameon=False,
        box_alignment=(0.5, 0.5),
        pad=0.0,
        annotation_clip=False,
        zorder=5,
    )
    ax.add_artist(box)


def draw(traces: list[dict], rows: list[dict], columns: list[str], thumbs: dict[str, Image.Image]) -> None:
    f4p_style.apply_f4p_style("compact")
    fig = plt.figure(figsize=(14.5, 5.8), dpi=300)
    # Right panel is wider so the fontsize-8 scorecard labels keep a clear gap.
    outer = fig.add_gridspec(
        1, 2,
        width_ratios=[1.04, 1.32],
        left=0.055,
        right=0.975,
        bottom=0.145,
        top=0.80,
        wspace=0.12,
    )
    left = outer[0].subgridspec(1, 2, width_ratios=[1.46, 0.54], wspace=0.02)
    right = outer[1].subgridspec(1, 3, width_ratios=[0.165, 1.38, 0.046], wspace=0.045)
    ax = fig.add_subplot(left[0, 0])
    side = fig.add_subplot(left[0, 1])
    names = fig.add_subplot(right[0, 0])
    heat = fig.add_subplot(right[0, 1])
    cax = fig.add_subplot(right[0, 2])

    ink = f4p_style.F4P["ink"]
    ax.axhspan(0.0, 2.0, color=f4p_style.F4P["green_pale"], alpha=0.95, zorder=0, linewidth=0)
    ax.axhline(2.0, color=f4p_style.F4P["green_dark"], lw=0.8, ls=(0, (3.2, 1.6)), zorder=1)
    ax.axhline(5.0, color=f4p_style.F4P["red_dark"], lw=0.95, ls=(0, (4.5, 2.0)), zorder=1)
    for item in traces:
        ax.plot(item["time"], item["rmsd"], color=item["color"], lw=0.7, alpha=0.20, solid_capstyle="round", zorder=2)
        ax.plot(item["time"], item["smooth"], color=item["color"], lw=2.0, solid_capstyle="round", zorder=3)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 5.45)
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Binder Fold Cα RMSD (Å)")
    ax.set_title("10 ns explicit-solvent stability", loc="left", pad=8)
    ax.annotate(
        "≤ 2.0 Å locked",
        xy=(1.05, 2.0),
        xytext=(1.05, 3.05),
        ha="left",
        va="bottom",
        fontsize=7.4,
        color=f4p_style.F4P["green_dark"],
        arrowprops={"arrowstyle": "-", "color": f4p_style.F4P["green_dark"], "lw": 0.6},
        zorder=4,
    )
    ax.text(0.18, 5.08, "5.0 Å ceiling", color=f4p_style.F4P["red_dark"], fontsize=7.4, ha="left", va="bottom", zorder=4)
    f4p_style.add_panel_label(ax, "A", x=-0.12, y=1.08, fontsize=15)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.2)

    # Rank callouts by the last-1 ns window, highest at the top. Anchoring on
    # that same height keeps every leader monotonic, so none of them cross.
    ends = sorted(traces, key=lambda item: float(item["final_rmsd"]))
    ranked = [item["cluster"] for item in reversed(ends)]
    if ranked != ["C6", "C2", "C1", "C47", "C42"]:
        raise RuntimeError(f"final-window callout order {ranked}")
    side.set_xlim(0.0, 1.0)
    side.set_ylim(ax.get_ylim())
    side.axis("off")
    y_rows = np.linspace(0.34, 2.18, len(ends))
    for item, y_row in zip(ends, y_rows):
        add_thumb(side, thumbs[item["cluster"]], (0.11, y_row), zoom=0.030)
        side.text(
            0.24,
            y_row,
            f"{item['cluster']} ({item['route']}): {item['mean']:.2f} Å",
            color=item["color"],
            fontsize=7.5,
            ha="left",
            va="center",
            zorder=6,
        )
        link = ConnectionPatch(
            xyA=(float(item["time"][-1]), float(item["final_rmsd"])),
            coordsA=ax.transData,
            xyB=(0.02, y_row),
            coordsB=side.transData,
            color=f4p_style.F4P["mid_gray"],
            lw=0.6,
            zorder=1,
        )
        link.set_clip_on(False)
        fig.add_artist(link)

    score = normalize(rows)
    cmap = LinearSegmentedColormap.from_list(
        "f4p_score",
        ["#F4F7FB", "#A9C3DE", "#0F4D92"],
    )
    cmap.set_bad("#EEF0F2")
    heat.imshow(
        np.ma.masked_invalid(score),
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        aspect="auto",
        interpolation="nearest",
        origin="upper",
        extent=(-0.5, 5.5, len(rows) - 0.5, -0.5),
    )
    for index, row in enumerate(rows):
        for col in range(6):
            value = score[index, col]
            if np.isnan(value):
                color = f4p_style.F4P["mid_gray"]
            elif value >= 0.58:
                color = "white"
            else:
                color = ink
            heat.text(
                col,
                index,
                row["text"][col],
                ha="center",
                va="center",
                fontsize=6.5 if "\n" in row["text"][col] or row["text"][col] in {"MD queued", "n.d."} else 7.4,
                color=color,
                linespacing=1.05,
                zorder=4,
            )
    heat.set_xticks(range(6))
    heat.set_xticklabels(columns, fontsize=8.0)
    heat.tick_params(axis="x", length=0, pad=3)
    heat.set_yticks([])
    heat.set_xlim(-0.5, 5.5)
    heat.set_ylim(len(rows) - 0.5, -0.5)
    for spine in heat.spines.values():
        spine.set_visible(False)
    heat.grid(False)
    heat.set_xlabel("")
    heat.set_title("Hero scorecard (column-normalized, 0/6 9XEA-perturbed)", loc="left", pad=6)
    f4p_style.add_panel_label(names, "B", x=-0.02, y=1.08, fontsize=15)

    names.set_xlim(0.0, 1.0)
    names.set_ylim(len(rows) - 0.5, -0.5)
    names.axis("off")
    for index, row in enumerate(rows):
        add_thumb(names, thumbs[row["label"]], (0.28, index), zoom=0.048)
        names.text(0.98, index, row["label"], ha="right", va="center", fontsize=8.0, color=ink)

    mappable = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0.0, 1.0))
    bar = fig.colorbar(mappable, cax=cax)
    bar.outline.set_linewidth(0.6)
    bar.outline.set_edgecolor(f4p_style.F4P["dark_gray"])
    bar.set_ticks([0.0, 1.0])
    bar.set_ticklabels(["low", "high"])
    cax.tick_params(length=2.2, width=0.6, labelsize=6.5)
    cax.grid(False)

    if fig.texts:
        raise RuntimeError("figure-level footer text is not allowed")
    blob = "\n".join(text.get_text() for text in fig.findobj(match=lambda obj: obj.__class__.__name__ == "Text"))
    if any("\u4e00" <= char <= "\u9fff" for char in blob):
        raise RuntimeError("Chinese text in the figure")

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=300)
    fig.savefig(OUT_PDF)
    plt.close(fig)


def main() -> None:
    source = Path(__file__).read_text(encoding="utf-8")
    if any("\u4e00" <= char <= "\u9fff" for char in source):
        raise RuntimeError("Chinese character in the figure script")
    print("RMSD check against md_summary.csv", flush=True)
    traces = trajectory_series()
    rows, columns = hero_matrix(traces)
    thumbs = load_thumbs()
    missing = [f"C{cluster}" for cluster in HERO_ORDER if f"C{cluster}" not in thumbs]
    if missing:
        raise RuntimeError(f"missing thumbnails: {missing}")
    draw(traces, rows, columns, thumbs)
    with Image.open(OUT_PNG) as image:
        expected = (int(round(14.5 * 300)), int(round(5.8 * 300)))
        if image.size != expected:
            raise RuntimeError(f"PNG size {image.size} != {expected}")
        print(f"  png {image.size[0]} x {image.size[1]} bytes {OUT_PNG.stat().st_size}", flush=True)
    print(f"  pdf bytes {OUT_PDF.stat().st_size}", flush=True)
    print(f"  wrote {OUT_PNG}", flush=True)
    print(f"  wrote {OUT_PDF}", flush=True)


if __name__ == "__main__":
    main()
