#!/usr/bin/env python3
"""True RGBA transparent background matting for PyMOL ray-traced protein renders.

Guarantees:
1. Preserves native PyMOL alpha channel whenever present (e.g. thumbs/*.png after
   trimming outer 14-px border).
2. For RGB or white-composited PyMOL renders (e.g. v2_assets/*.png, panel_membrane.png),
   identifies the exterior-connected white background via flood-fill from image borders
   (so interior white specular highlights inside protein surfaces stay 100% opaque
   alpha = 255), unpremultiplies anti-aliased edge pixels against white [255, 255, 255]
   to eliminate white halos, and sets exterior background alpha = 0.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage


def load_protein_rgba(path: Path, pad: int = 6, trim_thumbs: bool = True) -> np.ndarray:
    """Load a PyMOL render as tight-cropped RGBA uint8 with transparent background (alpha=0)."""
    im = Image.open(path).convert("RGBA")
    arr = np.asarray(im, dtype=np.uint8).copy()

    if trim_thumbs and "thumbs" in str(path) and arr.shape[0] > 34 and arr.shape[1] > 34:
        arr = arr[14:-14, 14:-14].copy()

    # Case 1: Image already has true PyMOL alpha transparency
    if int(arr[:, :, 3].min()) < 32:
        fg_mask = arr[:, :, 3] > 8
        if fg_mask.any():
            ys, xs = np.where(fg_mask)
            y0 = max(0, int(ys.min()) - pad)
            y1 = min(arr.shape[0], int(ys.max()) + pad + 1)
            x0 = max(0, int(xs.min()) - pad)
            x1 = min(arr.shape[1], int(xs.max()) + pad + 1)
            return arr[y0:y1, x0:x1]
        return arr

    # Case 2: White-composited PyMOL render -> exterior-connected flood-fill + edge unpremultiply
    rgb = arr[:, :, :3].astype(np.float32)
    min_c = rgb.min(axis=2)
    max_diff = rgb.max(axis=2) - min_c

    # Candidate near-white neutral pixels
    near_white = (min_c >= 242.0) & (max_diff <= 14.0)

    # Connected components touching any of the 4 exterior borders
    labeled, _ = ndimage.label(near_white)
    border_labels = set()
    border_labels.update(np.unique(labeled[0, :]).tolist())
    border_labels.update(np.unique(labeled[-1, :]).tolist())
    border_labels.update(np.unique(labeled[:, 0]).tolist())
    border_labels.update(np.unique(labeled[:, -1]).tolist())
    border_labels.discard(0)

    if border_labels:
        ext_bg = np.isin(labeled, list(border_labels))
    else:
        ext_bg = np.zeros(rgb.shape[:2], dtype=bool)

    # 2-pixel anti-aliased transition rim around the exterior background
    edge_band = ndimage.binary_dilation(ext_bg, iterations=2) & (~ext_bg)

    alpha = np.ones(rgb.shape[:2], dtype=np.float32)
    alpha[ext_bg] = 0.0

    # Smooth alpha ramp & color unpremultiplication on the 2-px silhouette rim
    if edge_band.any():
        whiteness = (255.0 - rgb[edge_band]).max(axis=1) / 26.0
        a_edge = np.clip(whiteness, 0.0, 1.0)
        alpha[edge_band] = a_edge
        denom = np.maximum(a_edge[:, None], 0.08)
        rgb_unpre = (rgb[edge_band] - (1.0 - a_edge[:, None]) * 255.0) / denom
        rgb[edge_band] = np.clip(rgb_unpre, 0.0, 255.0)

    out = np.empty((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    out[:, :, :3] = np.round(rgb).astype(np.uint8)
    out[:, :, 3] = np.round(alpha * 255.0).astype(np.uint8)

    fg_mask = out[:, :, 3] > 8
    if fg_mask.any():
        ys, xs = np.where(fg_mask)
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(out.shape[0], int(ys.max()) + pad + 1)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(out.shape[1], int(xs.max()) + pad + 1)
        return out[y0:y1, x0:x1]
    return out
