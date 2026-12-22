"""Shared look & feel: palette, fonts, glowing stars, backgrounds, saving."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from . import data  # noqa: E402

PALETTE = {
    "bg_inner": "#0d1633",
    "bg_outer": "#02030a",
    "grid": "#22305a",
    "grid_label": "#5d6fa3",
    "lines": "#7f9cf5",
    "bounds": "#34447a",
    "const_label": "#a9bbff",
    "star_label": "#f3ead2",
    "ecliptic": "#e0a84f",
    "galactic": "#c38bff",
    "title": "#f5f1e6",
    "subtitle": "#8c97bd",
    "accent": "#ffcf70",
}

FONTS = ["Avenir Next", "Futura", "Montserrat", "Inter", "Helvetica Neue", "Helvetica", "DejaVu Sans"]

# Milky-Way-ish glow: transparent -> dusty indigo -> pale lilac
MILKYWAY_CMAP = LinearSegmentedColormap.from_list(
    "milkyway",
    [
        (0.0, (0.05, 0.07, 0.18, 0.0)),
        (0.25, (0.14, 0.16, 0.38, 0.12)),
        (0.6, (0.36, 0.36, 0.64, 0.30)),
        (1.0, (0.86, 0.82, 0.95, 0.50)),
    ],
)

# Inferno-like but cooler at the bottom, for density maps
NEBULA_CMAP = LinearSegmentedColormap.from_list(
    "nebula",
    ["#02030a", "#0f0d35", "#2a1065", "#6a1b83", "#b02e7a", "#ee5d5d", "#ffa34d", "#ffe9a8", "#ffffff"],
)


def setup_matplotlib():
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": FONTS,
            "text.color": PALETTE["title"],
            "axes.labelcolor": PALETTE["subtitle"],
            "xtick.color": PALETTE["grid_label"],
            "ytick.color": PALETTE["grid_label"],
            "axes.edgecolor": PALETTE["grid"],
            "figure.facecolor": PALETTE["bg_outer"],
            "savefig.facecolor": PALETTE["bg_outer"],
            "svg.fonttype": "none",
        }
    )
    import logging

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)


@dataclass
class Output:
    out_dir: Path
    fmt: str = "png"
    dpi: int = 200
    frames: int = 72

    def path(self, stem: str, ext: str | None = None) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        return self.out_dir / f"{stem}.{ext or self.fmt}"

    def save(self, fig, stem: str, **kw) -> Path:
        p = self.path(stem)
        fig.savefig(p, dpi=self.dpi, facecolor=fig.get_facecolor(), **kw)
        plt.close(fig)
        return p

    @property
    def vector(self) -> bool:
        return self.fmt in ("svg", "pdf")


def radial_background(fig, inner=None, outer=None, center=(0.5, 0.5), zorder=-100, grain=True):
    """Paint a soft radial gradient behind everything in the figure."""
    inner = np.array(matplotlib.colors.to_rgb(inner or PALETTE["bg_inner"]))
    outer = np.array(matplotlib.colors.to_rgb(outer or PALETTE["bg_outer"]))
    w, h = fig.get_size_inches()
    n = 600
    yy, xx = np.mgrid[0:1:complex(0, n), 0:1:complex(0, n)]
    r = np.hypot((xx - center[0]) * w / max(w, h), (yy - center[1]) * h / max(w, h)) / 0.75
    t = np.clip(r, 0, 1) ** 1.4
    img = inner[None, None] * (1 - t[..., None]) + outer[None, None] * t[..., None]
    # faint film grain keeps big gradients from banding
    if grain:  # off for GIF frames, where noise defeats compression
        img += np.random.default_rng(1).normal(0, 0.004, img.shape)
    ax = fig.add_axes([0, 0, 1, 1], zorder=zorder)
    ax.imshow(np.clip(img, 0, 1), extent=[0, 1, 0, 1], origin="lower", aspect="auto", interpolation="bilinear")
    ax.set_axis_off()
    return ax


def mag_to_size(mag, limit=6.5, scale=1.0, gamma=1.6):
    """Marker area for a magnitude: bright stars grow quickly, faint ones stay pin-pricks."""
    m = np.clip(limit - np.asarray(mag, dtype=float), 0.05, None)
    return scale * (0.35 + m**gamma) * 1.6


def glow_scatter(ax, x, y, mag, bv, limit=6.5, scale=1.0, zorder=5, rasterized=True, halo=True, **kw):
    """Draw stars as a soft coloured halo + bright near-white core."""
    x, y, mag, bv = (np.asarray(a) for a in (x, y, mag, bv))
    order = np.argsort(-mag)  # faint first, bright on top
    x, y, mag, bv = x[order], y[order], mag[order], bv[order]
    s = mag_to_size(mag, limit, scale)
    rgb = data.bv_to_rgb(bv)
    bright = np.clip((limit - mag) / (limit + 1.5), 0, 1)

    if halo:
        hb = mag < limit - 2.0
        for f, a in ((14.0, 0.035), (5.0, 0.08)):
            if hb.any():
                c = np.concatenate([rgb[hb], (a * (0.4 + bright[hb]))[:, None]], axis=1)
                ax.scatter(x[hb], y[hb], s=s[hb] * f, c=c, lw=0, zorder=zorder, rasterized=rasterized, **kw)
    # coloured body
    c = np.concatenate([rgb, (0.55 + 0.45 * bright)[:, None]], axis=1)
    ax.scatter(x, y, s=s, c=c, lw=0, zorder=zorder + 0.1, rasterized=rasterized, **kw)
    # white-hot core for the brighter ones
    core = mag < limit - 1.5
    if core.any():
        cc = 0.55 * rgb[core] + 0.45
        c = np.concatenate([cc, np.full((core.sum(), 1), 0.95)], axis=1)
        ax.scatter(x[core], y[core], s=s[core] * 0.22, c=c, lw=0, zorder=zorder + 0.2, rasterized=rasterized, **kw)


def label(ax, x, y, text, color=None, size=7, weight="normal", spacing=0.0, alpha=1.0, glow=True, **kw):
    if spacing:
        text = (" " * int(spacing)).join(text) if spacing >= 1 else text
    effects = [pe.withStroke(linewidth=2.2, foreground=PALETTE["bg_outer"], alpha=0.85)] if glow else []
    return ax.text(
        x, y, text, color=color or PALETTE["star_label"], fontsize=size, fontweight=weight, alpha=alpha,
        path_effects=effects, **kw,
    )


def title_block(fig, title, subtitle=None, y=0.965, size=22, credit=True):
    fig_h = fig.get_size_inches()[1]
    fig.text(0.5, y, title.upper(), ha="center", va="top", fontsize=size, color=PALETTE["title"],
             fontweight="light", family="sans-serif")
    if subtitle:
        gap = (size * 1.45) / 72 / fig_h  # one title line, in figure fraction
        fig.text(0.5, y - gap, subtitle, ha="center", va="top", fontsize=max(9, size * 0.45),
                 color=PALETTE["subtitle"])
    if credit:
        fig.text(0.985, 0.012, "Data: HYG v4 (astronexus, CC BY-SA 4.0) · Stellarium sky cultures",
                 ha="right", va="bottom", fontsize=6, color=PALETTE["grid_label"], alpha=0.8)


def smooth_density(x, y, extent, bins=600, sigma=6.0, weights=None):
    """2D histogram + gaussian blur, normalised to 0..1 with a soft log curve."""
    from scipy.ndimage import gaussian_filter

    h, _, _ = np.histogram2d(y, x, bins=bins, range=[[extent[2], extent[3]], [extent[0], extent[1]]], weights=weights)
    h = gaussian_filter(h, sigma)
    h = np.log1p(h / (np.percentile(h[h > 0], 50) + 1e-9))
    return h / (h.max() + 1e-9)
