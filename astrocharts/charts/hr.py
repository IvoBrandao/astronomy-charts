"""Hertzsprung–Russell diagram where every pixel glows in the colour of its stars."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

from .. import data
from ..style import PALETTE, label, radial_background, title_block

BV_RANGE = (-0.45, 2.25)
M_RANGE = (16.5, -9.5)  # inverted: bright at top

FAMOUS = [
    "Sirius", "Betelgeuse", "Rigel", "Vega", "Arcturus", "Antares", "Aldebaran", "Deneb", "Polaris",
    "Proxima Centauri", "Procyon", "Canopus", "Spica", "Altair", "Barnard's Star", "Regulus", "Capella",
    "Mira", "Achernar", "Fomalhaut", "Wolf 359", "Van Maanen's Star", "Pollux", "Bellatrix",
]


def render(out, **_):
    s = data.load_stars()
    s = s[(s["dist"] < 1500) & s["absmag"].notna() & s["ci_measured"] & s["ci"].between(*BV_RANGE)]
    bv, M = s["ci"].values, s["absmag"].values

    nx, ny = 900, 1000
    h, xe, ye = np.histogram2d(bv, M, bins=[nx, ny], range=[BV_RANGE, sorted(M_RANGE)])
    h = h.T  # rows = magnitude
    soft = gaussian_filter(h, 6.0)
    fine = gaussian_filter(h, 1.2)
    dens = np.log1p(fine / 0.15) * 0.55 + np.log1p(soft / 0.05) * 0.6
    dens /= dens.max()
    dens = np.clip(dens, 0, 1) ** 1.25

    xc = (xe[:-1] + xe[1:]) / 2
    col = data.bv_to_rgb(xc)  # star colour for each column
    img = dens[..., None] * col[None, :, :] * 1.25
    img = img + (dens[..., None] ** 3) * 0.55  # hot-white cores in the densest regions
    img = np.clip(img, 0, 1)
    alpha = np.clip(dens * 1.6, 0, 1)
    rgba = np.concatenate([img, alpha[..., None]], axis=-1)

    fig = plt.figure(figsize=(13, 15))
    radial_background(fig, inner="#0b1230", center=(0.5, 0.5))
    ax = fig.add_axes([0.11, 0.07, 0.78, 0.79])
    ax.set_facecolor("none")
    ax.imshow(rgba, extent=[xe[0], xe[-1], ye[0], ye[-1]], origin="lower", aspect="auto", interpolation="bicubic",
              zorder=2)
    # individual stars, so sparse populations (white dwarfs, supergiants) still show
    rgb = data.bv_to_rgb(bv)
    ax.scatter(bv, M, s=0.6, c=np.c_[rgb, np.full(len(bv), 0.35)], lw=0, zorder=1.5, rasterized=True)
    ax.set_xlim(*BV_RANGE)
    ax.set_ylim(*M_RANGE)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(colors=PALETTE["grid_label"], length=0, labelsize=10)
    ax.grid(color=PALETTE["grid"], lw=0.5, alpha=0.6, zorder=1)
    ax.set_xlabel("COLOUR INDEX  B − V", fontsize=11, labelpad=12, color=PALETTE["subtitle"])
    ax.set_ylabel("ABSOLUTE MAGNITUDE  M", fontsize=11, labelpad=12, color=PALETTE["subtitle"])

    # temperature on top, luminosity on the right
    top = ax.secondary_xaxis("top")
    temps = [30000, 15000, 10000, 7500, 6000, 5000, 4000, 3500, 3000]
    bv_grid = np.linspace(-0.4, 2.2, 2000)
    tg = data.bv_to_temperature(bv_grid)
    top.set_xticks([float(np.interp(-t, -tg, bv_grid)) for t in temps],
                   [f"{t:,} K".replace(",", " ") for t in temps])
    top.tick_params(colors=PALETTE["grid_label"], length=0, labelsize=9)
    top.set_xlabel("SURFACE TEMPERATURE", fontsize=11, labelpad=12, color=PALETTE["subtitle"])
    right = ax.secondary_yaxis("right")
    lums = [1e5, 1e4, 1e3, 100, 10, 1, 0.1, 0.01, 1e-3, 1e-4]
    right.set_yticks([4.83 - 2.5 * np.log10(L) for L in lums],
                     ["100 000", "10 000", "1 000", "100", "10", "1", "0.1", "0.01", "0.001", "0.0001"])
    right.tick_params(colors=PALETTE["grid_label"], length=0, labelsize=9)
    right.set_ylabel("LUMINOSITY  (SUN = 1)", fontsize=11, labelpad=12, color=PALETTE["subtitle"], rotation=270,
                     va="bottom")
    for a in (top, right):
        for sp in a.spines.values():
            sp.set_visible(False)

    # region names
    for txt, x, y, rot, size in (
        ("MAIN SEQUENCE", 0.2, 5.2, -50, 15),
        ("RED GIANT BRANCH", 1.35, -1.4, 0, 13),
        ("SUPERGIANTS", 0.75, -7.6, 0, 13),
        ("WHITE DWARFS", 0.15, 13.6, 0, 13),
        ("RED DWARFS", 1.72, 12.8, -40, 12),
        ("HORIZONTAL BRANCH", 0.55, 0.55, 0, 9),
    ):
        label(ax, x, y, " ".join(txt), "#ffffff", size, alpha=0.55, rotation=rot, ha="center", va="center",
              zorder=6, weight="light")

    # famous stars
    named = s[s["proper"].isin(FAMOUS)].sort_values("mag").drop_duplicates("proper")
    for _, r in named.iterrows():
        x, y = r["ci"], r["absmag"]
        ax.scatter([x], [y], s=55, facecolors="none", edgecolors="#ffffff", lw=0.7, alpha=0.8, zorder=7)
        label(ax, x + 0.035, y - 0.15, r["proper"], PALETTE["star_label"], 8.5, zorder=8, va="bottom")
    # the Sun
    ax.scatter([0.656], [4.83], s=120, marker="o", facecolors="none", edgecolors=PALETTE["accent"], lw=1.2, zorder=7)
    ax.scatter([0.656], [4.83], s=8, color=PALETTE["accent"], zorder=7)
    label(ax, 0.70, 4.75, "The Sun", PALETTE["accent"], 10, weight="semibold", zorder=8, va="bottom")

    title_block(fig, "Hertzsprung–Russell Diagram",
                f"{len(s):,} stars of the HYG catalogue within 1 500 pc · each pixel glows in the colour of its stars",
                y=0.975, size=28)
    return [out.save(fig, "hr_diagram")]
