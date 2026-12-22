"""Poster of all 88 constellations, each drawn in its own IAU boundary."""

from __future__ import annotations

import string

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from .. import data
from ..geometry import local_stereo
from ..style import PALETTE, glow_scatter, radial_background, title_block

COLS = 8


def render(out, **_):
    stars = data.load_stars()
    stars = stars[stars["mag"] < 6.0]
    culture = data.load_skyculture()
    idx = data.hip_index(data.load_stars())
    cons = sorted(culture.constellations, key=lambda c: c.name)
    rows = int(np.ceil(len(cons) / COLS))

    fig = plt.figure(figsize=(20, 29))
    radial_background(fig, center=(0.5, 0.5))
    left, right, top, bottom = 0.02, 0.98, 0.94, 0.015
    cw, ch = (right - left) / COLS, (top - bottom) / rows

    for i, c in enumerate(cons):
        r, k = divmod(i, COLS)
        ax = fig.add_axes([left + k * cw + 0.004, top - (r + 1) * ch + 0.004, cw - 0.008, ch - 0.008])
        ax.set_axis_off()
        bpaths = [b for b, own in zip(culture.boundaries, culture.boundary_owners) if c.abbr.upper() in own]
        allb = np.concatenate(bpaths)
        cv = data.radec_to_xyz(allb[:, 0], allb[:, 1]).mean(axis=0)
        cv /= np.linalg.norm(cv)

        bsegs = []
        for b in bpaths:
            x, y = local_stereo(data.radec_to_xyz(b[:, 0], b[:, 1]), cv)
            bsegs.append(np.c_[x, y])
        pts = np.concatenate(bsegs)
        span = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1])) / 2 * 1.08
        mx, my = (pts[:, 0].max() + pts[:, 0].min()) / 2, (pts[:, 1].max() + pts[:, 1].min()) / 2
        ax.set_xlim(mx - span, mx + span)
        ax.set_ylim(my - span * 1.12, my + span)
        ax.set_aspect("equal")

        ax.add_collection(LineCollection(bsegs, colors="#4b5da0", linewidths=0.7, linestyles=(0, (2, 2)), zorder=2))
        st = stars[stars["con"] == c.abbr]
        x, y = local_stereo(data.radec_to_xyz(st["ra_deg"].values, st["dec_deg"].values), cv)
        # size stars relative to the panel so tiny constellations don't look empty
        sc = np.clip(0.35 / span, 0.6, 2.2)
        lines = []
        for seq in c.lines:
            for a, b in zip(seq[:-1], seq[1:]):
                if a in idx.index and b in idx.index:
                    p = data.radec_to_xyz(idx.loc[[a, b], "ra_deg"].values, idx.loc[[a, b], "dec_deg"].values)
                    lx, ly = local_stereo(p, cv)
                    lines.append(np.c_[lx, ly])
        ax.add_collection(LineCollection(lines, colors=PALETTE["lines"], linewidths=2.4, alpha=0.12, zorder=3))
        ax.add_collection(LineCollection(lines, colors=PALETTE["lines"], linewidths=0.9, alpha=0.75, zorder=3.1))
        glow_scatter(ax, x, y, st["mag"].values, st["ci"].values, limit=6.0, scale=sc, zorder=4)

        ax.text(0.5, 0.06, c.name.upper(), transform=ax.transAxes, ha="center", va="bottom", fontsize=10.5,
                color=PALETTE["title"], fontweight="light")
        ax.text(0.5, 0.0, string.capwords(c.english) if c.english else "", transform=ax.transAxes, ha="center", va="bottom",
                fontsize=7, color=PALETTE["subtitle"])

    title_block(fig, "The 88 Constellations",
                "every IAU constellation in its official boundary · stars to magnitude 6 in their true colours · "
                "each panel scaled to fit", y=0.982, size=36)
    return [out.save(fig, "constellations_88")]
