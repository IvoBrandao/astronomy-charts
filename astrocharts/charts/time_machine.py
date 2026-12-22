"""Constellations through time: real 3D stellar motions over ±100,000 years."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

from .. import data
from ..geometry import local_stereo
from ..style import PALETTE, glow_scatter, label, radial_background, title_block

EPOCHS = [-100_000, -50_000, 0, 50_000, 100_000]
ROWS = [
    ("UMa", "The Big Dipper", [54061, 53910, 58001, 59774, 62956, 65378, 67301]),
    ("Ori", "Orion", None),
    ("Cru", "The Southern Cross", None),
    ("Cas", "Cassiopeia", None),
    ("Leo", "Leo", None),
]


def _positions(df, t):
    p = df[["x", "y", "z"]].values + df[["vx", "vy", "vz"]].values * t
    d = np.linalg.norm(p, axis=1)
    mag = df["mag"].values + 5 * np.log10(d / df["dist"].values)
    return p / d[:, None], mag


def render(out, **_):
    stars = data.load_stars()
    stars = stars[(stars["dist"] < 5000) & stars["hip"].notna()]
    idx = data.hip_index(stars)
    culture = {c.abbr: c for c in data.load_skyculture().constellations}

    fig = plt.figure(figsize=(20, 21.5))
    radial_background(fig, center=(0.5, 0.5))
    n_r, n_c = len(ROWS), len(EPOCHS)
    left, right, top, bottom = 0.09, 0.985, 0.9, 0.03
    cw, ch = (right - left) / n_c, (top - bottom) / n_r

    for r, (abbr, title, only) in enumerate(ROWS):
        segs = []
        for seq in culture[abbr].lines:
            for a, b in zip(seq[:-1], seq[1:]):
                if a in idx.index and b in idx.index and (only is None or (a in only and b in only)):
                    segs.append((a, b))
        hips = sorted({h for s in segs for h in s})
        fig_stars = idx.loc[hips]
        c0 = data.radec_to_xyz(fig_stars["ra_deg"].values, fig_stars["dec_deg"].values).mean(axis=0)
        c0 /= np.linalg.norm(c0)
        # field: stars within ~35 deg that are, or become, naked-eye bright
        v0 = data.radec_to_xyz(idx["ra_deg"].values, idx["dec_deg"].values)
        near = idx[(v0 @ c0 > np.cos(np.radians(40))) & (idx["mag"] < 5.5)]
        x0, y0 = local_stereo(data.radec_to_xyz(fig_stars["ra_deg"].values, fig_stars["dec_deg"].values), c0)
        span = max(np.ptp(x0), np.ptp(y0)) * 0.75 + 0.04

        fig.text(0.015, top - (r + 0.5) * ch, title.upper(), rotation=90, va="center", ha="left", fontsize=13,
                 color=PALETTE["const_label"], fontweight="light")
        for c, t in enumerate(EPOCHS):
            ax = fig.add_axes([left + c * cw + 0.003, top - (r + 1) * ch + 0.003, cw - 0.006, ch - 0.006])
            ax.set_xlim(-span, span)
            ax.set_ylim(-span, span)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#26305e" if t else PALETTE["accent"])
                sp.set_linewidth(0.8 if t else 1.4)
            ax.set_facecolor((0.02, 0.03, 0.08, 0.6))

            # motion trails for the figure stars over the whole ±100k yr window
            ts = np.linspace(EPOCHS[0], EPOCHS[-1], 60)
            trails = []
            for h in hips:
                row = idx.loc[[h]]
                pts = np.array([local_stereo(_positions(row, tt)[0], c0) for tt in ts])[:, :, 0]
                trails.append(pts)
            tc = []
            for tr in trails:
                for i in range(len(ts) - 1):
                    tc.append(tr[i : i + 2])
            alphas = np.tile(np.where(ts[:-1] < t, 0.35, 0.12), len(trails))
            cols = np.c_[np.tile([0.9, 0.75, 0.45], (len(tc), 1)), alphas]
            ax.add_collection(LineCollection(tc, colors=cols, linewidths=0.6, zorder=2))

            u, mag = _positions(near, t)
            x, y = local_stereo(u, c0)
            glow_scatter(ax, x, y, mag, near["ci"].values, limit=6.0, scale=1.5, zorder=4)
            pos = {h: local_stereo(_positions(idx.loc[[h]], t)[0], c0) for h in hips}
            lines = [np.array([[pos[a][0][0], pos[a][1][0]], [pos[b][0][0], pos[b][1][0]]]) for a, b in segs]
            ax.add_collection(LineCollection(lines, colors=PALETTE["lines"], linewidths=1.1, alpha=0.75, zorder=3))
            if r == 0:
                txt = "TODAY" if t == 0 else f"{t:+,} YEARS".replace(",", " ")
                fig.text(left + (c + 0.5) * cw, top + 0.006, txt, ha="center", va="bottom", fontsize=13,
                         color=PALETTE["accent"] if t == 0 else PALETTE["subtitle"])

    title_block(fig, "Constellations Through Time",
                "every star moved along its real 3D space velocity (HYG proper motions + radial velocities) · "
                "brightness rescaled with changing distance · trails span ±100 000 years",
                y=0.975, size=30)
    return [out.save(fig, "constellations_through_time")]
