"""Northern / southern hemisphere star charts (stereographic, as seen looking up)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle

from .. import data
from ..geometry import stereo_polar, stereo_radius
from ..sky import circle_radec, milky_way, sky_geometry, split_wraps
from ..style import MILKYWAY_CMAP, PALETTE, glow_scatter, label, radial_background, title_block

DEC_EDGE = -25.0  # how far past the equator each hemisphere chart reaches
MAG_LIMIT = 6.5


def milky_way_layer(ax, north, R, clip, res=900):
    """Milky Way glow, sampled per pixel through the inverse stereographic projection."""
    xs = np.linspace(-R, R, res)
    x, y = np.meshgrid(xs, xs)
    r = np.hypot(x, y)
    polar_dist = np.degrees(2 * np.arctan(r / 2))
    theta = np.degrees(np.arctan2(y, x)) + 90
    ra = (theta if north else -theta) % 360
    dec = 90 - polar_dist if north else polar_dist - 90
    v = milky_way(ra, dec)
    im = ax.imshow(v, extent=[-R, R, -R, R], origin="lower", cmap=MILKYWAY_CMAP, zorder=1,
                   interpolation="bicubic", vmin=0, vmax=1)
    im.set_clip_path(clip)


def draw_polar(north: bool, out, culture_labels=True, messier=True):
    geo = sky_geometry(MAG_LIMIT)
    project = lambda ra, dec: stereo_polar(ra, dec, north)
    sign = 1 if north else -1
    edge = DEC_EDGE * sign  # -25 for the north chart, +25 for the south chart
    R = stereo_radius(edge, north)

    fig = plt.figure(figsize=(14, 14.8))
    radial_background(fig, center=(0.5, 0.47))
    ax = fig.add_axes([0.04, 0.07, 0.92, 0.84])
    ax.set_xlim(-R * 1.1, R * 1.1)
    ax.set_ylim(-R * 1.1, R * 1.1)
    ax.set_aspect("equal")
    ax.set_axis_off()
    clip = Circle((0, 0), R, transform=ax.transData)

    # sky disc: very subtle lift over the page background
    ax.add_patch(Circle((0, 0), R, facecolor="#0a1230", edgecolor="none", alpha=0.55, zorder=0))
    milky_way_layer(ax, north, R, clip)

    # ---- coordinate grid
    grid = []
    for dec in range(-75, 90, 15):
        if sign * dec < sign * edge and dec != 0:
            continue
        ra = np.linspace(0, 360, 361)
        x, y = project(ra, np.full_like(ra, dec))
        grid.append(np.c_[x, y])
    for h in range(24):
        dec = np.linspace(80 * sign if h % 6 else 90 * sign, edge, 200)
        x, y = project(np.full_like(dec, h * 15), dec)
        grid.append(np.c_[x, y])
    ax.add_collection(LineCollection(grid, colors=PALETTE["grid"], linewidths=0.5, alpha=0.8, zorder=2, clip_path=clip))
    # celestial equator highlighted
    x, y = project(np.linspace(0, 360, 721), np.zeros(721))
    ax.plot(x, y, color="#3d5291", lw=0.9, zorder=2.1, clip_path=clip)
    for dec in (60, 30, 0) if north else (-60, -30, 0):
        x, y = project(np.array([97.5]), np.array([dec]))
        label(ax, x[0], y[0], f"{dec:+d}°", PALETTE["grid_label"], 7, ha="center", va="center", zorder=9,
              clip_on=True)

    # ---- ecliptic & galactic equator
    for kind, color, ls in (("ecliptic", PALETTE["ecliptic"], (0, (6, 3))), ("galactic", PALETTE["galactic"], (0, (2, 3)))):
        ra, dec = circle_radec(kind)
        x, y = project(ra, dec)
        for xs, ys in split_wraps(x, y, R):
            ax.plot(xs, ys, color=color, lw=0.9, ls=ls, alpha=0.75, zorder=3, clip_path=clip)
    # label them where they cross the visible disc
    for kind, color, text in (("ecliptic", PALETTE["ecliptic"], "ECLIPTIC"), ("galactic", PALETTE["galactic"], "GALACTIC EQUATOR")):
        ra, dec = circle_radec(kind, 3601)
        x, y = project(ra, dec)
        r = np.hypot(x, y)
        ok = np.where((r < R * 0.93) & (r > R * 0.55))[0]
        if len(ok):
            i = ok[len(ok) // 3]
            ang = np.degrees(np.arctan2(y[i + 1] - y[i - 1], x[i + 1] - x[i - 1]))
            ang = (ang + 90) % 180 - 90
            label(ax, x[i], y[i], text, color, 6.5, rotation=ang, ha="center", va="bottom", zorder=9,
                  rotation_mode="anchor", alpha=0.9)

    # ---- constellation boundaries & stick figures
    bsegs = []
    for b in geo.boundary_paths:
        ra, dec = data.xyz_to_radec(b)
        x, y = project(ra, dec)
        bsegs += [np.c_[xs, ys] for xs, ys in split_wraps(x, y, R)]
    ax.add_collection(LineCollection(bsegs, colors=PALETTE["bounds"], linewidths=0.55, linestyles=(0, (1.5, 2)),
                                     alpha=0.9, zorder=3, clip_path=clip))
    fsegs = []
    for p in geo.figure_paths:
        ra, dec = data.xyz_to_radec(p)
        if (sign * dec).min() < sign * edge - 15:
            continue
        x, y = project(ra, dec)
        fsegs.append(np.c_[x, y])
    ax.add_collection(LineCollection(fsegs, colors=PALETTE["lines"], linewidths=1.6, alpha=0.12, zorder=4, clip_path=clip))
    ax.add_collection(LineCollection(fsegs, colors=PALETTE["lines"], linewidths=0.7, alpha=0.6, zorder=4.1, clip_path=clip))

    if culture_labels:
        for abbr, name, v in geo.labels:
            ra, dec = data.xyz_to_radec(v)
            x, y = project(ra, dec)
            if np.hypot(x, y) < R * 0.96:
                label(ax, x, y - 0.03, " ".join(name.upper()), PALETTE["const_label"], 6.2, ha="center",
                      va="top", alpha=0.85, zorder=8)

    # ---- stars
    st = geo.stars
    x, y = project(st["ra_deg"].values, st["dec_deg"].values)
    inside = np.hypot(x, y) < R
    glow_scatter(ax, x[inside], y[inside], st["mag"].values[inside], st["ci"].values[inside],
                 limit=MAG_LIMIT, scale=1.25, rasterized=True)

    nm = geo.named
    x, y = project(nm["ra_deg"].values, nm["dec_deg"].values)
    for xi, yi, name, mag in zip(x, y, nm["proper"], nm["mag"]):
        if np.hypot(xi, yi) < R * 0.97:
            label(ax, xi + 0.025, yi + 0.012, name, PALETTE["star_label"], 7.5 if mag < 1 else 6.5,
                  weight="semibold" if mag < 1 else "normal", zorder=10)

    # ---- Messier objects
    if messier:
        m = data.messier()
        x, y = project(m["ra_deg"].values, m["dec_deg"].values)
        inside = np.hypot(x, y) < R * 0.98
        ax.scatter(x[inside], y[inside], s=14, facecolors="none", edgecolors="#ff8fb1", linewidths=0.6, alpha=0.8,
                   zorder=6)
        placed = []
        for xi, yi, n in zip(x[inside], y[inside], m["m"].values[inside]):
            if any(np.hypot(xi - px, yi - py) < 0.06 for px, py in placed):
                continue
            placed.append((xi, yi))
            label(ax, xi, yi - 0.03, f"M{int(n)}", "#ff9fbd", 4.8, ha="center", va="top", alpha=0.8, zorder=6.5)

    # ---- rim with RA hours and degree ticks
    ax.add_patch(Circle((0, 0), R, facecolor="none", edgecolor="#4a5d99", lw=1.2, zorder=11))
    ax.add_patch(Circle((0, 0), R * 1.045, facecolor="none", edgecolor="#2a3866", lw=0.6, zorder=11))
    ticks = []
    for deg in range(0, 360):
        th = np.radians((deg if north else -deg) - 90)
        L = 0.045 if deg % 15 == 0 else (0.025 if deg % 5 == 0 else 0.012)
        ticks.append([(R * np.cos(th), R * np.sin(th)), ((R + L * R / 2.2) * np.cos(th), (R + L * R / 2.2) * np.sin(th))])
    ax.add_collection(LineCollection(ticks, colors="#5d6fa3", linewidths=0.6, zorder=11))
    for h in range(24):
        th = np.radians((h * 15 if north else -h * 15) - 90)
        rr = R * 1.075
        label(ax, rr * np.cos(th), rr * np.sin(th), f"{h}h", PALETTE["grid_label"], 10, ha="center",
              va="center", zorder=12, glow=False)

    hemi = "Northern" if north else "Southern"
    title_block(fig, f"The {hemi} Sky",
                f"{len(st[(sign * st['dec_deg']) >= sign * edge]):,} stars to magnitude {MAG_LIMIT} · "
                "stereographic projection centred on the celestial pole · J2000", y=0.975, size=30)
    _legend(fig)
    return out.save(fig, f"sky_{'north' if north else 'south'}")


def _legend(fig):
    """Magnitude scale + colour temperature strip along the bottom."""
    ax = fig.add_axes([0.06, 0.012, 0.36, 0.035])
    ax.set_axis_off()
    ax.set_xlim(-0.5, 7.5)
    ax.set_ylim(-1, 1)
    mags = np.arange(-1, 7)
    glow_scatter(ax, np.arange(8), np.zeros(8), mags.astype(float), np.full(8, 0.3), limit=MAG_LIMIT, scale=1.25)
    for i, m in enumerate(mags):
        ax.text(i, -0.95, f"{m}", ha="center", va="bottom", fontsize=7, color=PALETTE["grid_label"])
    ax.text(-0.5, 0.95, "MAGNITUDE", fontsize=6.5, color=PALETTE["subtitle"], va="top")

    ax2 = fig.add_axes([0.58, 0.022, 0.32, 0.012])
    bv = np.linspace(-0.3, 1.9, 256)
    ax2.imshow(data.bv_to_rgb(bv)[None], aspect="auto", extent=[0, 1, 0, 1])
    ax2.set_axis_off()
    for t, lab in ((0.02, "30 000 K"), (0.3, "10 000 K"), (0.55, "6 000 K"), (0.97, "3 000 K")):
        fig.text(0.58 + 0.32 * t, 0.037, lab, fontsize=6.5, color=PALETTE["grid_label"], ha="center")
    fig.text(0.58, 0.05, "STAR COLOUR  ·  B−V INDEX AS TEMPERATURE", fontsize=6.5, color=PALETTE["subtitle"])
    y0 = 0.045
    for col, ls, txt in ((PALETTE["ecliptic"], (0, (6, 3)), "Ecliptic"), (PALETTE["galactic"], (0, (2, 3)), "Galactic equator"),
                         (PALETTE["lines"], "-", "Constellation figure"), (PALETTE["bounds"], (0, (1.5, 2)), "IAU boundary")):
        fig.add_artist(plt.Line2D([0.445, 0.475], [y0, y0], color=col, ls=ls, lw=1.1, transform=fig.transFigure))
        fig.text(0.48, y0, txt, fontsize=6.5, color=PALETTE["subtitle"], va="center")
        y0 -= 0.011


def render(out, three_d=False, **_):
    paths = [draw_polar(True, out), draw_polar(False, out)]
    if three_d:
        from . import globe

        paths += globe.render(out)
    return paths
