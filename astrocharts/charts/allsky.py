"""Whole-sky Mollweide maps, in equatorial or galactic coordinates."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse

from .. import data
from ..geometry import SQRT2, mollweide, mollweide_inverse
from ..sky import circle_radec, milky_way, sky_geometry, split_wraps
from ..style import MILKYWAY_CMAP, PALETTE, glow_scatter, label, radial_background, title_block

W, H = 2 * SQRT2, SQRT2  # half-extent of the Mollweide ellipse

# (name, l, b, dx, dy) annotation targets on the galactic map
GALACTIC_LANDMARKS = [
    ("Galactic Centre · Sgr A*", 359.94, -0.05, 0.0, 0.42),
    ("Large Magellanic Cloud", 280.47, -32.89, 0.18, -0.25),
    ("Small Magellanic Cloud", 302.80, -44.30, 0.05, -0.3),
    ("Andromeda Galaxy · M31", 121.17, -21.57, -0.05, -0.32),
    ("Orion Nebula · M42", 209.01, -19.38, 0.05, -0.3),
    ("Pleiades · M45", 166.57, -23.52, 0.0, 0.3),
    ("Carina Nebula", 287.60, -0.63, 0.12, 0.38),
    ("Cygnus Rift", 78.0, 2.0, 0.1, 0.4),
    ("Coalsack", 301.0, -1.0, -0.1, -0.35),
    ("Galactic Anticentre", 180.0, 0.0, 0.0, 0.35),
    ("North Galactic Pole · Coma", 0.0, 89.9, 0.0, -0.12),
]


class SkyMap:
    def __init__(self, galactic: bool):
        self.galactic = galactic

    def lonlat(self, ra, dec):
        if self.galactic:
            return data.eq_to_gal(ra, dec)
        return np.asarray(ra, float), np.asarray(dec, float)

    def xy_lonlat(self, lon, lat):
        # centre at 0, longitude increasing to the left (east-left, as on the sky)
        lw = -(((np.asarray(lon) + 180) % 360) - 180)
        return mollweide(lw, lat)

    def xy(self, ra, dec):
        return self.xy_lonlat(*self.lonlat(ra, dec))

    def path(self, ra, dec):
        x, y = self.xy(ra, dec)
        return [np.c_[a, b] for a, b in split_wraps(x, y, 1.0)]


def _texture(ax, sm: SkyMap, clip, res=1400, strength=1.0):
    xs = np.linspace(-W, W, res)
    ys = np.linspace(-H, H, res // 2)
    X, Y = np.meshgrid(xs, ys)
    lon, lat, valid = mollweide_inverse(X, Y)
    lon = -lon
    if sm.galactic:
        ra, dec = data.gal_to_eq(lon % 360, lat)
    else:
        ra, dec = lon % 360, lat
    v = np.where(valid, milky_way(ra, dec), 0) * strength
    im = ax.imshow(np.clip(v, 0, 1), extent=[-W, W, -H, H], origin="lower", cmap=MILKYWAY_CMAP, zorder=1,
                   interpolation="bicubic", vmin=0, vmax=1)
    im.set_clip_path(clip)


def _graticule(ax, sm: SkyMap, clip):
    segs = []
    for lat in range(-60, 90, 30):
        lon = np.linspace(-179.99, 179.99, 361)
        x, y = sm.xy_lonlat(lon, np.full_like(lon, lat))
        segs.append(np.c_[x, y])
    step = 30
    for lon in range(-180 + step, 180, step):
        lat = np.linspace(-90, 90, 181)
        x, y = sm.xy_lonlat(np.full_like(lat, lon), lat)
        segs.append(np.c_[x, y])
    ax.add_collection(LineCollection(segs, colors=PALETTE["grid"], linewidths=0.5, alpha=0.9, zorder=2, clip_path=clip))
    for lon in range(0, 360, step):
        x, y = sm.xy_lonlat(lon, -12 if sm.galactic else 0)
        txt = f"{lon // 15}h" if not sm.galactic else f"{lon}°"
        label(ax, float(x), float(y) - 0.035, txt, PALETTE["grid_label"], 7.5, ha="center", va="top", zorder=9)
    for lat in (-60, -30, 30, 60):
        x, y = sm.xy_lonlat(179.0, lat)
        label(ax, float(x) - 0.03, float(y), f"{lat:+d}°", PALETTE["grid_label"], 7.5, ha="right", va="center",
              zorder=9, glow=False)


def draw(galactic: bool, out):
    sm = SkyMap(galactic)
    geo = sky_geometry(6.5)
    fig = plt.figure(figsize=(20, 11.2))
    radial_background(fig, center=(0.5, 0.48))
    ax = fig.add_axes([0.02, 0.07, 0.96, 0.82])
    ax.set_xlim(-W * 1.03, W * 1.03)
    ax.set_ylim(-H * 1.06, H * 1.06)
    ax.set_aspect("equal")
    ax.set_axis_off()
    clip = Ellipse((0, 0), 2 * W, 2 * H, transform=ax.transData)
    ax.add_patch(Ellipse((0, 0), 2 * W, 2 * H, facecolor="#0a1230", edgecolor="none", alpha=0.6, zorder=0))
    _texture(ax, sm, clip, strength=1.45 if galactic else 1.0)
    _graticule(ax, sm, clip)

    # boundaries + figures
    if not galactic:
        bsegs = [s for b in geo.boundary_paths for s in sm.path(*data.xyz_to_radec(b))]
        ax.add_collection(LineCollection(bsegs, colors=PALETTE["bounds"], linewidths=0.5, linestyles=(0, (1.5, 2)),
                                         zorder=3, clip_path=clip))
    fsegs = [s for p in geo.figure_paths for s in sm.path(*data.xyz_to_radec(p))]
    a = 0.55 if not galactic else 0.2
    ax.add_collection(LineCollection(fsegs, colors=PALETTE["lines"], linewidths=1.6, alpha=a * 0.2, zorder=4, clip_path=clip))
    ax.add_collection(LineCollection(fsegs, colors=PALETTE["lines"], linewidths=0.65, alpha=a, zorder=4.1, clip_path=clip))

    for kind, color, ls in (("ecliptic", PALETTE["ecliptic"], (0, (6, 3))), ("galactic", PALETTE["galactic"], (0, (2, 3)))):
        if galactic and kind == "galactic":
            continue
        for s in sm.path(*circle_radec(kind)):
            ax.plot(s[:, 0], s[:, 1], color=color, lw=0.9, ls=ls, alpha=0.8, zorder=3.5, clip_path=clip)

    # stars: in the galactic map add every catalogue star as fine dust
    if galactic:
        allst = data.load_stars()
        dust = allst[(allst["mag"] > 6.5) & (allst["mag"] < 10)]
        x, y = sm.xy(dust["ra_deg"].values, dust["dec_deg"].values)
        rgb = data.bv_to_rgb(dust["ci"].values)
        alpha = np.clip(0.55 - (dust["mag"].values - 6.5) * 0.12, 0.08, 0.55)
        ax.scatter(x, y, s=0.35, c=np.c_[rgb, alpha], lw=0, zorder=4.5, rasterized=True)

    st = geo.stars
    x, y = sm.xy(st["ra_deg"].values, st["dec_deg"].values)
    glow_scatter(ax, x, y, st["mag"].values, st["ci"].values, limit=6.5, scale=0.85, zorder=5)

    if not galactic:
        for abbr, name, v in geo.labels:
            lx, ly = sm.xy(*data.xyz_to_radec(v))
            label(ax, float(lx), float(ly) - 0.015, name.upper(), PALETTE["const_label"], 5.6, ha="center", va="top",
                  alpha=0.85, zorder=8)
        nm = geo.named[geo.named["mag"] < 1.6]
        x, y = sm.xy(nm["ra_deg"].values, nm["dec_deg"].values)
        for xi, yi, n in zip(x, y, nm["proper"]):
            label(ax, xi + 0.015, yi + 0.008, n, PALETTE["star_label"], 6.5, zorder=10)
        m = data.messier()
        x, y = sm.xy(m["ra_deg"].values, m["dec_deg"].values)
        ax.scatter(x, y, s=10, facecolors="none", edgecolors="#ff8fb1", linewidths=0.5, alpha=0.8, zorder=6)
    else:
        for name, l, b, dx, dy in GALACTIC_LANDMARKS:
            px, py = sm.xy_lonlat(l, b)
            px, py = float(px), float(py)
            tx, ty = px + dx, py + dy
            ax.plot([px, tx], [py, ty - np.sign(dy) * 0.01], color="#d9d2ff", lw=0.5, alpha=0.6, zorder=11)
            ax.scatter([px], [py], s=40, facecolors="none", edgecolors="#ffcf70", lw=0.7, zorder=11)
            label(ax, tx, ty, name.upper(), "#e9e3ff", 7, ha="center", va="bottom" if dy > 0 else "top", zorder=12)

    ax.add_patch(Ellipse((0, 0), 2 * W, 2 * H, facecolor="none", edgecolor="#4a5d99", lw=1.2, zorder=12))

    if galactic:
        title_block(fig, "The Milky Way · Galactic Coordinates",
                    "Mollweide equal-area projection with the galactic plane along the equator · "
                    "glow traced from star counts and open clusters, nebulae & planetary nebulae", y=0.965, size=28)
    else:
        title_block(fig, "The Entire Sky",
                    f"{len(st):,} stars to magnitude 6.5 · all 88 IAU constellations · Messier objects in pink · "
                    "Mollweide equal-area projection · J2000", y=0.965, size=28)
    return out.save(fig, "allsky_galactic" if galactic else "allsky_equatorial")


def render(out, galactic=False, **_):
    return [draw(galactic, out)]
