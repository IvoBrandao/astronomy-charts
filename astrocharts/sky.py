"""Precomputed sky geometry (as unit vectors) shared by every chart type."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from . import data
from .geometry import slerp


@dataclass
class SkyGeometry:
    stars: pd.DataFrame                 # naked-eye-ish stars with vec column arrays
    star_vecs: np.ndarray
    figure_paths: list[np.ndarray]      # densified great-circle stick-figure segments
    figure_owner: list[str]
    boundary_paths: list[np.ndarray]
    labels: list[tuple[str, str, np.ndarray]]  # (abbr, name, unit vector)
    named: pd.DataFrame                 # bright stars with proper names


@lru_cache(maxsize=4)
def sky_geometry(mag_limit: float = 6.5) -> SkyGeometry:
    stars = data.load_stars()
    culture = data.load_skyculture()
    idx = data.hip_index(stars)

    vis = stars[stars["mag"] <= mag_limit].copy()
    vecs = data.radec_to_xyz(vis["ra_deg"].values, vis["dec_deg"].values)

    paths, owners, labels = [], [], []
    for c in culture.constellations:
        hips = []
        for seq in c.lines:
            for a, b in zip(seq[:-1], seq[1:]):
                if a in idx.index and b in idx.index:
                    va = data.radec_to_xyz(idx.at[a, "ra_deg"], idx.at[a, "dec_deg"])
                    vb = data.radec_to_xyz(idx.at[b, "ra_deg"], idx.at[b, "dec_deg"])
                    paths.append(slerp(va, vb, 12))
                    owners.append(c.abbr)
                    hips += [a, b]
        if hips:
            s = idx.loc[sorted(set(hips))]
            v = data.radec_to_xyz(s["ra_deg"].values, s["dec_deg"].values).mean(axis=0)
            labels.append((c.abbr, c.name, v / np.linalg.norm(v)))

    bounds = [data.radec_to_xyz(b[:, 0], b[:, 1]) for b in culture.boundaries]

    named = vis[(vis["proper"] != "") & (vis["mag"] <= 2.2)].copy()
    # fill in Stellarium names for a few more mid-bright stars
    extra = vis[(vis["proper"] == "") & (vis["mag"] <= 2.2) & vis["hip"].notna()].copy()
    extra["proper"] = extra["hip"].astype(int).map(culture.star_names).fillna("")
    named = pd.concat([named, extra[extra["proper"] != ""]])

    return SkyGeometry(vis.reset_index(drop=True), vecs, paths, owners, bounds, labels, named)


def circle_radec(kind: str, n=721):
    if kind == "ecliptic":
        return data.ecliptic_radec(n)
    if kind == "galactic":
        return data.galactic_equator_radec(n)
    raise ValueError(kind)


def split_wraps(x, y, jump):
    """Split a polyline wherever consecutive points jump more than `jump` (projection seams)."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 2:
        return [(x, y)]
    breaks = np.where(np.hypot(np.diff(x), np.diff(y)) > jump)[0] + 1
    return [(xs, ys) for xs, ys in zip(np.split(x, breaks), np.split(y, breaks)) if len(xs) > 1]


# ---------------------------------------------------------------------------
# Milky Way texture
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _milky_way_grid(nl: int = 1440, nb: int = 720) -> np.ndarray:
    """Equal-area (l, sin b) brightness grid, 0..1.

    Built from two catalogue tracers of the galactic disc: the density of
    faint stars (mag 6-9, a ~2x contrast) and of open clusters, nebulae and
    planetary nebulae (30-90x contrast), smoothed at two scales.
    """
    from scipy.ndimage import gaussian_filter

    def hist(ra, dec, sigma_deg):
        l, b = data.eq_to_gal(ra, dec)
        h, _, _ = np.histogram2d(np.sin(np.radians(b)), l, bins=[nb, nl], range=[[-1, 1], [0, 360]])
        sig = sigma_deg / 360 * nl
        return gaussian_filter(h, (sig, sig), mode=("nearest", "wrap"))

    s = data.load_stars()
    f = s[(s["mag"] > 6.0) & (s["mag"] < 9.0)]
    a = hist(f["ra_deg"].values, f["dec_deg"].values, 2.5)
    a = np.log1p(a / np.median(a))

    o = data.load_dso()
    o = o[o["type"].isin(["OC", "Neb", "PN", "OC+Neb", "SNR", "HIIRgn", "MWSC", "DN"])]
    c1 = hist(o["ra_deg"].values, o["dec_deg"].values, 4.0)
    c2 = hist(o["ra_deg"].values, o["dec_deg"].values, 1.8)
    c = np.log1p(c1 / (c1.mean() + 1e-9)) + 0.35 * np.log1p(c2 / (c2.mean() + 1e-9))

    def norm(x):
        lo, hi = np.percentile(x, [5, 99.7])
        return np.clip((x - lo) / (hi - lo), 0, 1)

    return norm(0.5 * norm(a) + 1.0 * norm(c))


def milky_way(ra_deg, dec_deg) -> np.ndarray:
    """Sample the Milky Way brightness (0..1) at arbitrary sky positions."""
    from scipy.ndimage import map_coordinates

    g = _milky_way_grid()
    nb, nl = g.shape
    l, b = data.eq_to_gal(np.ravel(ra_deg), np.ravel(dec_deg))
    rows = (np.sin(np.radians(b)) + 1) / 2 * (nb - 1)
    cols = l / 360 * nl
    v = map_coordinates(g, [rows, cols], order=1, mode="grid-wrap")
    return v.reshape(np.shape(ra_deg))
