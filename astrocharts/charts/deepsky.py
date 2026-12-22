"""Deep-sky pictures: the galaxy sky (zone of avoidance) and a Messier collector's poster."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Ellipse, FancyBboxPatch
from scipy.ndimage import gaussian_filter

from .. import data
from ..geometry import SQRT2, local_stereo
from ..sky import split_wraps
from ..style import NEBULA_CMAP, PALETTE, glow_scatter, label, radial_background, title_block
from .allsky import SkyMap

W, H = 2 * SQRT2, SQRT2


# ---------------------------------------------------------------------------
# 1. The galaxy sky
# ---------------------------------------------------------------------------
GALAXY_LANDMARKS = [
    ("ZONE OF AVOIDANCE", 30, 0, 0.0, 0.0),
    ("Virgo Cluster", 283.8, 74.5, 0.25, 0.08),
    ("Coma Cluster", 58.0, 88.0, -0.3, 0.02),
    ("Fornax Cluster", 236.7, -53.6, 0.25, -0.12),
    ("Perseus–Pisces chain", 150.6, -13.3, -0.1, -0.45),
    ("Centaurus Cluster", 302.4, 21.6, 0.28, 0.2),
    ("Hydra Cluster", 269.6, 26.5, 0.35, 0.05),
    ("Shapley Supercluster", 311.5, 30.0, 0.1, 0.3),
    ("Great Attractor (Norma)", 325.3, -7.3, 0.25, -0.3),
    ("LMC · hides the galaxies behind it", 280.5, -32.9, 0.1, -0.3),
    ("Andromeda · M31", 121.2, -21.6, -0.15, -0.2),
]


def _supergalactic_equator(n=721):
    """Great circle whose pole is the supergalactic north pole (l=47.37°, b=+6.32°)."""
    pole = data.radec_to_xyz(47.37, 6.32)
    origin = data.radec_to_xyz(137.37, 0.0)
    other = np.cross(pole, origin)
    t = np.linspace(0, 2 * np.pi, n)[:, None]
    v = np.cos(t) * origin + np.sin(t) * other
    return data.xyz_to_radec(v)  # these are (l, b)


def galaxies(out):
    d = data.load_dso()
    g = d[d["type"].isin(["Gxy", "GxyCld"]) & (d["dupcat"] == "")]
    sm = SkyMap(galactic=True)
    l, b = data.eq_to_gal(g["ra_deg"].values, g["dec_deg"].values)
    x, y = sm.xy_lonlat(l, b)

    fig = plt.figure(figsize=(20, 11.4))
    radial_background(fig, inner="#0a0b22", outer="#010106")
    ax = fig.add_axes([0.02, 0.06, 0.96, 0.83])
    ax.set_xlim(-W * 1.03, W * 1.03)
    ax.set_ylim(-H * 1.06, H * 1.06)
    ax.set_aspect("equal")
    ax.set_axis_off()
    clip = Ellipse((0, 0), 2 * W, 2 * H, transform=ax.transData)
    ax.add_patch(Ellipse((0, 0), 2 * W, 2 * H, facecolor="#02030a", edgecolor="none", zorder=0))

    # density glow (Mollweide is equal-area, so a plain histogram is fair)
    res = 1600
    h, _, _ = np.histogram2d(y, x, bins=[res // 2, res], range=[[-H, H], [-W, W]])
    dens = np.log1p(gaussian_filter(h, 4.0) * 3.0)
    dens = dens / np.percentile(dens[dens > 0], 99.7)
    im = ax.imshow(np.clip(dens, 0, 1), extent=[-W, W, -H, H], origin="lower", cmap=NEBULA_CMAP, zorder=1,
                   interpolation="bicubic", vmin=0, vmax=1)
    im.set_clip_path(clip)
    # every galaxy as a speck of light
    mag = g["mag"].fillna(16).values
    a = np.clip(0.55 - (mag - 10) * 0.05, 0.06, 0.6)
    ax.scatter(x, y, s=np.clip(16 - mag, 0.15, 6) * 0.12, c=np.c_[np.tile([1.0, 0.93, 0.85], (len(x), 1)), a],
               lw=0, zorder=2, rasterized=True)

    # graticule & supergalactic plane
    segs = []
    for lat in range(-60, 90, 30):
        lon = np.linspace(-179.99, 179.99, 361)
        segs.append(np.column_stack(sm.xy_lonlat(lon, np.full_like(lon, lat))))
    for lon in range(-150, 180, 30):
        lat = np.linspace(-90, 90, 181)
        segs.append(np.column_stack(sm.xy_lonlat(np.full_like(lat, lon), lat)))
    ax.add_collection(LineCollection(segs, colors="#2b2f5a", lw=0.5, zorder=3, clip_path=clip))
    sl, sb = _supergalactic_equator()
    sx, sy = sm.xy_lonlat(sl, sb)
    for xs, ys in split_wraps(sx, sy, 1.0):
        ax.plot(xs, ys, color="#7ee0ff", lw=1.0, ls=(0, (5, 4)), alpha=0.7, zorder=4, clip_path=clip)
    i = np.argmin(np.hypot(sx + 2.0, sy + 0.45))
    label(ax, sx[i], sy[i] + 0.04, "SUPERGALACTIC PLANE", "#7ee0ff", 8, ha="center", va="bottom", zorder=9)

    for name, lon, lat, dx, dy in GALAXY_LANDMARKS:
        px, py = (float(v) for v in sm.xy_lonlat(lon, lat))
        if name == "ZONE OF AVOIDANCE":
            for lx in (-2.1, 0.55, 1.75):
                label(ax, lx, 0.0, " ".join(name), "#9aa2d8", 9, ha="center", va="center", zorder=9, alpha=0.85)
            continue
        tx, ty = px + dx, py + dy
        ax.plot([px, tx], [py, ty], color="#ffe0b0", lw=0.5, alpha=0.6, zorder=8)
        ax.scatter([px], [py], s=60, facecolors="none", edgecolors="#ffe0b0", lw=0.7, zorder=8)
        label(ax, tx, ty, name.upper(), "#fff1dc", 7.5, ha="center", va="bottom" if dy >= 0 else "top", zorder=9)

    ax.add_patch(Ellipse((0, 0), 2 * W, 2 * H, facecolor="none", edgecolor="#4a4f8a", lw=1.2, zorder=10))
    title_block(fig, "The Universe Beyond the Milky Way",
                f"{len(g):,} catalogued galaxies in galactic coordinates · the dark band is our own galaxy's dust "
                "hiding everything behind it · dashed: the supergalactic plane of the Local Supercluster",
                y=0.965, size=28)
    return out.save(fig, "galaxies_zone_of_avoidance")


# ---------------------------------------------------------------------------
# 2. The Messier poster
# ---------------------------------------------------------------------------
MESSIER_NAMES = {
    1: "Crab Nebula", 8: "Lagoon Nebula", 11: "Wild Duck Cluster", 13: "Great Hercules Cluster",
    16: "Eagle Nebula", 17: "Omega Nebula", 20: "Trifid Nebula", 22: "Sagittarius Cluster", 24: "Sagittarius Star Cloud",
    27: "Dumbbell Nebula", 31: "Andromeda Galaxy", 33: "Triangulum Galaxy", 42: "Orion Nebula", 43: "De Mairan's Nebula",
    44: "Beehive Cluster", 45: "Pleiades", 51: "Whirlpool Galaxy", 57: "Ring Nebula", 63: "Sunflower Galaxy",
    64: "Black Eye Galaxy", 76: "Little Dumbbell", 81: "Bode's Galaxy", 82: "Cigar Galaxy", 83: "Southern Pinwheel",
    87: "Virgo A", 97: "Owl Nebula", 101: "Pinwheel Galaxy", 104: "Sombrero Galaxy", 7: "Ptolemy's Cluster",
    6: "Butterfly Cluster", 40: "Winnecke 4", 74: "Phantom Galaxy", 78: "Casper Nebula", 4: "Spider Globular",
    5: "Rose Cluster", 3: "", 41: "Little Beehive", 47: "", 50: "Heart-Shaped Cluster", 66: "Leo Triplet",
    65: "Leo Triplet", 106: "", 94: "Croc's Eye Galaxy", 110: "Andromeda satellite", 32: "Andromeda satellite",
    102: "", 39: "Pyramid Cluster", 18: "Black Swan Cluster", 26: "", 29: "Cooling Tower", 36: "Pinwheel Cluster",
    37: "Salt & Pepper Cluster", 38: "Starfish Cluster", 52: "Salt & Pepper", 67: "King Cobra Cluster",
    93: "Butterfly Cluster", 103: "", 88: "", 77: "Cetus A", 49: "", 99: "Coma Pinwheel", 100: "Mirror Galaxy",
    108: "Surfboard Galaxy", 109: "Vacuum Cleaner Galaxy", 61: "Swelling Spiral", 60: "", 89: "", 90: "",
}

TYPE_LABEL = {
    "Gxy": "GALAXY", "OC": "OPEN CLUSTER", "GC": "GLOBULAR CLUSTER", "PN": "PLANETARY NEBULA", "Neb": "NEBULA",
    "OC+Neb": "CLUSTER + NEBULA", "GxyCld": "STAR CLOUD", "**": "DOUBLE STAR", "Ast": "ASTERISM",
}
TYPE_COLOR = {
    "Gxy": "#ffd59a", "OC": "#9ec5ff", "GC": "#ffe6a8", "PN": "#7ff0e0", "Neb": "#ff8fb1", "OC+Neb": "#ff9fd0",
    "GxyCld": "#d8c8ff", "**": "#ffffff", "Ast": "#ffffff",
}


def _noise(n, seed, scales=(3, 8, 20), weights=(0.25, 0.35, 0.4)):
    rng = np.random.default_rng(seed)
    f = sum(w * gaussian_filter(rng.normal(size=(n, n)), s) for s, w in zip(scales, weights))
    f = (f - f.mean()) / (f.std() + 1e-9)
    return f


def _ellipse_r(X, Y, q, pa_deg):
    pa = np.radians(pa_deg)
    # major axis direction on the sky image (north up, east left)
    ux, uy = -np.sin(pa), np.cos(pa)
    a = X * ux + Y * uy
    b = -X * uy + Y * ux
    return np.sqrt(a**2 + (b / max(q, 0.08)) ** 2), a, b


def _glyph(obj, n=220):
    """Return (rgba image in a unit FOV, fov_arcmin, illustrative?)."""
    t, m = obj["type"], int(obj["m"])
    diam = obj["r1"] if obj["r1"] == obj["r1"] else 5.0
    minor = obj["r2"] if obj["r2"] == obj["r2"] else diam * (0.9 if t in ("Neb", "OC+Neb") else 1.0)
    q = np.clip(minor / diam, 0.12, 1)
    pa = obj["angle"] if obj["angle"] == obj["angle"] else (m * 37) % 180
    fov = max(diam * (1.15 if diam > 60 else 1.35), 3.0)
    xs = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(xs, xs)
    R = diam / fov  # object radius*2 in unit-FOV half-widths -> radius = R
    img = np.zeros((n, n, 3))
    rng = np.random.default_rng(m)

    if t == "Gxy":
        r, a, b = _ellipse_r(X, Y, q, pa)
        r = r / R
        disk = np.exp(-r / 0.42)
        bulge = np.exp(-((r / 0.09) ** 0.6))
        mott = 1 + 0.35 * _noise(n, m, (2, 5), (0.5, 0.5)) * (q > 0.35) * np.exp(-r / 0.5)
        warm, cool = np.array(to_rgb("#ffd9a8")), np.array(to_rgb("#b9c9ff"))
        img = disk[..., None] * cool * mott[..., None] * 0.85 + bulge[..., None] * warm * 1.2
        if m == 104:  # Sombrero dust lane
            img *= (1 - 0.8 * np.exp(-((b / R / 0.05) ** 2)) * (np.abs(a / R) < 0.9))[..., None]
    elif t == "GC":
        k = 2200
        rc = R * 0.16
        u = rng.uniform(size=k)
        rr = rc / np.sqrt(np.clip(u ** (-2 / 3) - 1, 1e-6, None))  # Plummer
        th = rng.uniform(0, 2 * np.pi, k)
        px, py = rr * np.cos(th), rr * np.sin(th)
        keep = rr < 1
        ix = ((px[keep] + 1) / 2 * (n - 1)).astype(int)
        iy = ((py[keep] + 1) / 2 * (n - 1)).astype(int)
        acc = np.zeros((n, n))
        np.add.at(acc, (iy, ix), rng.uniform(0.3, 1.0, keep.sum()))
        acc = gaussian_filter(acc, 0.8) * 1.6
        core = np.exp(-(np.hypot(X, Y) / (rc * 2.0)) ** 1.2)
        img = (acc[..., None] + 0.9 * core[..., None]) * np.array(to_rgb("#ffe8c0"))
    elif t in ("Neb", "OC+Neb", "GxyCld"):
        r, a, b = _ellipse_r(X, Y, q, pa)
        r = r / R
        nz = _noise(n, m)
        nz2 = _noise(n, m + 1000, (2, 6), (0.5, 0.5))
        env = np.exp(-(r**2) / 0.35) * (1 + 0.55 * nz)
        env = np.clip(env, 0, None)
        if t == "GxyCld":
            img = env[..., None] * np.array(to_rgb("#c9b8ff")) * 0.6
        else:
            ha, o3 = np.array(to_rgb("#ff4d7a")), np.array(to_rgb("#56d8ff"))
            mix = np.clip(0.5 + 0.5 * nz2, 0, 1)[..., None] * np.exp(-r / 0.5)[..., None]
            img = env[..., None] * (ha * (1 - 0.6 * mix) + o3 * 0.6 * mix)
            if m == 1:  # supernova remnant filaments
                fil = np.clip(np.abs(_noise(n, 7, (1.5, 4), (0.6, 0.4))) < 0.25, 0, 1) * env
                img = env[..., None] * np.array(to_rgb("#6a8cff")) * 0.6 + fil[..., None] * np.array(to_rgb("#ff9a4d"))
    elif t in ("OC", "Ast"):
        k = 160 if t == "OC" else 25
        rr = R * np.sqrt(rng.uniform(size=k)) * rng.uniform(0.4, 1.0, k)
        th = rng.uniform(0, 2 * np.pi, k)
        ix = ((rr * np.cos(th) + 1) / 2 * (n - 1)).astype(int)
        iy = ((rr * np.sin(th) + 1) / 2 * (n - 1)).astype(int)
        acc = np.zeros((n, n))
        np.add.at(acc, (iy, ix), rng.uniform(0.25, 0.9, k) ** 2)
        acc = gaussian_filter(acc, 0.7) * 3.4
        haze = 0.08 * np.exp(-(np.hypot(X, Y) / R) ** 2)
        img = (acc + haze)[..., None] * np.array(to_rgb("#cfe0ff"))
    elif t == "PN":
        r, _, _ = _ellipse_r(X, Y, q, pa)
        r = r / R
        ring = np.exp(-(((r - 0.8) / 0.22) ** 2))
        inner = np.exp(-((r / 0.7) ** 2))
        img = ring[..., None] * np.array(to_rgb("#ff6b8a")) + inner[..., None] * np.array(to_rgb("#53f0d8")) * 0.7
        if m == 27 or m == 76:
            lobes = np.exp(-(((X * 0.8) / (R * 0.9)) ** 2 + (Y / (R * 0.55)) ** 2))
            img = img * 0.4 + lobes[..., None] * np.array(to_rgb("#6ff2d2")) * 0.8
    img = np.clip(img * 1.1, 0, 1)
    alpha = np.clip(img.max(axis=-1) * 1.4, 0, 1)
    rgba = np.concatenate([img, alpha[..., None]], axis=-1)
    illustrative = t in ("GC", "Neb", "OC+Neb", "PN", "GxyCld", "OC", "Ast")
    return rgba, fov, illustrative


def _field_stars(ax, obj, fov, stars, vecs):
    """Real HYG stars inside the card's field of view."""
    c = data.radec_to_xyz(obj["ra_deg"], obj["dec_deg"])
    cosr = np.cos(np.radians(fov / 60 / 2 * 1.45))
    sel = vecs @ c > cosr
    if not sel.any():
        return 0
    s = stars[sel]
    x, y = local_stereo(vecs[sel], c)
    scale = 2 / np.radians(fov / 60)
    lim = 11.0
    glow_scatter(ax, x * scale, y * scale, s["mag"].values, s["ci"].values, limit=lim,
                 scale=0.6 if obj["type"] not in ("OC", "Ast", "**") else 1.3, zorder=5)
    return int(sel.sum())


def messier_poster(out):
    m = data.messier().copy()
    m["m"] = m["m"].astype(int)
    stars = data.load_stars()
    stars = stars[stars["mag"] < 11.5]
    vecs = data.radec_to_xyz(stars["ra_deg"].values, stars["dec_deg"].values)

    cols, rows = 11, 10
    fig = plt.figure(figsize=(24, 25.5))
    radial_background(fig, inner="#0d1230", outer="#020309", center=(0.5, 0.5))
    left, right, top, bottom = 0.025, 0.975, 0.925, 0.02
    cw = (right - left) / cols
    ch = (top - bottom) / rows
    pad = 0.004

    for i, (_, o) in enumerate(m.iterrows()):
        r, c = divmod(i, cols)
        x0 = left + c * cw + pad
        y0 = top - (r + 1) * ch + pad
        card = fig.add_axes([x0, y0, cw - 2 * pad, ch - 2 * pad])
        card.set_xlim(0, 1)
        card.set_ylim(0, 1)
        card.set_axis_off()
        card.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0,rounding_size=0.04",
                                      facecolor="#050817", edgecolor="#26305e", lw=0.8))
        # picture area
        pic = fig.add_axes([x0 + 0.012 * cw, y0 + 0.2 * ch, cw - 2 * pad - 0.024 * cw, ch * 0.64])
        pic.set_xlim(-1, 1)
        pic.set_ylim(-1, 1)
        pic.set_aspect("equal")
        pic.set_axis_off()
        rgba, fov, _ = _glyph(o)
        pic.imshow(rgba, extent=[-1, 1, -1, 1], origin="lower", interpolation="bilinear", zorder=2)
        _field_stars(pic, o, fov, stars, vecs)
        pic.set_xlim(-1, 1)
        pic.set_ylim(-1, 1)

        col = TYPE_COLOR.get(o["type"], "#ffffff")
        card.text(0.07, 0.93, f"M{o['m']}", fontsize=17, color=PALETTE["title"], va="top", fontweight="light")
        card.text(0.93, 0.915, TYPE_LABEL.get(o["type"], o["type"]), fontsize=5.6, color=col, va="top", ha="right")
        name = o["name"].strip() or MESSIER_NAMES.get(o["m"], "")
        name = MESSIER_NAMES.get(o["m"]) or name
        card.text(0.5, 0.135, name.title() if name.islower() else name, fontsize=7.4, color=PALETTE["star_label"],
                  ha="center", va="bottom")
        fovtxt = f"{fov / 60:.1f}°" if fov >= 60 else f"{fov:.0f}'"
        mag = f"mag {o['mag']:.1f}" if o["mag"] == o["mag"] else ""
        card.text(0.5, 0.06, f"{o['const'].upper()} · {mag} · field {fovtxt}", fontsize=5.6,
                  color=PALETTE["grid_label"], ha="center", va="bottom")

    # legend card in the last slot
    r, c = divmod(len(m), cols)
    lx = left + c * cw + pad
    ly = top - (r + 1) * ch + pad
    lg = fig.add_axes([lx, ly, cw - 2 * pad, ch - 2 * pad])
    lg.set_axis_off()
    lg.set_xlim(0, 1)
    lg.set_ylim(0, 1)
    lg.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor="#0a0f26", edgecolor="#3a4a8a", lw=0.8))
    yy = 0.88
    for t in ("Gxy", "GC", "OC", "Neb", "OC+Neb", "PN", "GxyCld"):
        lg.scatter([0.12], [yy], s=30, color=TYPE_COLOR[t])
        lg.text(0.22, yy, TYPE_LABEL[t], fontsize=6.5, color=PALETTE["subtitle"], va="center")
        yy -= 0.1
    lg.text(0.08, 0.12, "M102 omitted:\nits identity is disputed", fontsize=6, color=PALETTE["grid_label"])

    title_block(fig, "The Messier Catalogue",
                "109 of Charles Messier's 110 'not-comets' · galaxy shapes from catalogue sizes & position angles · "
                "bright stars are real HYG stars · nebula textures and faint cluster members are illustrative",
                y=0.975, size=34)
    return out.save(fig, "messier_catalogue")


def render(out, kind="galaxies", **_):
    return [galaxies(out)] if kind == "galaxies" else [messier_poster(out)]
