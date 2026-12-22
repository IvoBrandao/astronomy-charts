"""3D celestial sphere: static globe renders, a rotating GIF and an interactive HTML globe.

The globe is drawn in sky-correct orientation (constellations look as they do
from Earth), with the far hemisphere ghosted through the glass.
"""

from __future__ import annotations

import io

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle
from PIL import Image
from tqdm import tqdm

from .. import data
from ..geometry import ortho, view_matrix
from ..sky import milky_way, sky_geometry
from ..style import MILKYWAY_CMAP, PALETTE, glow_scatter, label, radial_background, title_block

MAG_LIMIT = 6.0


def _project(vecs, m):
    x, y, d = ortho(vecs, m)
    return -x, y, d  # mirror: sky-correct orientation


def _grid_paths():
    paths = []
    for dec in range(-60, 90, 30):
        ra = np.linspace(0, 360, 241)
        paths.append(data.radec_to_xyz(ra, np.full_like(ra, dec)))
    for h in range(0, 24, 2):
        dec = np.linspace(-90, 90, 121)
        paths.append(data.radec_to_xyz(np.full_like(dec, h * 15), dec))
    return paths


def _depth_segments(paths, m, front=True):
    """Cut 3D polylines into 2D segments on one side of the globe, with per-segment depth."""
    segs, depth = [], []
    for p in paths:
        x, y, d = _project(p, m)
        mid = (d[:-1] + d[1:]) / 2
        keep = mid > 0 if front else mid <= 0
        pts = np.stack([x, y], axis=-1)
        for i in np.where(keep)[0]:
            segs.append(pts[i : i + 2])
            depth.append(abs(mid[i]))
    return segs, np.asarray(depth)


def draw_globe(ax, lon, lat, labels=True, names=True, res=520):
    geo = sky_geometry(MAG_LIMIT)
    m = view_matrix(lon, lat)

    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.18, 1.18)
    ax.set_aspect("equal")
    ax.set_axis_off()
    disc = Circle((0, 0), 1.0, transform=ax.transData)

    # sphere body: lit disc + Milky Way texture, sampled through the inverse projection
    E = 1.18
    xs = np.linspace(-E, E, res)
    X, Y = np.meshgrid(xs, xs)
    r = np.hypot(X, Y)
    inside = r < 1
    Z = np.sqrt(np.clip(1 - r**2, 0, 1))
    cam = np.stack([-X, Y, Z], axis=-1)  # undo mirror
    ra, dec = data.xyz_to_radec(cam @ m + 1e-12)  # inverse rotation
    mw = np.where(inside, milky_way(ra, dec), 0)

    L = np.array([-0.45, 0.55, 0.70])
    L = L / np.linalg.norm(L)
    lambert = np.clip(X * L[0] + Y * L[1] + Z * L[2], 0, 1)
    fresnel = (1 - Z) ** 3
    dark, lit, rim = (np.array(to_rgb(c)) for c in ("#03050f", "#22357a", "#6d8cff"))
    body = dark + (lit - dark) * (0.12 + 0.88 * lambert[..., None] ** 1.3)
    body = body + rim * 0.45 * fresnel[..., None]
    mwc = MILKYWAY_CMAP(mw)
    a = mwc[..., 3:4] * 1.3 * (0.3 + 0.7 * lambert[..., None] ** 0.6)
    body = body * (1 - a) + mwc[..., :3] * a
    # specular highlight
    hx, hy = L[0] * 0.55, L[1] * 0.55
    spec = np.exp(-((X - hx) ** 2 + (Y - hy) ** 2) / 0.045)
    body = body + 0.10 * spec[..., None]
    alpha = inside.astype(float)
    # soft atmosphere outside the disc
    halo = np.exp(-np.clip(r - 1, 0, None) / 0.035) * (r >= 1)
    halo_rgb = np.array(to_rgb("#4566d6"))
    body = np.where(inside[..., None], body, halo_rgb)
    alpha = np.where(inside, 1.0, 0.55 * halo)
    img = np.concatenate([np.clip(body, 0, 1), alpha[..., None]], axis=-1)
    ax.imshow(img, extent=[-E, E, -E, E], origin="lower", zorder=1, interpolation="bilinear")

    # far side, ghosted through the glass
    segs, d = _depth_segments(geo.figure_paths, m, front=False)
    if segs:
        ax.add_collection(LineCollection(segs, colors=PALETTE["lines"], linewidths=0.5, alpha=0.08, zorder=1.5,
                                         clip_path=disc))

    # grid, constellation lines on the near side, faded toward the limb
    gsegs, gd = _depth_segments(_grid_paths(), m)
    gc = np.concatenate([np.tile(to_rgb(PALETTE["grid"]), (len(gd), 1)), (0.35 + 0.55 * gd)[:, None]], axis=1)
    ax.add_collection(LineCollection(gsegs, colors=gc, linewidths=0.55, zorder=2))
    segs, d = _depth_segments(geo.figure_paths, m)
    lc = np.concatenate([np.tile(to_rgb(PALETTE["lines"]), (len(d), 1)), (0.15 + 0.6 * d)[:, None]], axis=1)
    ax.add_collection(LineCollection(segs, colors=lc, linewidths=0.8, zorder=3))

    # stars: dim toward the limb as if seen through the curved glass
    x, y, dd = _project(geo.star_vecs, m)
    f = dd > 0
    mag_eff = geo.stars["mag"].values[f] + 1.5 * (1 - dd[f]) ** 2
    glow_scatter(ax, x[f], y[f], mag_eff, geo.stars["ci"].values[f], limit=MAG_LIMIT, scale=0.9, zorder=4)

    if labels:
        for abbr, name, v in geo.labels:
            lx, ly, ld = _project(v[None], m)
            if ld[0] > 0.35:
                label(ax, lx[0], ly[0] - 0.02, " ".join(name.upper()), PALETTE["const_label"], 5.2, ha="center",
                      va="top", alpha=float(min(1, ld[0] * 1.3)), zorder=6)
    if names:
        nm = geo.named[geo.named["mag"] < 1.3]
        vx = data.radec_to_xyz(nm["ra_deg"].values, nm["dec_deg"].values)
        x, y, dd = _project(vx, m)
        for xi, yi, di, n in zip(x, y, dd, nm["proper"]):
            if di > 0.3:
                label(ax, xi + 0.018, yi + 0.01, n, PALETTE["star_label"], 6, alpha=float(min(1, di * 1.2)), zorder=7)

    # specular rim
    ax.add_patch(Circle((0, 0), 1.0, facecolor="none", edgecolor="#8fa6ff", lw=0.9, alpha=0.55, zorder=8))
    ax.add_patch(Circle((0, 0), 0.995, facecolor="none", edgecolor="#ffffff", lw=0.3, alpha=0.25, zorder=8))


def render_static(out):
    paths = []
    for stem, lon, lat, title in (
        ("globe_north", 80, 38, "Celestial Sphere · North"),
        ("globe_south", 200, -42, "Celestial Sphere · South"),
        ("globe_orion", 85, 5, "Celestial Sphere · Orion & the Winter Hexagon"),
    ):
        fig = plt.figure(figsize=(11, 11.6))
        radial_background(fig, inner="#0f1838", center=(0.5, 0.46))
        ax = fig.add_axes([0.03, 0.02, 0.94, 0.88])
        draw_globe(ax, lon, lat)
        title_block(fig, title, f"{len(sky_geometry(MAG_LIMIT).stars):,} stars to magnitude {MAG_LIMIT:g} · "
                                "orthographic view · far side ghosted", y=0.97, size=26)
        paths.append(out.save(fig, stem))
    return paths


def render_gif(out, lat=22.0, size_px=640):
    n = out.frames
    frames = []
    fig = plt.figure(figsize=(7.2, 7.2), dpi=size_px / 7.2)
    for i in tqdm(range(n), desc="   globe frames", leave=False):
        fig.clear()
        radial_background(fig, inner="#0f1838", grain=False)
        ax = fig.add_axes([0, 0, 1, 1])
        draw_globe(ax, 360.0 * i / n, lat + 10 * np.sin(2 * np.pi * i / n), labels=True, names=False, res=360)
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=size_px / 7.2, facecolor=PALETTE["bg_outer"])
        frames.append(Image.open(buf).convert("RGB").quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    plt.close(fig)
    p = out.path("globe_rotating", "gif")
    frames[0].save(p, save_all=True, append_images=frames[1:], duration=70, loop=0, optimize=True)
    return p


def render_html(out):
    import plotly.graph_objects as go

    geo = sky_geometry(MAG_LIMIT)
    st = geo.stars
    v = geo.star_vecs
    rgb = (data.bv_to_rgb(st["ci"].values) * 255).astype(int)
    colors = [f"rgb({r},{g},{b})" for r, g, b in rgb]
    size = np.clip(6.5 - st["mag"].values, 0.4, None) ** 1.15 + 1.0
    hover = [
        f"{p or ('HIP ' + str(int(h)) if h == h else 'star')}<br>mag {m:.2f}<br>{s or ''}<br>RA {ra / 15:.2f}h Dec {de:+.1f}°"
        for p, h, m, s, ra, de in zip(st["proper"], st["hip"], st["mag"], st["spect"].fillna(""), st["ra_deg"], st["dec_deg"])
    ]
    traces = []
    # constellation lines as one trace with None separators
    lx, ly, lz = [], [], []
    for p in geo.figure_paths:
        lx += [*p[:, 0], None]
        ly += [*p[:, 1], None]
        lz += [*p[:, 2], None]
    traces.append(go.Scatter3d(x=lx, y=ly, z=lz, mode="lines", line=dict(color="rgba(127,156,245,0.55)", width=2),
                               hoverinfo="skip", name="Constellations"))
    gx, gy, gz = [], [], []
    for p in _grid_paths():
        gx += [*p[:, 0], None]
        gy += [*p[:, 1], None]
        gz += [*p[:, 2], None]
    traces.append(go.Scatter3d(x=gx, y=gy, z=gz, mode="lines", line=dict(color="rgba(60,80,140,0.35)", width=1),
                               hoverinfo="skip", name="RA/Dec grid", visible="legendonly"))
    traces.append(go.Scatter3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], mode="markers",
                               marker=dict(size=size, color=colors, opacity=0.95, line=dict(width=0)),
                               text=hover, hoverinfo="text", name="Stars"))
    lab = np.array([c for _, _, c in geo.labels]) * 1.02
    traces.append(go.Scatter3d(x=lab[:, 0], y=lab[:, 1], z=lab[:, 2], mode="text",
                               text=[n.upper() for _, n, _ in geo.labels],
                               textfont=dict(color="rgba(169,187,255,0.75)", size=9), hoverinfo="skip",
                               name="Names"))
    fig = go.Figure(traces)
    axis = dict(visible=False, showbackground=False)
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#02030a", plot_bgcolor="#02030a",
        scene=dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="data", bgcolor="#02030a",
                   camera=dict(eye=dict(x=1.3, y=1.3, z=0.5))),
        title=dict(text="The Celestial Sphere — drag to rotate, scroll to zoom", x=0.5,
                   font=dict(color="#f5f1e6", size=18)),
        legend=dict(font=dict(color="#8c97bd")), margin=dict(l=0, r=0, t=50, b=0),
    )
    p = out.path("celestial_sphere", "html")
    fig.write_html(p, include_plotlyjs="cdn", full_html=True)
    return p


def render(out, **_):
    return [*render_static(out), render_gif(out), render_html(out)]
