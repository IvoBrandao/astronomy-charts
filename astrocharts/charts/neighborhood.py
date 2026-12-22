"""3D map of every catalogued star within 20 parsecs of the Sun.

Coordinates are galactic: the grid disc is the galactic plane, +x points to the
galactic centre. Each star stands on a stalk dropped to the plane, the classic
way to read depth in a 3D star map.
"""

from __future__ import annotations

import io

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from PIL import Image
from tqdm import tqdm

from .. import data
from ..style import PALETTE, radial_background, title_block

RADIUS_PC = 20.0
LABELS = {
    "Rigil Kentaurus", "Barnard's Star", "Wolf 359", "Lalande 21185", "Sirius", "Luyten's Star", "Ross 128",
    "Procyon", "Altair", "Vega", "Fomalhaut", "Arcturus", "Pollux", "Capella", "Castor", "Kapteyn's Star",
    "Van Maanen's Star", "Groombridge 34", "Ran", "Ross 614", "Denebola", "Wolf 1061", "Groombridge 1830",
    "Alchiba", "Rasalhague", "Caph", "Achird", "Menkent", "Keid", "Mothallah", "Diadem", "Zosma",
}


def _sample():
    s = data.load_stars()
    s = s[(s["dist"] < RADIUS_PC) & s["absmag"].notna()].copy()
    g = s[["x", "y", "z"]].values @ data.EQ_TO_GAL.T
    s["gx"], s["gy"], s["gz"] = g[:, 0], g[:, 1], g[:, 2]
    s["lum"] = 10 ** ((4.83 - s["absmag"]) / 2.5)
    return s


def _draw(ax, s, elev, azim, labels=True):
    ax.set_facecolor((0, 0, 0, 0))
    ax.set_axis_off()
    R = RADIUS_PC
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    ax.set_zlim(-R * 0.75, R * 0.75)
    ax.set_box_aspect((1, 1, 0.75), zoom=1.3)
    ax.view_init(elev=elev, azim=azim)

    # galactic plane: rings + spokes
    th = np.linspace(0, 2 * np.pi, 181)
    rings = [np.c_[r * np.cos(th), r * np.sin(th), np.zeros_like(th)] for r in (5, 10, 15, 20)]
    spokes = [np.array([[0, 0, 0], [R * np.cos(a), R * np.sin(a), 0]]) for a in np.radians(np.arange(0, 360, 30))]
    ax.add_collection3d(Line3DCollection(rings, colors="#3a4c8f", linewidths=0.7, alpha=0.7))
    ax.add_collection3d(Line3DCollection(spokes, colors="#2a376b", linewidths=0.5, alpha=0.6))
    for r in (5, 10, 15, 20):
        ax.text(r * 0.72, -r * 0.72, 0, f"{r} pc", color=PALETTE["grid_label"], fontsize=7)
    ax.text(R * 1.12, 0, 0, "TOWARD GALACTIC CENTRE", color=PALETTE["galactic"], fontsize=8, ha="center")

    x, y, z = s["gx"].values, s["gy"].values, s["gz"].values
    stalks = [np.array([[a, b, 0], [a, b, c]]) for a, b, c in zip(x, y, z)]
    up = z >= 0
    cols = np.where(up[:, None], [[0.45, 0.6, 1.0, 0.18]], [[1.0, 0.55, 0.45, 0.14]])
    ax.add_collection3d(Line3DCollection(stalks, colors=cols, linewidths=0.4))
    ax.scatter(x, y, np.zeros_like(z), s=1.2, c=cols[:, :3], alpha=0.35, lw=0, depthshade=False)

    rgb = data.bv_to_rgb(s["ci"].values)
    size = np.clip(np.log10(s["lum"].values) + 5.0, 0.3, None) ** 2.3 * 0.55
    bright = s["lum"].values > 0.08  # halos only for stars that would actually glow
    for f, a in ((7, 0.05), (2.8, 0.14)):
        ax.scatter(x[bright], y[bright], z[bright], s=size[bright] * f, c=np.c_[rgb[bright], np.full(bright.sum(), a)],
                   lw=0, depthshade=False)
    ax.scatter(x, y, z, s=size, c=np.c_[rgb, np.where(bright, 0.95, 0.7)], lw=0, depthshade=False)
    # the Sun
    ax.scatter([0], [0], [0], s=90, c=PALETTE["accent"], lw=0, depthshade=False)
    ax.scatter([0], [0], [0], s=600, c=PALETTE["accent"], alpha=0.12, lw=0, depthshade=False)
    if labels:
        ax.text(0, 0, 1.2, "SUN", color=PALETTE["accent"], fontsize=9, ha="center", fontweight="semibold")
        for _, r in s[s["proper"].isin(LABELS)].iterrows():
            ax.text(r["gx"], r["gy"], r["gz"] + 0.7, r["proper"], color=PALETTE["star_label"], fontsize=6.5,
                    ha="center", alpha=0.9)


def render_static(out, s):
    fig = plt.figure(figsize=(16, 13))
    radial_background(fig, inner="#0e1838", center=(0.5, 0.45))
    ax = fig.add_axes([-0.06, -0.08, 1.12, 1.02], projection="3d")
    _draw(ax, s, elev=24, azim=-58)
    title_block(fig, "Our Stellar Neighbourhood",
                f"all {len(s):,} catalogued stars within {RADIUS_PC:g} parsecs ({RADIUS_PC * 3.2616:.0f} light-years) "
                "· galactic coordinates · blue stalks rise above the galactic plane, red ones hang below · "
                "dot size scales with luminosity", y=0.965, size=28)
    return out.save(fig, "neighborhood_20pc")


def render_gif(out, s, size_px=640):
    frames = []
    fig = plt.figure(figsize=(7.6, 7.6), dpi=size_px / 7.6)
    for i in tqdm(range(out.frames), desc="   neighbourhood frames", leave=False):
        fig.clear()
        radial_background(fig, inner="#0e1838", grain=False)
        ax = fig.add_axes([0.02, -0.02, 0.96, 0.94], projection="3d")
        t = i / out.frames
        _draw(ax, s, elev=22 + 10 * np.sin(2 * np.pi * t), azim=-60 + 360 * t, labels=False)
        fig.text(0.5, 0.95, "STARS WITHIN 20 PARSECS", ha="center", color=PALETTE["title"], fontsize=14,
                 fontweight="light")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=size_px / 7.6, facecolor=PALETTE["bg_outer"])
        frames.append(Image.open(buf).convert("RGB").quantize(colors=255, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    plt.close(fig)
    p = out.path("neighborhood_rotating", "gif")
    frames[0].save(p, save_all=True, append_images=frames[1:], duration=70, loop=0, optimize=True)
    return p


def render_html(out, s):
    import plotly.graph_objects as go

    rgb = (data.bv_to_rgb(s["ci"].values) * 255).astype(int)
    colors = [f"rgb({r},{g},{b})" for r, g, b in rgb]
    size = np.clip(np.log10(s["lum"].values) + 3.2, 0.3, None) * 3.2 + 1.5
    name = [p or (f"Gl {g}" if g else (f"HIP {int(h)}" if h == h else "star"))
            for p, g, h in zip(s["proper"], s["gl"], s["hip"])]
    hover = [f"<b>{n}</b><br>{d * 3.2616:.1f} ly · {sp or '?'}<br>L = {L:.3g} L☉"
             for n, d, sp, L in zip(name, s["dist"], s["spect"].fillna(""), s["lum"])]
    th = np.linspace(0, 2 * np.pi, 181)
    traces = []
    for r in (5, 10, 15, 20):
        traces.append(go.Scatter3d(x=r * np.cos(th), y=r * np.sin(th), z=0 * th, mode="lines", hoverinfo="skip",
                                   line=dict(color="rgba(70,90,160,0.6)", width=2), showlegend=False))
    sx, sy, sz = [], [], []
    for a, b, c in zip(s["gx"], s["gy"], s["gz"]):
        sx += [a, a, None]
        sy += [b, b, None]
        sz += [0, c, None]
    traces.append(go.Scatter3d(x=sx, y=sy, z=sz, mode="lines", hoverinfo="skip", name="stalks",
                               line=dict(color="rgba(120,150,255,0.25)", width=1)))
    traces.append(go.Scatter3d(x=s["gx"], y=s["gy"], z=s["gz"], mode="markers", text=hover, hoverinfo="text",
                               marker=dict(size=size, color=colors, opacity=0.95, line=dict(width=0)), name="stars"))
    traces.append(go.Scatter3d(x=[0], y=[0], z=[0], mode="markers+text", text=["Sun"], textposition="top center",
                               marker=dict(size=7, color="#ffcf70"), textfont=dict(color="#ffcf70"), name="Sun"))
    lab = s[s["proper"].isin(LABELS)]
    traces.append(go.Scatter3d(x=lab["gx"], y=lab["gy"], z=lab["gz"], mode="text", text=lab["proper"],
                               textposition="top center", textfont=dict(color="#f3ead2", size=10), hoverinfo="skip",
                               name="names"))
    fig = go.Figure(traces)
    axis = dict(visible=False, showbackground=False)
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#02030a",
        scene=dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="data", bgcolor="#02030a",
                   camera=dict(eye=dict(x=1.1, y=-1.1, z=0.6))),
        title=dict(text=f"Stars within {RADIUS_PC:g} pc — galactic coordinates, +x → galactic centre", x=0.5,
                   font=dict(color="#f5f1e6", size=18)),
        margin=dict(l=0, r=0, t=50, b=0),
    )
    p = out.path("neighborhood_20pc", "html")
    fig.write_html(p, include_plotlyjs="cdn")
    return p


def render(out, **_):
    s = _sample()
    return [render_static(out, s), render_gif(out, s), render_html(out, s)]
