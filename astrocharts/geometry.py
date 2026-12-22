"""Projections and spherical geometry used by the charts."""

from __future__ import annotations

import numpy as np

from .data import radec_to_xyz


def slerp(a, b, n=16):
    """Points along the great circle from unit vector a to b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    omega = np.arccos(np.clip(np.dot(a, b), -1, 1))
    t = np.linspace(0, 1, n)[:, None]
    if omega < 1e-9:
        return np.repeat(a[None], n, axis=0)
    return (np.sin((1 - t) * omega) * a + np.sin(t * omega) * b) / np.sin(omega)


def stereo_polar(ra_deg, dec_deg, north=True):
    """Stereographic projection centred on a celestial pole, as seen from inside the sphere.

    Returns x, y with RA 0h at the bottom; RA runs counter-clockwise for the north
    chart and clockwise for the south one (what you see looking up).
    """
    ra = np.radians(np.asarray(ra_deg, float))
    dec = np.radians(np.asarray(dec_deg, float))
    polar_dist = (np.pi / 2 - dec) if north else (np.pi / 2 + dec)
    r = 2 * np.tan(polar_dist / 2)
    theta = (ra if north else -ra) - np.pi / 2
    return r * np.cos(theta), r * np.sin(theta)


def stereo_radius(dec_limit_deg, north=True):
    d = np.radians(dec_limit_deg)
    return 2 * np.tan(((np.pi / 2 - d) if north else (np.pi / 2 + d)) / 2)


def view_matrix(lon_deg, lat_deg, roll_deg=0.0):
    """Rotation taking world vectors to a camera frame looking at (lon, lat).

    Camera frame: +z towards the viewer, +x right, +y up.
    """
    lon, lat, roll = np.radians([lon_deg, lat_deg, roll_deg])
    f = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])  # out of screen
    up0 = np.array([0.0, 0.0, 1.0])
    right = np.cross(up0, f)
    if np.linalg.norm(right) < 1e-9:
        right = np.array([0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(f, right)
    m = np.stack([right, up, f])
    c, s = np.cos(roll), np.sin(roll)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ m


def ortho(vecs, m):
    """Orthographic projection of unit vectors. Returns x, y, depth (depth>0 = visible side)."""
    v = np.asarray(vecs) @ m.T
    return v[..., 0], v[..., 1], v[..., 2]


def local_tangent_frame(center_vec):
    """Basis (east, north, out) at a point on the sphere for gnomonic/stereo local maps."""
    c = center_vec / np.linalg.norm(center_vec)
    z = np.array([0.0, 0.0, 1.0])
    east = np.cross(z, c)
    if np.linalg.norm(east) < 1e-9:
        east = np.array([0.0, 1.0, 0.0])
    east /= np.linalg.norm(east)
    north = np.cross(c, east)
    return east, north, c


def local_stereo(vecs, center_vec):
    """Stereographic projection about an arbitrary centre (east to the left, as on the sky)."""
    e, n, c = local_tangent_frame(center_vec)
    v = np.asarray(vecs)
    k = 2.0 / (1.0 + v @ c)
    return -(v @ e) * k, (v @ n) * k


def centroid(ra_deg, dec_deg):
    v = radec_to_xyz(ra_deg, dec_deg).reshape(-1, 3).mean(axis=0)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------------------
# Mollweide (equal-area all-sky)
# ---------------------------------------------------------------------------
SQRT2 = np.sqrt(2.0)


def mollweide(lon_deg, lat_deg):
    """Forward Mollweide. lon in [-180, 180] (positive = left on the sky map is handled by caller)."""
    lon = np.radians(np.asarray(lon_deg, float))
    lat = np.radians(np.asarray(lat_deg, float))
    theta = lat.copy()
    target = np.pi * np.sin(lat)
    for _ in range(30):
        f = 2 * theta + np.sin(2 * theta) - target
        df = 2 + 2 * np.cos(2 * theta)
        step = np.where(np.abs(df) > 1e-12, f / np.where(np.abs(df) > 1e-12, df, 1), 0)
        theta = theta - step
        if np.all(np.abs(step) < 1e-10):
            break
    x = 2 * SQRT2 / np.pi * lon * np.cos(theta)
    y = SQRT2 * np.sin(theta)
    return x, y


def mollweide_inverse(x, y):
    """Returns lon_deg, lat_deg, valid-mask."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    s = np.clip(y / SQRT2, -1, 1)
    theta = np.arcsin(s)
    lat = np.arcsin(np.clip((2 * theta + np.sin(2 * theta)) / np.pi, -1, 1))
    c = np.cos(theta)
    lon = np.pi * x / (2 * SQRT2 * np.where(c > 1e-9, c, 1e-9))
    valid = (np.abs(lon) <= np.pi) & (np.abs(y) <= SQRT2)
    return np.degrees(lon), np.degrees(lat), valid
