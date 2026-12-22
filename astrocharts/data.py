"""Catalog loading and coordinate helpers.

Sources:
  * HYG v4.x star catalog (astronexus, CC BY-SA 4.0) — positions, distances,
    3D positions/velocities, B-V colour, spectral type, proper names.
  * HYG deep-sky catalog (dso.csv) — ~220k galaxies plus NGC/IC/Messier objects.
  * Stellarium "modern_iau" sky culture — constellation stick figures and the
    official IAU boundaries (B1875, precessed here to J2000).
"""

from __future__ import annotations

import glob
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
HYG_DIR = ROOT / "data" / "hyg" / "data"
STELLARIUM_JSON = ROOT / "data" / "stellarium_data" / "modern_iau" / "index.json"

# ICRS (J2000 equatorial) -> galactic rotation matrix (Hipparcos definition).
EQ_TO_GAL = np.array(
    [
        [-0.0548755604, -0.8734370902, -0.4838350155],
        [+0.4941094279, -0.4448296300, +0.7469822445],
        [-0.8676661490, -0.1980763734, +0.4559837762],
    ]
)
OBLIQUITY_J2000 = np.radians(23.4392911)


# ---------------------------------------------------------------------------
# Vector helpers
# ---------------------------------------------------------------------------
def radec_to_xyz(ra_deg, dec_deg):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


def xyz_to_radec(v):
    v = np.asarray(v, dtype=float)
    r = np.linalg.norm(v, axis=-1)
    ra = np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(v[..., 2] / r, -1, 1)))
    return ra, dec


def eq_to_gal(ra_deg, dec_deg):
    """Return galactic (l, b) in degrees, l in [0, 360)."""
    g = radec_to_xyz(ra_deg, dec_deg) @ EQ_TO_GAL.T
    return xyz_to_radec(g)


def gal_to_eq(l_deg, b_deg):
    v = radec_to_xyz(l_deg, b_deg) @ EQ_TO_GAL
    return xyz_to_radec(v)


def ecliptic_radec(n=721):
    lam = np.radians(np.linspace(0, 360, n))
    e = OBLIQUITY_J2000
    v = np.stack([np.cos(lam), np.sin(lam) * np.cos(e), np.sin(lam) * np.sin(e)], axis=-1)
    return xyz_to_radec(v)


def galactic_equator_radec(n=721):
    return gal_to_eq(np.linspace(0, 360, n), np.zeros(n))


def precession_matrix_from_j2000(jd: float) -> np.ndarray:
    """IAU 1976 (Lieske) precession: J2000 mean equator -> mean equator of date."""
    t = (jd - 2451545.0) / 36525.0
    asec = np.pi / (180 * 3600)
    zeta = (2306.2181 * t + 0.30188 * t**2 + 0.017998 * t**3) * asec
    z = (2306.2181 * t + 1.09468 * t**2 + 0.018203 * t**3) * asec
    theta = (2004.3109 * t - 0.42665 * t**2 - 0.041833 * t**3) * asec
    # Standard composition P = Rz(z) . Ry(-theta) . Rz(zeta) with rotation of vectors.
    rz = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    ry = lambda a: np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    return rz(z) @ ry(theta) @ rz(zeta)


B1875_JD = 2405889.258550475


# ---------------------------------------------------------------------------
# Star colour: B-V -> temperature -> sRGB
# ---------------------------------------------------------------------------
def bv_to_temperature(bv):
    """Ballesteros (2012) formula."""
    bv = np.clip(np.asarray(bv, dtype=float), -0.4, 2.0)
    return 4600.0 * (1.0 / (0.92 * bv + 1.7) + 1.0 / (0.92 * bv + 0.62))


def temperature_to_rgb(t):
    """Blackbody colour approximation (Tanner Helland fit), returns floats 0..1."""
    t = np.clip(np.asarray(t, dtype=float), 1000, 40000) / 100.0
    r = np.where(t <= 66, 255.0, 329.698727446 * np.power(np.maximum(t - 60, 1e-6), -0.1332047592))
    g = np.where(
        t <= 66,
        99.4708025861 * np.log(t) - 161.1195681661,
        288.1221695283 * np.power(np.maximum(t - 60, 1e-6), -0.0755148492),
    )
    b = np.where(
        t >= 66,
        255.0,
        np.where(t <= 19, 0.0, 138.5177312231 * np.log(np.maximum(t - 10, 1e-6)) - 305.0447927307),
    )
    return np.clip(np.stack([r, g, b], axis=-1) / 255.0, 0, 1)


def bv_to_rgb(bv, saturation: float = 1.5):
    """Star colour from B-V with a saturation boost so hues read on dark backgrounds."""
    rgb = temperature_to_rgb(bv_to_temperature(np.nan_to_num(bv, nan=0.65)))
    grey = rgb.mean(axis=-1, keepdims=True)
    rgb = np.clip(grey + (rgb - grey) * saturation, 0, 1)
    # renormalise so the brightest channel is 1 (colour, not brightness)
    return rgb / np.maximum(rgb.max(axis=-1, keepdims=True), 1e-6)


SPECTRAL_TO_BV = {"O": -0.32, "B": -0.2, "A": 0.05, "F": 0.45, "G": 0.65, "K": 1.1, "M": 1.6}


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def latest_hyg_csv() -> Path:
    files = glob.glob(str(HYG_DIR / "hyg" / "CURRENT" / "hyg_v*.csv.gz"))
    files = [f for f in files if Path(f).stat().st_size > 1_000_000]  # skip LFS pointers
    if not files:
        raise FileNotFoundError(
            "HYG catalog not found (or only an LFS pointer is present). Run `make data`."
        )
    return Path(max(files, key=lambda f: int(re.search(r"hyg_v(\d+)", f).group(1))))


@lru_cache(maxsize=1)
def load_stars() -> pd.DataFrame:
    df = pd.read_csv(latest_hyg_csv(), low_memory=False)
    df = df[df["proper"].fillna("") != "Sol"].copy()
    df["ra_deg"] = df["ra"] * 15.0
    df["dec_deg"] = df["dec"]
    # fill missing colour from spectral class
    sp = df["spect"].fillna("").astype(str).str.strip().str[:1].str.upper()
    df["ci_measured"] = df["ci"].notna()
    df["ci"] = df["ci"].fillna(sp.map(SPECTRAL_TO_BV)).fillna(0.65)
    df["proper"] = df["proper"].fillna("").astype(str)
    df["con"] = df["con"].fillna("").astype(str)
    df["bayer"] = df["bayer"].fillna("").astype(str)
    df["gl"] = df["gl"].fillna("").astype(str)
    df["hip"] = pd.to_numeric(df["hip"], errors="coerce")
    return df.reset_index(drop=True)


def dso_csv() -> Path:
    p = HYG_DIR / "misc" / "dso.csv.gz"
    if not p.exists() or p.stat().st_size < 1_000_000:
        raise FileNotFoundError("Deep-sky catalog not found. Run `make data`.")
    return p


@lru_cache(maxsize=1)
def load_dso() -> pd.DataFrame:
    df = pd.read_csv(dso_csv(), low_memory=False)
    df["ra_deg"] = df["ra"] * 15.0
    df["dec_deg"] = df["dec"]
    for c in ("type", "name", "cat1", "cat2", "id1", "id2", "dupcat", "const"):
        df[c] = df[c].fillna("").astype(str)
    return df


def messier(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = load_dso() if df is None else df
    m1 = df[df["cat1"] == "M"].assign(m=lambda d: d["id1"])
    m2 = df[(df["cat2"] == "M") & (df["cat1"] != "M")].assign(m=lambda d: d["id2"])
    m = pd.concat([m1, m2])
    m["m"] = pd.to_numeric(m["m"].str.extract(r"(\d+)")[0], errors="coerce")
    return m.dropna(subset=["m"]).drop_duplicates("m").sort_values("m")


@dataclass
class Constellation:
    abbr: str
    name: str
    english: str
    lines: list[list[int]] = field(default_factory=list)


@dataclass
class SkyCulture:
    constellations: list[Constellation]
    boundaries: list[np.ndarray]  # each: (n, 2) array of ra_deg, dec_deg (J2000)
    boundary_owners: list[tuple[str, str]]  # the two constellations each edge separates
    star_names: dict[int, str]


def _hms(s: str) -> float:
    h, m, sec = (float(x) for x in s.split(":"))
    return 15.0 * (h + m / 60 + sec / 3600)


def _dms(s: str) -> float:
    sign = -1 if s.startswith("-") else 1
    d, m, sec = (float(x) for x in s.lstrip("+-").split(":"))
    return sign * (d + m / 60 + sec / 3600)


@lru_cache(maxsize=1)
def load_skyculture() -> SkyCulture:
    raw = json.loads(STELLARIUM_JSON.read_text(encoding="utf-8"))
    cons = []
    for c in raw["constellations"]:
        abbr = c["id"].split()[-1]
        cn = c.get("common_name", {})
        cons.append(
            Constellation(
                abbr=abbr,
                name=cn.get("native", abbr),
                english=cn.get("english", ""),
                lines=[[int(h) for h in seq if isinstance(h, (int, float))] for seq in c.get("lines", [])],
            )
        )

    # IAU boundaries are given in B1875 coordinates; densify along parallels in
    # that frame, then precess to J2000.
    p = precession_matrix_from_j2000(B1875_JD).T  # B1875 -> J2000
    edges, owners = [], []
    for e in raw.get("edges", []):
        parts = e.split()
        ra1, de1, ra2, de2 = _hms(parts[2]), _dms(parts[3]), _hms(parts[4]), _dms(parts[5])
        if parts[1].startswith("P"):  # along a parallel: interpolate RA
            d = (ra2 - ra1 + 180) % 360 - 180
            n = max(2, int(abs(d) / 0.5))
            ra = ra1 + np.linspace(0, d, n)
            de = np.full(n, de1)
        else:  # along a meridian
            n = max(2, int(abs(de2 - de1) / 0.5))
            ra = np.full(n, ra1)
            de = np.linspace(de1, de2, n)
        v = radec_to_xyz(ra, de) @ p.T
        r, d2 = xyz_to_radec(v)
        edges.append(np.stack([r, d2], axis=-1))
        owners.append((parts[6].upper()[:3], parts[7].upper()[:3]) if len(parts) >= 8 else ("", ""))

    names = {}
    for k, v in raw.get("common_names", {}).items():
        if k.startswith("HIP ") and v:
            names[int(k.split()[1])] = v[0].get("english") or v[0].get("native")
    return SkyCulture(cons, edges, owners, names)


def constellation_segments(stars: pd.DataFrame, culture: SkyCulture | None = None):
    """Return {abbr: [(hip1, hip2), ...]} for stick figures whose stars are in the catalog."""
    culture = culture or load_skyculture()
    known = set(stars["hip"].dropna().astype(int))
    out = {}
    for c in culture.constellations:
        segs = []
        for seq in c.lines:
            for a, b in zip(seq[:-1], seq[1:]):
                if a in known and b in known:
                    segs.append((a, b))
        out[c.abbr] = segs
    return out


def hip_index(stars: pd.DataFrame) -> pd.DataFrame:
    s = stars.dropna(subset=["hip"]).copy()
    s["hip"] = s["hip"].astype(int)
    return s.drop_duplicates("hip").set_index("hip", drop=False)
