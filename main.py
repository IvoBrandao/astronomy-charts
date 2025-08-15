import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from matplotlib.collections import LineCollection
from tqdm import tqdm
import glob
import re

# ----------------------------
# Configuration / Toggles
# ----------------------------
SHOW_STAR_NAMES = True           # Show star name labels (if stars are enabled)
SHOW_CONST_NAMES = True          # Show constellation name labels (if constellations are enabled)

# Disable entire star plotting (scatter + labels)
DISABLE_STARS = False

# Disable entire constellation plotting (lines + labels)
DISABLE_CONSTELLATIONS = True

# File paths
HYG_CSV_PATH = "data/hyg/data/hyg/CURRENT/hyg_v42.csv.gz"  # Placeholder, will be updated
STELLARIUM_JSON_PATH = "data/stellarium_data/modern_st/index.json"
# STELLARIUM_JSON_PATH = "data/stellarium_data/modern_iau/index.json"

# Find the latest HYG CSV file in the CURRENT directory (by version number in filename)
def get_latest_hyg_csv():
    base_dir = os.path.join("data", "hyg", "data", "hyg", "CURRENT")
    pattern = os.path.join(base_dir, "hyg_v*.csv.gz")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No HYG CSV files found in {base_dir}")
    # Sort by version number (e.g., v41, v42)
    def version_key(f):
        m = re.search(r"hyg_v(\d+)\.csv\.gz", f)
        return int(m.group(1)) if m else 0
    files.sort(key=version_key, reverse=True)
    return files[0]

HYG_CSV_PATH = get_latest_hyg_csv()

# Constellations to exclude entirely (3-letter IAU codes). Set to [] to include all.
EXCLUDE_CONSTELLATIONS = []

# Stars to exclude (list of Hipparcos IDs). Set to [] to include all.
EXCLUDE_STARS = []

# 2) Color configuration for non-star elements
COLORS = {
    "background"    : "#000000",  # Canvas background
    "grid"          : "#444444",  # Gridline color
    "line"          : "#FFD27F",  # Constellation line color
    "star_label"    : "#FFFFFF",  # Bright star label color
    "const_label"   : "#FFFF00"   # Constellation label color
}

# 3) Figure size and resolution
FIG_SIZE = (8, 8)   # (width_in_inches, height_in_inches)
DPI = 400           # Dots per inch for output SVG

# 4) Output folder for generated images
OUTPUT_DIR = "output_images"


# 5) Plotting parameters
PLOT_PARAMS = {
    "const_line_width"      : 0.2,  # Constellation line thickness
    "const_label_fontsize"  : 6,    # Constellation label font size
    "const_label_offset_ra" : 2.0,  # Degrees
    "const_label_offset_dec": 2.0,  # Degrees
    "star_label_fontsize"   : 6,    # Star label font size
    "star_label_offset_ra"  : 1.0,  # Degrees
    "star_label_offset_dec" : 1.0,  # Degrees
    "title_pad"             : 20
}

# ----------------------------
# Spectral Type → Color Mapping
# ----------------------------
SPECTRAL_COLORS = {
    "O": "#9bb0ff",   # Blue‐violet
    "B": "#aabfff",   # Blue‐white
    "A": "#cad7ff",   # White
    "F": "#f8f7ff",   # Yellow‐white
    "G": "#fff4ea",   # Yellow
    "K": "#ffd2a1",   # Orange
    "M": "#ffcc6f",   # Red‐orange
}
DEFAULT_STAR_COLOR = "#ffcc6f"

# ----------------------------
# Ensure output directory exists
# ----------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------
# Load HYG Star Catalog & Apply Star Exclusion
# ----------------------------
# Note: Pandas will auto‐decompress the .gz
stars = pd.read_csv(HYG_CSV_PATH, compression='gzip')

# Remove any Hip IDs in EXCLUDE_STARS
if EXCLUDE_STARS:
    stars = stars[~stars['hip'].isin(EXCLUDE_STARS)]

# Compute RA/Dec in degrees
stars['ra_deg'] = stars['ra'] * 15.0
stars['dec_deg'] = stars['dec']
# Build an index for fast Hip look‐ups
stars_index = stars.set_index('hip')

# ----------------------------
# Parse Stellarium JSON & Build Constellation Lines
# ----------------------------
with open(STELLARIUM_JSON_PATH, "r", encoding="utf-8") as f:
    skyculture = json.load(f)

constellation_lines = []           # list of (hip1, hip2)
const_labels_positions = {}        # map con_abbrev → (RA_deg, Dec_deg) of brightest star

for constellation in skyculture.get("constellations", []):
    con_abbrev = constellation.get("abbrev", "")
    if con_abbrev in EXCLUDE_CONSTELLATIONS:
        continue  # skip this constellation entirely

    # We'll find the brightest star for labeling below
    brightest_mag = np.inf
    brightest_coord = None

    # Each entry in "lines" is a polyline: [hip1, hip2, hip3, ...]
    for hip_sequence in constellation.get("lines", []):
        for i in range(len(hip_sequence) - 1):
            hip1 = hip_sequence[i]
            hip2 = hip_sequence[i + 1]
            # Only add the segment if both Hip IDs exist in our filtered stars_index
            if hip1 in stars_index.index and hip2 in stars_index.index:
                constellation_lines.append((hip1, hip2))

        # Also track the single brightest star (for label placement)
        for hip in hip_sequence:
            if hip in stars_index.index:
                mag = stars_index.loc[hip]['mag']
                if mag < brightest_mag:
                    brightest_mag = mag
                    brightest_coord = (
                        stars_index.loc[hip]['ra_deg'],
                        stars_index.loc[hip]['dec_deg']
                    )

    if brightest_coord is not None:
        const_labels_positions[con_abbrev] = brightest_coord

# ----------------------------
# Plotting Function
# ----------------------------
def plot_sky_hemisphere(
    stars_df,
    const_lines,
    const_label_positions,
    center_lat,
    show_star_labels,
    show_const_labels,
    output_path,
    pbar
):
    """
    Plots a full-sky hemisphere (north or south) in stereographic projection and saves as SVG.
    pbar: tqdm progress bar; we update it in six steps per hemisphere.
    """

    # STEP 1: Filter stars by hemisphere (unless DISABLE_STARS)
    if DISABLE_STARS:
        stars_view = pd.DataFrame(columns=stars_df.columns)
    else:
        if center_lat > 0:
            stars_view = stars_df[stars_df['dec_deg'] >= 0].copy()
        else:
            stars_view = stars_df[stars_df['dec_deg'] < 0].copy()
    pbar.update(1)

    # STEP 2: If stars are enabled, map each star's spectral type → color, and gather coords/sizes
    if not DISABLE_STARS and not stars_view.empty:
        def map_spectral_to_color(spect_str):
            if isinstance(spect_str, str) and spect_str:
                sp_class = spect_str.strip()[0].upper()
                return SPECTRAL_COLORS.get(sp_class, DEFAULT_STAR_COLOR)
            return DEFAULT_STAR_COLOR

        star_colors = stars_view['spect'].apply(map_spectral_to_color).values
        lon = stars_view['ra_deg'].values
        lat = stars_view['dec_deg'].values
        mags = stars_view['mag'].values
        marker_size = (np.clip(7.0 - mags, 0, None)) ** 2
    pbar.update(1)

    # STEP 3: Set up figure + plot stars (if enabled)
    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI)
    proj = (
        ccrs.NorthPolarStereo(central_longitude=0)
        if center_lat > 0
        else ccrs.SouthPolarStereo(central_longitude=0)
    )
    ax = fig.add_subplot(1, 1, 1, projection=proj)
    ax.set_facecolor(COLORS["background"])
    ax.gridlines(color=COLORS["grid"], linestyle='dotted', draw_labels=False)

    if not DISABLE_STARS and not stars_view.empty:
        ax.scatter(
            lon, lat,
            transform=ccrs.PlateCarree(),
            s=marker_size,
            c=star_colors,
            alpha=0.7,
            edgecolors='none',
            zorder=2
        )
    pbar.update(1)

    # STEP 4: Draw constellation lines + labels (if enabled)
    if not DISABLE_CONSTELLATIONS:
        segments = []
        for hip1, hip2 in const_lines:
            if hip1 in stars_index.index and hip2 in stars_index.index:
                star1 = stars_index.loc[hip1]
                star2 = stars_index.loc[hip2]
                # Only draw if both are in this hemisphere
                if (center_lat > 0 and star1['dec_deg'] >= 0 and star2['dec_deg'] >= 0) or \
                   (center_lat < 0 and star1['dec_deg'] < 0 and star2['dec_deg'] < 0):
                    x1, y1 = star1['ra_deg'], star1['dec_deg']
                    x2, y2 = star2['ra_deg'], star2['dec_deg']
                    segments.append([(x1, y1), (x2, y2)])
        if segments:
            lc = LineCollection(
                segments,
                colors=COLORS["line"],
                linewidths=PLOT_PARAMS["const_line_width"],
                transform=ccrs.PlateCarree(),
                zorder=1
            )
            ax.add_collection(lc)

        if show_const_labels:
            for con_abbrev, (ra_deg, dec_deg) in const_label_positions.items():
                # Place label only if brightest star in that constellation is in view
                if (center_lat > 0 and dec_deg >= 0) or (center_lat < 0 and dec_deg < 0):
                    ax.text(
                        ra_deg + PLOT_PARAMS["const_label_offset_ra"],
                        dec_deg + PLOT_PARAMS["const_label_offset_dec"],
                        con_abbrev,
                        color=COLORS["const_label"],
                        fontsize=PLOT_PARAMS["const_label_fontsize"],
                        transform=ccrs.PlateCarree(),
                        zorder=3
                    )
    pbar.update(1)

    # STEP 5: Annotate bright star names (if stars and star labels are both enabled)
    if not DISABLE_STARS and show_star_labels and not stars_view.empty:
        bright_named = stars_view[
            (stars_view['proper'].notnull()) &
            (stars_view['proper'] != '') &
            (stars_view['mag'] < 2.0)
        ]
        for _, star in bright_named.iterrows():
            ax.text(
                star['ra_deg'] + PLOT_PARAMS["star_label_offset_ra"],
                star['dec_deg']+ PLOT_PARAMS["star_label_offset_dec"],
                star['proper'],
                color=COLORS["star_label"],
                fontsize=PLOT_PARAMS["star_label_fontsize"],
                transform=ccrs.PlateCarree(),
                zorder=3
            )
    pbar.update(1)

    # STEP 6: Save the figure
    hemisphere = "Northern" if center_lat > 0 else "Southern"
    ax.set_title(
        f"{hemisphere} Sky (Stereographic Projection)",
        color=COLORS["star_label"],
        pad=20
    )
    plt.savefig(output_path, facecolor=COLORS["background"], format='svg', dpi=DPI)
    plt.close(fig)
    pbar.update(1)

# ----------------------------
# Generate Northern and Southern Sky SVGs with granular progress bar
# ----------------------------
hemispheres = [
    ("north", 90),
    ("south", -90)
]

# Each hemisphere has 6 steps → total_steps = 2 * 6 = 12
total_steps = len(hemispheres) * 6
with tqdm(total=total_steps, desc="Generating sky images") as pbar:
    for name, lat in hemispheres:
        output_filename = os.path.join(OUTPUT_DIR, f"sky_{name}.svg")
        plot_sky_hemisphere(
            stars_df=stars.reset_index(),
            const_lines=constellation_lines,
            const_label_positions=const_labels_positions,
            center_lat=lat,
            show_star_labels=SHOW_STAR_NAMES,
            show_const_labels=SHOW_CONST_NAMES,
            output_path=output_filename,
            pbar=pbar
        )
