# Astronomy Charts

Star charts, 3D star maps and data posters rendered from open astronomical catalogues.
Every picture is built from data, and anything illustrative is labelled as such on the image.

![Northern sky](output_images/sky_north.png)

## Quick start

```sh
make setup     # installs uv + git-lfs, creates .venv, fetches the catalogues
make images    # renders everything into output_images/ (~1 minute)
```

`make setup` works on **macOS** (Homebrew, or the official uv installer if there's no brew),
**Ubuntu/Debian** (apt + the uv installer) and **CachyOS/Arch** (pacman). Run `make doctor`
to see what was detected and `make help` for every target.

## The pictures

| Target | Output | What it shows |
|---|---|---|
| `make polar` | `sky_north.png`, `sky_south.png` | Hemisphere charts to mag 6.5: stars in their true colours, IAU boundaries, stick figures, Messier objects, ecliptic, galactic equator, and a Milky Way glow traced from catalogue data |
| `make polar-3d` | `globe_*.png`, `globe_rotating.gif`, `celestial_sphere.html` | **3D option**: the celestial sphere as a lit glass globe with the far side ghosted, a rotating animation, and an interactive globe you can drag around |
| `make allsky` | `allsky_equatorial.png` | The entire sky in one Mollweide equal-area map |
| `make galactic` | `allsky_galactic.png` | The same sky with the Milky Way along the equator, with landmarks (galactic centre, Magellanic Clouds, Cygnus Rift…) |
| `make hr` | `hr_diagram.png` | Hertzsprung–Russell diagram of ~108k stars; each pixel glows in the colour of its stars |
| `make galaxies` | `galaxies_zone_of_avoidance.png` | 222k galaxies: the dark *zone of avoidance* where our galaxy's dust hides the universe, plus the supergalactic plane and big clusters |
| `make messier` | `messier_catalogue.png` | A collector's poster with one card per Messier object |
| `make time-machine` | `constellations_through_time.png` | The Big Dipper, Orion, Crux, Cassiopeia and Leo deforming over ±100 000 years of real 3D stellar motion |
| `make constellations` | `constellations_88.png` | All 88 constellations, each in its official boundary |
| `make neighborhood` | `neighborhood_20pc.png/.gif/.html` | **3D** map of all ~1 900 stars within 20 pc, in galactic coordinates, with stalks to the galactic plane |

Options (on any target): `FORMAT=png|svg|pdf|jpg`, `DPI=200`, `FRAMES=72` (GIF length), `OUT=output_images`.
For example, `make hr FORMAT=svg` or `make images DPI=300`.

You can also call the CLI directly:

```sh
uv run astrocharts --help
uv run astrocharts polar --3d --dpi 300
```

## How it's made

- **Star colour** comes from each star's B−V index, converted to temperature (Ballesteros 2012) and then to a blackbody colour.
- **The Milky Way glow** is computed, not painted. It combines the density of faint stars (mag 6–9) with the density of open clusters, nebulae and planetary nebulae, which cluster 30–90× more strongly toward the galactic plane. It's binned on an equal-area grid and sampled per pixel through each projection's inverse. The Magellanic Clouds show up on their own.
- **Constellation boundaries** are the official IAU edges in B1875 coordinates, precessed to J2000 (IAU 1976 precession).
- **The time machine** moves each star along its full space velocity (proper motion + radial velocity) and rescales its brightness with its changing distance.
- **Messier cards**: galaxy shapes come from catalogue sizes and position angles, and bright stars are real HYG stars. Nebula textures, globular clusters and faint open-cluster members are illustrative.

## Project layout

```
astrocharts/
  data.py        catalogue loading, coordinate transforms, precession, star colours
  geometry.py    stereographic / orthographic / Mollweide projections
  sky.py         shared sky geometry and the Milky Way texture
  style.py       palette, glowing-star renderer, backgrounds, titles
  cli.py         `astrocharts <chart>` entry point
  charts/        one module per picture
Makefile         setup + image targets
```

## Data sources

- **HYG Database v4** ([astronexus/hyg](https://codeberg.org/astronexus/hyg)), git submodule at `data/hyg`, CC BY-SA 4.0. Uses `hyg_v4x.csv.gz` (stars) and `misc/dso.csv.gz` (deep-sky objects), both stored in Git LFS; `make data` pulls only those.
- **Stellarium sky cultures** (`data/stellarium_data/modern_iau`): constellation figures, IAU boundaries and star names.
