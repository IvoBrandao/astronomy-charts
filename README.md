# Astronomy Charts

This project generates high-quality, full-sky star charts in SVG format using modern astronomical catalogs and open-source tools.

## Features

- Plots the northern and southern celestial hemispheres with accurate star positions and constellation lines.
- Colors stars by spectral type and annotates the brightest stars and constellations.
- Output images are suitable for print or digital use.

## Data Sources

- **HYG Star Database** ([HYG v4.1](https://github.com/astronexus/HYG-Database)):

- Located in `hyg/data/hyg/CURRENT/hyg_v41.csv.gz`
- Licensed under [CC BY-SA 4.0](http://creativecommons.org/licenses/by-sa/4.0/)
- See `hyg/README.md` and `hyg/data/hyg/README.md` for details.

- **Stellarium Constellation Data**:
- Modern constellation line data from Stellarium, found in `stellarium_data/modern_st/index.json` and `stellarium_data/modern_iau/index.json`.
- Used to accurately render constellation boundaries and names.

## Output

The main script (`main.py`) generates the following images in the `output_images/` directory:

- ![Northern Sky](output_images/sky_north.svg)
- ![Southern Sky](output_images/sky_south.svg)

## Requirements

- Python 3.8+
- See `requirements.txt` for required packages.

## Usage

1. Install dependencies:

```sh
pip install -r requirements.txt
```

2. Run the main script:

```sh
python main.py
```

3. Find the generated SVG charts in the `output_images/` folder.

---
