"""Command-line entry point: `astrocharts <chart> [--3d] [--format png] ...`."""

from __future__ import annotations

import argparse
import importlib
import time
from pathlib import Path

from .style import Output, setup_matplotlib

# chart name -> (module, kwargs)
CHARTS = {
    "polar": ("polar", {}),
    "allsky": ("allsky", {"galactic": False}),
    "galactic": ("allsky", {"galactic": True}),
    "hr": ("hr", {}),
    "galaxies": ("deepsky", {"kind": "galaxies"}),
    "messier": ("deepsky", {"kind": "messier"}),
    "time-machine": ("time_machine", {}),
    "constellations": ("constellation_grid", {}),
    "neighborhood": ("neighborhood", {}),
}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="astrocharts", description=__doc__)
    ap.add_argument("chart", choices=[*CHARTS, "all"], help="which picture to render")
    ap.add_argument("--3d", dest="three_d", action="store_true",
                    help="also render 3D versions (globe renders, rotating GIF, interactive HTML)")
    ap.add_argument("--out", default="output_images", type=Path)
    ap.add_argument("--format", default="png", choices=["png", "svg", "pdf", "jpg"])
    ap.add_argument("--dpi", default=200, type=int)
    ap.add_argument("--frames", default=72, type=int, help="frames per rotating GIF")
    a = ap.parse_args(argv)

    setup_matplotlib()
    out = Output(a.out, a.format, a.dpi, a.frames)
    names = list(CHARTS) if a.chart == "all" else [a.chart]
    for name in names:
        mod, kw = CHARTS[name]
        t = time.time()
        print(f"▸ {name} …", flush=True)
        render = importlib.import_module(f"astrocharts.charts.{mod}").render
        three_d = a.three_d or (a.chart == "all" and name == "polar") or name == "neighborhood"
        for p in render(out, three_d=three_d, **kw):
            print(f"   ✔ {p}")
        print(f"   ({time.time() - t:.1f}s)")


if __name__ == "__main__":
    main()
