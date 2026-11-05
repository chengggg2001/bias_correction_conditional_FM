#!/usr/bin/env python3
"""Download the two required Natural Earth layers on a login node, or verify the cache."""
from __future__ import annotations

import argparse
from pathlib import Path

LAYERS = (("physical", "coastline"), ("cultural", "admin_0_boundary_lines_land"))


def check_cache(data_dir):
    for category, name in LAYERS:
        base = Path(data_dir) / "shapefiles/natural_earth" / category / f"ne_10m_{name}"
        for suffix in (".shp", ".shx", ".dbf"):
            path = base.with_suffix(suffix)
            if not path.is_file():
                raise FileNotFoundError(f"Missing map cache {path}; run prepare_map_data.py on the login node first")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path,
                        default=Path(__file__).resolve().parents[1] / ".cache/cartopy")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    data_dir = args.data_dir.expanduser().resolve()
    if not args.check_only:
        import cartopy
        from cartopy.io import shapereader
        data_dir.mkdir(parents=True, exist_ok=True)
        cartopy.config["data_dir"] = data_dir
        cartopy.config["pre_existing_data_dir"] = data_dir
        for category, name in LAYERS:
            print("Ready:", shapereader.natural_earth(resolution="10m", category=category, name=name), flush=True)
    check_cache(data_dir)
    print("Cartopy data directory:", data_dir, flush=True)


if __name__ == "__main__":
    main()
