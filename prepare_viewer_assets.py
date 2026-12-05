"""Cache georeferenced satellite basemaps and Leaflet for a network-free demo.

Run once with network access. The resulting viewer assets are reusable by the
browser and video exporter. Images retain Esri World Imagery attribution.
"""
import json
from pathlib import Path

import cv2
import requests

from pix2gps.data import ROOT
from pix2gps.geo import en_to_ll, satellite_mosaic


def main():
    destination = Path("viewer/basemaps")
    destination.mkdir(parents=True, exist_ok=True)
    cameras = json.loads((Path(ROOT) / "cameras.json").read_text())
    basemaps = {}
    for camera in cameras:
        cam = camera["device_serial"][-6:]
        lat, lon = camera["camera_lat"], camera["camera_lon"]
        picture, extent = satellite_mosaic(lat, lon, half_m=250, z=18)
        path = destination / f"{cam}.jpg"
        if not cv2.imwrite(str(path), cv2.cvtColor(picture, cv2.COLOR_RGB2BGR)):
            raise RuntimeError(f"Could not write {path}")
        west, east, south, north = extent
        sw = en_to_ll(west, south, lat, lon)
        ne = en_to_ll(east, north, lat, lon)
        basemaps[cam] = dict(url=path.as_posix(), bounds=[list(sw), list(ne)],
                            extent_m=extent, attribution="Esri World Imagery")
        print(f"Cached satellite basemap for {cam}", flush=True)
    Path("viewer/basemaps.json").write_text(json.dumps(basemaps, indent=2), encoding="utf-8")
    vendor = Path("viewer/vendor")
    vendor.mkdir(exist_ok=True)
    for filename in ("leaflet.js", "leaflet.css", "LICENSE"):
        prefix = "" if filename == "LICENSE" else "dist/"
        response = requests.get(f"https://unpkg.com/leaflet@1.9.4/{prefix}{filename}", timeout=30)
        response.raise_for_status()
        (vendor / filename).write_bytes(response.content)
    print("Cached Leaflet 1.9.4 and licence", flush=True)


if __name__ == "__main__":
    main()
