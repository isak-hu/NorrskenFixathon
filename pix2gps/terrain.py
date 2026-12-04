"""Terrain (EU-DEM 25 m via OpenTopoData) on a polar grid around a camera + ray casting and horizon correction."""
import json, os, time, numpy as np, requests
from scipy.interpolate import RegularGridInterpolator
from matplotlib.path import Path
from .geo import DATA, HDR, en_to_ll, bearing_to_en, osm_polys

class PolarDEM:
    def __init__(self, cam_id, lat0, lon0, b0=20, b1=160, db=5, dmax=500, dd=10):
        p = os.path.join(DATA, f"dem_{cam_id}.json")
        bs = np.arange(b0, b1 + 1e-9, db); ds = np.arange(0, dmax + 1e-9, dd)
        if os.path.exists(p): z = np.array(json.load(open(p))["z"])
        else:
            pts = [(b, d) for b in bs for d in ds]; z = []
            for i in range(0, len(pts), 100):
                loc = "|".join("%.6f,%.6f" % en_to_ll(*bearing_to_en(b, d), lat0, lon0) for b, d in pts[i:i + 100])
                r = requests.get("https://api.opentopodata.org/v1/eudem25m", params={"locations": loc}, headers=HDR, timeout=60).json()
                z += [x["elevation"] for x in r["results"]]; time.sleep(1.1)
            z = np.array(z).reshape(len(bs), len(ds)); json.dump(dict(bearings=bs.tolist(), dists=ds.tolist(), z=z.tolist(), source="EU-DEM 25m via api.opentopodata.org"), open(p, "w"))
        self.bs, self.ds, self.z = bs, ds, z; self.f = RegularGridInterpolator((bs, ds), z, bounds_error=False, fill_value=None)
        self.z0 = float(np.mean(z[:, 0])); self.lat0, self.lon0 = lat0, lon0
    def ground(self, b, d): return float(self.f([[b, d]])[0])

    def cast(self, bearing, elev_rad, h_mount, dmax=600):
        """first intersection of a ray (bearing, elevation) from eye = z0 + h with terrain -> horizontal distance or inf"""
        eye = self.z0 + h_mount; prev = 0.0
        for d in np.arange(0.5, dmax, 0.5):
            if eye + d * np.tan(elev_rad) <= self.ground(bearing, d):
                return d
        return np.inf

    def forest_edge_dist(self, bearing, dmin=50, dmax=800):
        """distance along bearing to the first OSM forest/wood polygon (beyond dmin)."""
        P = [p for p in osm_polys(self.lat0, self.lon0) if p["kind"] in ("forest", "wood")]
        for d in np.arange(dmin, dmax, 5):
            e, n = bearing_to_en(bearing, d)
            if any(Path(p["xy"]).contains_point((e, n)) for p in P): return float(d)
        return np.nan

    def edge_elevation(self, bearing, h_mount):
        """elevation angle (rad) of the field/forest boundary as seen from the camera eye."""
        D = self.forest_edge_dist(bearing)
        if not np.isfinite(D): return 0.0, D
        return float(np.arctan2(self.ground(bearing, min(D, self.ds[-1])) - (self.z0 + h_mount), D)), D
