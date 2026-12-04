"""Local metric frame (East, North, metres) around a camera + OSM / satellite-tile helpers."""
import numpy as np, json, os, math, io, requests
R_EARTH = 6378137.0
HDR = {"User-Agent": "pixel2gps-fixathon/0.1"}
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

def ll_to_en(lat, lon, lat0, lon0):
    e = np.radians(np.asarray(lon) - lon0) * R_EARTH * math.cos(math.radians(lat0))
    n = np.radians(np.asarray(lat) - lat0) * R_EARTH
    return e, n

def en_to_ll(e, n, lat0, lon0):
    return lat0 + np.degrees(np.asarray(n) / R_EARTH), lon0 + np.degrees(np.asarray(e) / (R_EARTH * math.cos(math.radians(lat0))))

def bearing_to_en(bearing_deg, dist):
    b = np.radians(bearing_deg); return dist * np.sin(b), dist * np.cos(b)

def load_osm():
    return json.load(open(os.path.join(DATA, "osm_sattra.json")))["elements"]

def osm_polys(lat0, lon0):
    """-> list of dict(kind, tags, xy[N,2] in local metres) for ways and relation outer rings."""
    out = []
    for el in load_osm():
        t = el.get("tags", {})
        kind = "building" if "building" in t else t.get("landuse") or t.get("natural") or ("road:" + t["highway"] if "highway" in t else None)
        if not kind: continue
        rings = []
        if el["type"] == "way" and "geometry" in el: rings.append(el["geometry"])
        elif el["type"] == "relation":
            for m in el.get("members", []):
                if m.get("role") == "outer" and "geometry" in m: rings.append(m["geometry"])
        for g in rings:
            lat = [p["lat"] for p in g]; lon = [p["lon"] for p in g]
            e, n = ll_to_en(lat, lon, lat0, lon0)
            out.append(dict(kind=kind, tags=t, xy=np.c_[e, n]))
    return out

def _tile_xy(lat, lon, z):
    n = 2 ** z; x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y

def satellite_mosaic(lat0, lon0, half_m=300, z=18):
    """Esri World Imagery tiles (cached on disk). Returns (img RGB, extent [e0,e1,n0,n1] in local metres)."""
    import cv2
    cache = os.path.join(DATA, "tiles"); os.makedirs(cache, exist_ok=True)
    lat_lo, lon_lo = en_to_ll(-half_m, -half_m, lat0, lon0); lat_hi, lon_hi = en_to_ll(half_m, half_m, lat0, lon0)
    xa, ya = _tile_xy(lat_hi, lon_lo, z); xb, yb = _tile_xy(lat_lo, lon_hi, z)
    xs = range(int(xa), int(xb) + 1); ys = range(int(ya), int(yb) + 1)
    rows = []
    for y in ys:
        row = []
        for x in xs:
            p = os.path.join(cache, f"{z}_{x}_{y}.jpg")
            if not os.path.exists(p):
                r = requests.get(f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", headers=HDR, timeout=30)
                r.raise_for_status(); open(p, "wb").write(r.content)
            row.append(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
        rows.append(np.hstack(row))
    img = np.vstack(rows)
    # extent of the mosaic in lat/lon -> local metres
    def tile_ll(x, y):
        n = 2 ** z; lon = x / n * 360 - 180; lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n)))); return lat, lon
    la_t, lo_l = tile_ll(xs[0], ys[0]); la_b, lo_r = tile_ll(xs[-1] + 1, ys[-1] + 1)
    el, nt = ll_to_en(la_t, lo_l, lat0, lon0); er, nb = ll_to_en(la_b, lo_r, lat0, lon0)
    return img, [float(el), float(er), float(nb), float(nt)]
