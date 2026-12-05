"""Map reference from Lantmäteriet orthophoto (Min karta WMS): true distance from camera 068 to the tree line."""
import os, json, numpy as np, cv2, requests
from pyproj import Transformer
from .geo import DATA

LM_URL = "https://minkarta.lantmateriet.se/map/ortofoto"
LM_LAYERS = "Ortofoto_0.5,Ortofoto_0.4,Ortofoto_0.25,Ortofoto_0.16"
HDR = {"User-Agent": "pixel2gps-fixathon/0.1", "Referer": "https://minkarta.lantmateriet.se/"}
TO_TM = Transformer.from_crs(4326, 3006, always_xy=True); TO_LL = Transformer.from_crs(3006, 4326, always_xy=True)

def ortho(cam_id, lat, lon, west=40, east=460, south=230, north=230, res=0.25):
    """Lantmäteriet orthophoto around the camera (SWEREF 99 TM). Cached in data/lm/."""
    d = os.path.join(DATA, "lm"); os.makedirs(d, exist_ok=True)
    pj, pm = os.path.join(d, f"orto_{cam_id[-3:]}.jpg"), os.path.join(d, f"orto_{cam_id[-3:]}.json")
    if not os.path.exists(pj):
        E0, N0 = TO_TM.transform(lon, lat); x0, x1, y0, y1 = E0 - west, E0 + east, N0 - south, N0 + north
        p = dict(SERVICE="WMS", VERSION="1.3.0", REQUEST="GetMap", LAYERS=LM_LAYERS, STYLES="", CRS="EPSG:3006",
                 BBOX=f"{y0},{x0},{y1},{x1}", WIDTH=int((x1 - x0) / res), HEIGHT=int((y1 - y0) / res), FORMAT="image/jpeg")
        r = requests.get(LM_URL, params=p, headers=HDR, timeout=120); r.raise_for_status(); open(pj, "wb").write(r.content)
        json.dump(dict(crs="EPSG:3006", bbox=[x0, y0, x1, y1], res=res, cam=[E0, N0], source="Lantmäteriet Ortofoto (Min karta WMS)"), open(pm, "w"), indent=1)
    return cv2.imread(pj), json.load(open(pm))

def grid_convergence(lat, lon):
    """grid bearing of true north in SWEREF 99 TM at (lat, lon), deg (about -2.1 deg at Sättra). grid = true + this."""
    X1, Y1 = TO_TM.transform(lon, lat); X2, Y2 = TO_TM.transform(lon, lat + 0.001)
    return float(np.degrees(np.arctan2(X2 - X1, Y2 - Y1)))

def tree_mask(img):
    """forest/tree pixels: textured (local std of brightness) or dark. Field/pasture is smooth and brighter."""
    V = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 2].astype(np.float32)
    Vb = cv2.blur(V, (9, 9)); sd = np.sqrt(np.maximum(cv2.blur(V * V, (9, 9)) - Vb ** 2, 0))
    m = ((sd > 6.0) | (Vb < 76)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))       # drop isolated speckle (tractor tracks)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)

def treeline(cam_id, lat, lon, b0=30, b1=150, db=0.5, dmin=40, dmax=440, persist_m=8.0, depth_m=30.0, depth_frac=0.6):
    """For each bearing, march from the camera over the orthophoto to the first stretch of >= persist_m metres of trees.
    -> list of dict(bearing, dist_m, E, N (local metres from camera), lat, lon)"""
    img, m = ortho(cam_id, lat, lon); x0, y0, x1, y1 = m["bbox"]; res = m["res"]; E0, N0 = m["cam"]
    T = tree_mask(img); H, W = T.shape; need = int(persist_m / 0.5); out = []; gc = grid_convergence(lat, lon)
    for b in np.arange(b0, b1 + 1e-9, db):          # b = true (compass) bearing; march along the grid direction b + gc
        s, c = np.sin(np.radians(b + gc)), np.cos(np.radians(b + gc)); run = 0
        st, ct = np.sin(np.radians(b)), np.cos(np.radians(b))
        for d in np.arange(dmin, dmax, 0.5):
            u, v = (E0 + d * s - x0) / res, (y1 - (N0 + d * c)) / res
            if not (0 <= u < W and 0 <= v < H): break
            run = run + 1 if T[int(v), int(u)] else 0
            if run >= need:
                D = d - persist_m + 0.5
                # real forest edge: mostly trees for depth_m beyond the edge (rejects bushes, hedges, road verges)
                beh = [T[int(vv), int(uu)] for dd in np.arange(D, D + depth_m, 0.5)
                       for uu, vv in [((E0 + dd * s - x0) / res, (y1 - (N0 + dd * c)) / res)] if 0 <= uu < W and 0 <= vv < H]
                if len(beh) < depth_m and np.mean(beh) < depth_frac: run = 0; continue
                if np.mean(beh) < depth_frac: run = 0; continue
                lo, la = TO_LL.transform(E0 + D * s, N0 + D * c)
                out.append(dict(bearing=float(b), dist_m=float(D), E=float(D * st), N=float(D * ct), lat=la, lon=lo)); break
    # despike: a single ray slipping into a gap in the forest edge -> replace by the running median of its neighbours
    Ds = np.array([o["dist_m"] for o in out])
    for i, o in enumerate(out):
        med = float(np.median(Ds[max(0, i - 3):i + 4]))
        if abs(o["dist_m"] - med) > 8.0:
            b = np.radians(o["bearing"]); E, N = med * np.sin(b), med * np.cos(b)
            X, Y = TO_TM.transform(lon, lat); gcr = np.radians(gc); Xg, Yg = X + med * np.sin(b + gcr), Y + med * np.cos(b + gcr)
            lo_, la_ = TO_LL.transform(Xg, Yg); o.update(dist_m=med, E=float(E), N=float(N), lat=la_, lon=lo_, despiked=True)
    return out
