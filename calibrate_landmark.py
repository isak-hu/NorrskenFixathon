"""Field camera 068: map reference from Lantmäteriet orthophoto.
1. Extract the tree line (field/forest edge) from the orthophoto -> true distance per bearing.
2. Fit camera pitch/roll so the map tree line (with EU-DEM terrain) projects onto the observed field edge in the video.
3. Check whether the tree line can also fix the heading (yaw scan).
Writes data/lm/treeline_068.json and pix2gps/landmark_068.json."""
import json, os, numpy as np
from scipy.optimize import least_squares
from pix2gps.landmarks import calibrated_heading
from pix2gps.lens import Fisheye
from pix2gps.solver import cam_to_world
from pix2gps.terrain import PolarDEM

CAM, LAT, LON = "000068", 59.412076, 17.466778
# Heading from the building landmarks (calibrate_landmarks.py, 86.0 +/- 3.3 deg); installer value 90 if not applied.
YAW = calibrated_heading(CAM, 90)[0]
MAX_BEARING = 127.5      # beyond the field's SE corner the ray meets the road verge, not forest (manual cut, seen on the map)
H_MOUNT = 1.70           # from the animal self-calibration (out/summary.json); only weakly affects this fit
c = json.load(open("pix2gps/circles.json"))[CAM]; hz = json.load(open("pix2gps/horizon_068.json"))
L = Fisheye(c["cx"], hz["cy"], c["r"], 110.0); T = PolarDEM(CAM, LAT, LON)
TREELINE = "data/lm/treeline_068.json"
if os.path.exists(TREELINE):   # reuse the extracted tree line (no orthophoto download, no pyproj needed)
    tl = [t for t in json.load(open(TREELINE))["points"] if t["bearing"] <= MAX_BEARING]
else:
    from pix2gps.landmark import treeline   # needs pyproj + network access to the Lantmäteriet orthophoto
    tl = [t for t in treeline(CAM, LAT, LON) if t["bearing"] <= MAX_BEARING]
for t in tl: t["z_rel"] = T.ground(t["bearing"], min(t["dist_m"], 495)) - T.z0      # terrain height at the edge vs camera ground
Wp = np.array([[t["E"], t["N"], t["z_rel"]] for t in tl])
obs = np.load("data/horizon_068_raw.npy"); obs = obs[(obs[:, 0] >= 300) & (obs[:, 0] <= 1500)]

def project(yaw, pitch, roll, h=H_MOUNT):
    M = cam_to_world(yaw, pitch, roll); d = (M.T @ (Wp - [0, 0, h]).T).T; d /= np.linalg.norm(d, axis=1, keepdims=True)
    return np.c_[L.ray_to_pix(d)]
def resid(yaw, pitch, roll, h=H_MOUNT):
    P = project(yaw, pitch, roll, h); o = np.argsort(P[:, 0]); return np.interp(obs[:, 0], P[o, 0], P[o, 1]) - obs[:, 1]

before = resid(YAW, hz["pitch"], hz["roll"])
s = least_squares(lambda p: resid(YAW, p[0], p[1]), [hz["pitch"], hz["roll"]], loss="soft_l1", f_scale=3)
after = resid(YAW, *s.x)
scan = []
for dy in (-10, -6, -3, 0, 3, 6, 10):
    q = least_squares(lambda p: resid(YAW + dy, p[0], p[1]), s.x, loss="soft_l1", f_scale=3)
    scan.append(dict(yaw_offset=dy, rms_px=float(np.sqrt(np.mean(resid(YAW + dy, *q.x) ** 2)))))
hsens = {h: float(np.median(resid(YAW, *s.x, h=h))) for h in (1.2, 1.7, 2.2)}
P = project(YAW, *s.x)
for t, (u, v) in zip(tl, P): t["u"], t["v"] = float(u), float(v)
json.dump(dict(source="Lantmäteriet Ortofoto (minkarta.lantmateriet.se/map/ortofoto), EU-DEM terrain", max_bearing=MAX_BEARING, points=tl),
          open("data/lm/treeline_068.json", "w"), indent=1)
out = dict(pitch=float(s.x[0]), roll=float(s.x[1]), cy=hz["cy"], yaw=YAW, h_mount_assumed=H_MOUNT,
           residual_before_px=dict(median=float(np.median(before)), rms=float(np.sqrt(np.mean(before ** 2)))),
           residual_after_px=dict(median=float(np.median(after)), rms=float(np.sqrt(np.mean(after ** 2)))),
           yaw_scan=scan, median_residual_px_vs_h_mount=hsens,
           treeline_dist_m=dict(min=min(t["dist_m"] for t in tl), max=max(t["dist_m"] for t in tl), at_heading=float(np.interp(YAW, [t["bearing"] for t in tl], [t["dist_m"] for t in tl]))))
json.dump(out, open("pix2gps/landmark_068.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items()}, indent=1))
