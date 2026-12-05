"""Field camera 068: fit pitch/roll/centre-row from the field-edge curve. Pass 1 assumes edge = true horizon (flat world);
pass 2 uses per-bearing edge elevation from OSM forest edge + EU-DEM terrain."""
import json, numpy as np
from scipy.optimize import least_squares
from pix2gps.lens import Fisheye; from pix2gps.solver import cam_to_world, elev, azim; from pix2gps.terrain import PolarDEM
from pix2gps.landmarks import calibrated_heading
pts = np.load("data/horizon_068_raw.npy"); pts = pts[(pts[:, 0] > 230) & (pts[:, 0] < 1760)]
c = json.load(open("pix2gps/circles.json"))["000068"]; T = PolarDEM("000068", 59.412076, 17.466778); YAW = calibrated_heading("000068", 90)[0]   # landmark-calibrated heading
def fit(delta_deg):
    def f(p):
        L = Fisheye(c["cx"], p[2], c["r"], 110); M = cam_to_world(YAW, p[0], p[1])
        return [np.degrees(elev(M @ L.pix_to_ray(u, v))) - dl for (u, v), dl in zip(pts[:, :2], delta_deg)]
    s = least_squares(f, [15, 0, 600], loss="soft_l1", f_scale=0.3); return s
s1 = fit(np.zeros(len(pts))); out = dict(flat=dict(pitch=s1.x[0], roll=s1.x[1], cy=s1.x[2], rms=float(np.sqrt(np.mean(s1.fun ** 2)))))
h_mount = 1.0
for it in range(2):
    L = Fisheye(c["cx"], s1.x[2], c["r"], 110); M = cam_to_world(YAW, s1.x[0], s1.x[1])
    bear = [azim(M @ L.pix_to_ray(u, v)) for u, v in pts[:, :2]]
    delta = np.array([np.degrees(T.edge_elevation(b, h_mount)[0]) for b in bear])
    s1 = fit(delta)
out["terrain"] = dict(pitch=s1.x[0], roll=s1.x[1], cy=s1.x[2], rms=float(np.sqrt(np.mean(s1.fun ** 2))), edge_elev_deg_range=[float(delta.min()), float(delta.max())], h_mount_assumed_for_delta=h_mount)
out.update(pitch=s1.x[0], roll=s1.x[1], cy=s1.x[2], rms_deg=out["terrain"]["rms"], n_pts=len(pts), yaw_deg=YAW, source="terrain-corrected field edge")
json.dump(out, open("pix2gps/horizon_068.json", "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
