"""Run localisation, tracking and causal forecasts. --skip-maps avoids tile downloads."""
import argparse, json, sys, csv, numpy as np, cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.path import Path
from pix2gps.pipeline import *; from pix2gps.geo import *
from pix2gps.predict import predict_detections
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--skip-maps", action="store_true", help="Write all data outputs without satellite map rendering")
args = parser.parse_args()
os.makedirs("out", exist_ok=True)
det, calib, lenses, cams = build(); tracks = track(det)
mot = {k: motion(t) for k, t in tracks.items()}
for d in det: d["is_animal"] = d["p_notanimal"] < 0.5 and d["score"] > 0.5
predictions = predict_detections(det, cams)
with open("out/predictions.json", "w", encoding="utf-8") as f:
    json.dump(predictions, f, allow_nan=False, separators=(",", ":"))
print("Forecast status:", predictions["status_counts"])

# ---------- tables ----------
cols = ["clip", "cam", "track", "frame", "t", "score", "species", "species_conf", "label", "H", "R_ground", "R_ground_global", "R_map", "D_treeline", "H_map", "R_size", "w_ground", "R", "bearing", "E", "N", "lat", "lon", "sig_rad", "sig_tan", "is_animal"]
with open("out/positions.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n"); w.writerow(cols)
    for d in det: w.writerow([round(d[c], 7) if isinstance(d[c], float) else d[c] for c in cols])
feats = []
for d in det:
    feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[d["lon"], d["lat"]]),
                      properties={k: d[k] for k in ("clip", "cam", "track", "t", "species", "R", "bearing", "sig_rad", "sig_tan", "is_animal")}))
for k, m in mot.items():
    if m and m["significant"]:
        t = tracks[k]; c = cams[t[0]["cam"]]
        ll = [en_to_ll(d["E"], d["N"], c["camera_lat"], c["camera_lon"]) for d in t]
        feats.append(dict(type="Feature", geometry=dict(type="LineString", coordinates=[[lo, la] for la, lo in ll]),
                          properties=dict(track=k, speed_mps=m["speed"], heading_deg=m["heading"], heading_sd=m["heading_sd"])))
json.dump(dict(type="FeatureCollection", features=feats), open("out/positions.geojson", "w"))
summary = dict(calibration={c: dict(heading_deg=cams[c]["heading_deg"], heading_sd_deg=cams[c]["heading_sd_deg"], heading_source=cams[c]["heading_source"],
                                    installer_heading_deg=cams[c]["camera_heading_deg"], pitch_deg=f["pitch"], pitch_sd=f["boot_pitch_sd"], height_m=f["h"], height_sd=f["boot_h_sd"], roll_deg=f["roll"], n=f["n_used"],
                                    pitch_source=f.get("pose_source", "horizon (field edge)") if c == "000068" else "animal self-calibration") for c, f in calib.items()},
               tracks={k: m for k, m in mot.items() if m},
               prediction=dict(model=predictions["model"], horizons_s=predictions["horizons_s"], status_counts=predictions["status_counts"]))
json.dump(summary, open("out/summary.json", "w"), indent=1, default=float)

# ---------- plausibility vs OSM land use ----------
cam_ll = {k: (v["camera_lat"], v["camera_lon"]) for k, v in cams.items()}
print("\nPlausibility (OSM):")
for cam in CAM_ORDER:
    la0, lo0 = cam_ll[cam]; P = osm_polys(la0, lo0)
    D = [d for d in det if d["cam"] == cam and d["is_animal"]]
    def inside(kinds):
        return np.mean([any(p["kind"] in kinds and Path(p["xy"]).contains_point((d["E"], d["N"])) for p in P) for d in D])
    print(f"  {cam}: in building {100*inside({'building'}):.0f}%  | in OSM forest {100*inside({'forest','wood'}):.0f}%  | in farmland/grass {100*inside({'farmland','meadow','grass'}):.0f}%  (n={len(D)})")

# ---------- maps ----------
if args.skip_maps:
    print("wrote out/positions.csv, out/positions.geojson, out/summary.json, out/predictions.json")
    sys.exit(0)
colors = plt.cm.tab10.colors
for cam, half in (("000013", 45), ("000067", 45), ("000068", 120)):
    la0, lo0 = cam_ll[cam]; img, ext = satellite_mosaic(la0, lo0, half_m=half + 60, z=18)
    fig, ax = plt.subplots(figsize=(9, 9)); ax.imshow(img, extent=ext)
    for p in osm_polys(la0, lo0):
        if p["kind"] == "building": ax.plot(p["xy"][:, 0], p["xy"][:, 1], c="yellow", lw=1)
        elif p["kind"] in ("forest", "wood"): ax.plot(p["xy"][:, 0], p["xy"][:, 1], c="lime", lw=1, ls="--")
        elif p["kind"] in ("farmland", "meadow", "grass"): ax.plot(p["xy"][:, 0], p["xy"][:, 1], c="orange", lw=1, ls="--")
    yaw = cams[cam]["heading_deg"]
    for dd in (-55, 55):
        dx, dy = bearing_to_en(yaw + dd, half * 1.5); ax.plot([0, dx], [0, dy], c="cyan", lw=1.2)
    ax.plot(0, 0, "r*", ms=18, mec="k"); ax.annotate(f"camera {cam[-3:]}  heading {yaw}°", (2, 2), color="w", fontsize=10, weight="bold")
    clips = sorted({d["clip"] for d in det if d["cam"] == cam})
    for ci, clip in enumerate(clips):
        D = [d for d in det if d["clip"] == clip and d["is_animal"]]; col = colors[ci % 10]
        for d in D:
            ang = 90 - d["bearing"]
            ax.add_patch(Ellipse((d["E"], d["N"]), 2 * d["sig_rad"], 2 * d["sig_tan"], angle=ang, fc=col, ec="none", alpha=0.035))
        ax.scatter([d["E"] for d in D], [d["N"] for d in D], s=12, color=col, edgecolor="k", lw=0.3, label=clip, zorder=3)
    for k, m in mot.items():
        t = tracks[k]
        if m and m["significant"] and t[0]["cam"] == cam:
            e0 = np.median([d["E"] for d in t]); n0 = np.median([d["N"] for d in t]); L = max(3, m["speed"] * 10)
            dx, dy = bearing_to_en(m["heading"], L)
            ax.annotate("", (e0 + dx, n0 + dy), (e0, n0), arrowprops=dict(arrowstyle="-|>", color="w", lw=2.2), zorder=4)
            ax.text(e0 + dx, n0 + dy, f"{m['heading']:.0f}° {m['speed']:.1f} m/s", color="w", fontsize=8)
    ax.set_xlim(-half, half); ax.set_ylim(-half, half) if cam != "000068" else ax.set_ylim(-half / 2 - 20, half / 2 + 20)
    if cam != "000068": ax.set_ylim(-half * 1.1, half * 0.5)
    else: ax.set_xlim(-20, half); ax.set_ylim(-half / 2, half / 2)
    ax.set_xlabel("East (m from camera)"); ax.set_ylabel("North (m)"); ax.legend(fontsize=7, loc="lower left", title="clip")
    f = calib[cam]
    ax.set_title(f"Camera {cam[-3:]}: est. height {f['h']:.2f} m, pitch {f['pitch']:.1f}°  (shaded = 1σ uncertainty)", fontsize=10)
    fig.savefig(f"out/map_{cam}.png", dpi=110, bbox_inches="tight"); plt.close(fig)
print("wrote out/positions.csv, out/positions.geojson, out/summary.json, out/predictions.json, out/map_*.png")
