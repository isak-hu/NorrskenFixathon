"""Field camera 068: compare the map-anchored range (Lantmäteriet tree line) with the size range, per clip,
and show how the map range depends on the camera mounting height (its only remaining unknown)."""
import json, numpy as np
from pix2gps.pipeline import *
import pix2gps.pipeline as PP
det, calib, lenses, cams = build(); f = calib["000068"]; L = lenses["000068"]
TL = TreelineRef(PP.TERRAIN); M = cam_to_world(90, f["pitch"], f["roll"])
D = [d for d in det if d["cam"] == "000068" and d["p_notanimal"] < 0.5 and d["score"] > 0.5 and np.isfinite(d["R_map"])]
print(f"pose: {f['pose_source']}  pitch {f['pitch']:.2f}  roll {f['roll']:.2f}  mount height h {f['h']:.2f} m (from animal sizes)")
print("\nclip      n   R_map med   R_size med   ratio map/size   animal height from map (m)   tree line (m)")
rows = {}
for clip in sorted({d["clip"] for d in D}):
    C = [d for d in D if d["clip"] == clip]; rm = np.array([d["R_map"] for d in C]); rs = np.array([d["R_size"] for d in C])
    hm = np.array([d["H_map"] for d in C]); dt = np.array([d["D_treeline"] for d in C])
    rows[clip] = dict(n=len(C), R_map=float(np.median(rm)), R_size=float(np.median(rs)), ratio=float(np.exp(np.median(np.log(rm / rs)))), H_map=float(np.median(hm)), D_tree=float(np.median(dt)))
    print(f"{clip}  {len(C):3d}   {np.median(rm):6.1f}      {np.median(rs):6.1f}       {rows[clip]['ratio']:.2f}             {np.median(hm):.2f}                     {np.median(dt):.0f}")
lr = np.log([d["R_map"] / d["R_size"] for d in D])
print(f"\nall: map/size ratio median {np.exp(np.median(lr)):.2f}, per-detection spread {100*np.std(lr):.0f}%   prior box height {D[0]['H']:.2f} m")
print("\nsensitivity of R_map to mount height h (the map fixes the elevation reference; h is the remaining unknown):")
sens = {}
for h in (1.2, 1.5, f["h"], 2.2, 2.5):
    r = np.array([TL.range(L, M, d["box"], h)["R_map"] for d in D]); sens[round(h, 2)] = float(np.nanmedian(r))
    print(f"  h = {h:.2f} m -> median R_map {np.nanmedian(r):5.1f} m")
json.dump(dict(per_clip=rows, ratio_median=float(np.exp(np.median(lr))), spread=float(np.std(lr)), h=f["h"], R_map_vs_h=sens), open("out/map_reference_eval.json", "w"), indent=1)
