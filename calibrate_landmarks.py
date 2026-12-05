"""Calibrate camera headings from landmarks (buildings + field edge) matched to OpenStreetMap.

Writes pix2gps/landmarks_<cam>.json and out/landmarks_<cam>.jpg (detections + matched buildings).
Run before calibrate_horizon.py and make_outputs.py:
    python calibrate_landmarks.py
"""
import json
import os

import cv2
import numpy as np

from pix2gps import landmarks as LM
from pix2gps.data import ROOT
from pix2gps.solver import cam_to_world
from pix2gps.terrain import PolarDEM

FIELD = "000068"
CIRCLES = json.load(open("pix2gps/circles.json"))
CAMERAS = {c["device_serial"][-6:]: c for c in json.load(open(os.path.join(ROOT, "cameras.json")))}


def calibrate_field_camera():
    cam = CAMERAS[FIELD]
    lat0, lon0, yaw0 = cam["camera_lat"], cam["camera_lon"], float(cam["camera_heading_deg"])
    horizon = json.load(open("pix2gps/horizon_068.json"))
    lens = LM.Fisheye(CIRCLES[FIELD]["cx"], horizon["cy"], CIRCLES[FIELD]["r"], 110.0)
    edge = np.load("data/horizon_068_raw.npy")
    edge = edge[(edge[:, 0] > 230) & (edge[:, 0] < 1760)]
    background, frames = LM.median_background(FIELD)
    detections = LM.detect_structures(background, lens, horizon["pitch"], horizon["roll"], edge)
    print(f"{len(detections)} candidate structures in a median of {frames} day frames")

    terrain = PolarDEM(FIELD, lat0, lon0)
    cache = {}

    def edge_elevation(bearing):
        key = round(bearing * 2) / 2
        if key not in cache:
            cache[key] = float(np.degrees(terrain.edge_elevation(key, 1.7)[0]))
        return cache[key]

    coarse = np.arange(yaw0 - 20, yaw0 + 20.01, 2.0)
    rms = LM.edge_rms_by_yaw(coarse, CIRCLES[FIELD] | {"cy": horizon["cy"]}, edge, edge_elevation)
    yaws = np.arange(yaw0 - 20, yaw0 + 20.01, 0.25)
    edge_rms = np.interp(yaws, coarse, rms)
    runs = []
    for margin in LM.MARGINS_M:
        buildings = LM.visible_buildings(lat0, lon0, margin)
        mean, sd, _ = LM.heading_posterior(yaw0, yaws, LM.building_loglik(yaws, detections, buildings), edge_rms)
        runs.append(dict(visibility_margin_m=margin, buildings=len(buildings), heading_deg=mean, heading_sd_deg=sd))
        print(f"  margin {margin:3d} m: {len(buildings):2d} OSM buildings -> heading {mean:.2f} +/- {sd:.2f} deg")
    means = np.array([r["heading_deg"] for r in runs])
    heading = float(means.mean())
    # Conservative: the larger of the posterior width and the spread across visibility assumptions.
    sd = float(max(1.5, max(r["heading_sd_deg"] for r in runs), means.std() * 2))
    applied = sd < LM.APPLY_IF_SD_BELOW

    buildings = LM.visible_buildings(lat0, lon0, 60)
    matched = []
    for det in detections:
        b = heading + det["rel_bearing"]
        best = min(buildings, key=lambda B: max(B["lo"] - b, 0, b - B["hi"]))
        miss = max(best["lo"] - b, 0, b - best["hi"])
        if miss <= 1.5 and det["contrast"] >= 35:
            matched.append(dict(pixel_box=det["box"], bearing_deg=b, osm_bearing_deg=best["bearing"], miss_deg=miss,
                                distance_m=best["distance_m"], kind=best["kind"], footprint_en=best["xy"]))
    result = dict(camera=FIELD, method="OSM buildings + field-edge profile, robust heading posterior",
                  installer_heading_deg=yaw0, heading_deg=heading, heading_sd_deg=sd, applied=applied,
                  runs=runs, detections=len(detections), matched_landmarks=matched,
                  edge_fit=dict(yaws=coarse.tolist(), rms_deg=rms.tolist()),
                  note="Heading posterior; hand-set heading kept if the posterior is not clearly narrower than the prior.")
    LM.save(FIELD, result)
    draw_check(background, lens, horizon, heading, detections, matched, lat0, lon0)
    print(f"camera {FIELD}: heading {heading:.2f} +/- {sd:.2f} deg (installer {yaw0:.0f}) -> "
          f"{'applied' if applied else 'not applied'}; {len(matched)} matched landmarks")


def draw_check(background, lens, horizon, heading, detections, matched, lat0, lon0):
    image = background.copy()
    rotation = cam_to_world(heading, horizon["pitch"], horizon["roll"])
    for det in detections:
        x, y, w, h = det["box"]
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 1)
    for m in matched:
        for e, n in m["footprint_en"]:
            for z in (0.0, 6.0):
                v = rotation.T @ np.array([e, n, z - 1.7])
                u, w = lens.ray_to_pix(v / np.linalg.norm(v))
                cv2.circle(image, (int(u), int(w)), 2, (0, 255, 255), -1)
        x, y, w, h = m["pixel_box"]
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(image, f"{m['kind']} {m['distance_m']:.0f} m", (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    os.makedirs("out", exist_ok=True)
    cv2.imwrite(f"out/landmarks_{FIELD}.jpg", image[220:520])


def record_forest_cameras():
    for cam in ("000013", "000067"):
        LM.save(cam, dict(camera=cam, applied=False, installer_heading_deg=float(CAMERAS[cam]["camera_heading_deg"]),
                          heading_deg=float(CAMERAS[cam]["camera_heading_deg"]), heading_sd_deg=8.0,
                          method="none", note="Forest floor view: only tree trunks and ground, no mapped landmark "
                                              "(buildings, roads, field edges) is visible, so the installer heading is kept."))
        print(f"camera {cam}: no mapped landmarks visible -> installer heading kept")


if __name__ == "__main__":
    calibrate_field_camera()
    record_forest_cameras()
