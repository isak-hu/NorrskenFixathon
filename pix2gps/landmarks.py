"""Landmark identification for camera heading calibration.

Hand-entered camera headings are only good to about 10 degrees. The field camera
sees man-made structures in the tree line and the shape of the field edge, both of
which are also mapped in OpenStreetMap. This module

1. builds a median background from the camera's day clips (animals vanish),
2. detects bright, compact, low-saturation structures (buildings, sheds, a tunnel)
   in a band around the field edge with a white top-hat filter,
3. lists OSM buildings that can plausibly be seen (at most `margin` metres behind
   the OSM forest edge; leafless deciduous trees let buildings show through),
4. scores every candidate heading with a robust likelihood: each detection either
   lies on an OSM building's bearing interval or is a false alarm (bright birch
   trunks are common), combined with the field-edge profile fit and a weak prior
   around the installer's heading.

The result is a heading posterior. It is applied only when it is clearly narrower
than the prior; otherwise the hand-set heading stays.
"""
import json
import os

import cv2
import numpy as np
from matplotlib.path import Path
from scipy.optimize import least_squares

from .data import load_events, read_frame
from .geo import osm_polys
from .lens import Fisheye
from .solver import azim, cam_to_world, elev

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "landmarks_{cam}.json")
PRIOR_SD_DEG = 10.0          # README: hand-set heading good to roughly 10 degrees
DETECTION_SD_DEG = 1.0       # bearing error of a matched detection (pixel + footprint)
FALSE_ALARM = 0.6            # share of detections that are not mapped buildings
FOV_DEG = 110.0
EDGE_SEGMENTS = 10           # independent ~10 degree pieces of the edge curve
MARGINS_M = (30, 60, 100)    # how far behind the forest edge a building may still show
APPLY_IF_SD_BELOW = 4.0


def median_background(cam, frames=(5, 30, 55)):
    images = [read_frame(e, k) for e in load_events() if e["device_serial"].endswith(cam) for k in frames]
    images = [f for f in images if f is not None and cv2.cvtColor(f, cv2.COLOR_BGR2HSV)[..., 1].mean() > 25]  # day only
    return np.median(np.stack(images), 0).astype(np.uint8), len(images)


def detect_structures(background, lens, pitch, roll, edge_points, band=(45, 8), min_area=25):
    """Bright compact structures near the field edge -> list of dicts with camera-relative bearings."""
    hsv = cv2.cvtColor(background, cv2.COLOR_BGR2HSV).astype(np.float32)
    value, saturation = hsv[..., 2], hsv[..., 1]
    tophat = cv2.morphologyEx(value, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (41, 9)))
    order = np.argsort(edge_points[:, 0])
    ex, ey = edge_points[order, 0], edge_points[order, 1]
    mask_band = np.zeros(value.shape, np.uint8)
    for x in range(int(ex.min()), int(ex.max())):
        y = int(np.interp(x, ex, ey))
        mask_band[max(0, y - band[0]):y + band[1], x] = 1
    mask = ((tophat > 28) & (saturation < 70) & (mask_band > 0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask)
    rotation = cam_to_world(0.0, pitch, roll)
    relative = lambda u, v: float((azim(rotation @ lens.pix_to_ray(u, v)) + 180) % 360 - 180)
    found = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        if area < min_area or w < 6:
            continue
        u, v = centres[i]
        a0, a1 = relative(x, y + h / 2), relative(x + w, y + h / 2)
        found.append(dict(box=[int(x), int(y), int(w), int(h)], rel_bearing=(a0 + a1) / 2, width_deg=abs(a1 - a0),
                          elev_deg=float(np.degrees(elev(rotation @ lens.pix_to_ray(u, v)))),
                          contrast=float(tophat[labels == i].mean())))
    return found


def forest_edge_distance(lat0, lon0, bearing, dmin=50, dmax=800):
    polygons = [Path(p["xy"]) for p in osm_polys(lat0, lon0) if p["kind"] in ("forest", "wood")]
    for d in np.arange(dmin, dmax, 5):
        e, n = np.sin(np.radians(bearing)) * d, np.cos(np.radians(bearing)) * d
        if any(p.contains_point((e, n)) for p in polygons):
            return float(d)
    return np.inf


def visible_buildings(lat0, lon0, margin, bearings=(20, 165), dmax=800):
    out = []
    for p in osm_polys(lat0, lon0):
        if p["kind"] != "building":
            continue
        xy = np.asarray(p["xy"])
        centre = xy.mean(0)
        distance = float(np.hypot(*centre))
        bearing = float(np.degrees(np.arctan2(*centre)) % 360)
        if not bearings[0] <= bearing <= bearings[1] or distance > dmax:
            continue
        if distance <= forest_edge_distance(lat0, lon0, bearing) + margin:
            az = np.degrees(np.arctan2(xy[:, 0], xy[:, 1])) % 360
            out.append(dict(bearing=bearing, lo=float(az.min()), hi=float(az.max()), distance_m=distance,
                            kind=p["tags"].get("building", "building"), xy=xy.tolist()))
    return out


def building_loglik(yaws, detections, buildings):
    ll = np.zeros(len(yaws))
    for det in detections:
        weight = float(np.clip((det["contrast"] - 25) / 30, 0, 1))
        for k, yaw in enumerate(yaws):
            b = yaw + det["rel_bearing"]
            miss = min(max(B["lo"] - b, 0.0, b - B["hi"]) for B in buildings)
            density = ((1 - FALSE_ALARM) * np.exp(-0.5 * (miss / DETECTION_SD_DEG) ** 2) / (np.sqrt(2 * np.pi) * DETECTION_SD_DEG)
                       + FALSE_ALARM / FOV_DEG)
            ll[k] += weight * np.log(density)
    return ll


def edge_rms_by_yaw(yaws, lens_circle, edge_points, edge_elevation, start=(19.0, -0.8, 640.0)):
    """Field-edge fit quality (pitch, roll, centre row free) for each candidate heading."""
    rms = []
    for yaw in yaws:
        def residual(p):
            lens = Fisheye(lens_circle["cx"], p[2], lens_circle["r"], 110)
            rotation = cam_to_world(yaw, p[0], p[1])
            rays = [rotation @ lens.pix_to_ray(u, v) for u, v in edge_points[:, :2]]
            return [np.degrees(elev(r)) - edge_elevation(azim(r)) for r in rays]
        fit = least_squares(residual, start, loss="soft_l1", f_scale=0.3)
        rms.append(float(np.sqrt(np.mean(fit.fun ** 2))))
    return np.array(rms)


def heading_posterior(yaw0, yaws, building_ll, edge_rms):
    edge_ll = -EDGE_SEGMENTS / 2 * np.log(edge_rms ** 2)
    total = building_ll + edge_ll - 0.5 * ((yaws - yaw0) / PRIOR_SD_DEG) ** 2
    p = np.exp(total - total.max())
    p /= p.sum()
    mean = float((p * yaws).sum())
    return mean, float(np.sqrt((p * (yaws - mean) ** 2).sum())), p


def save(cam, result):
    with open(OUT.format(cam=cam), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)


def load(cam):
    path = OUT.format(cam=cam)
    return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None


def calibrated_heading(cam, installer_heading, installer_sd=8.0):
    """(heading_deg, sd_deg, source) using landmarks when they were confidently identified."""
    result = load(cam)
    if result and result.get("applied"):
        return result["heading_deg"], result["heading_sd_deg"], "landmarks"
    return float(installer_heading), installer_sd, "installer"
