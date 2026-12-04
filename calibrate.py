"""Self-calibrate each camera's pitch (/ roll) from the animals it saw (+ the tree line where known).

Idea: size distance (species height + angular size) needs no height/pitch. Put each animal on the ground at
its size distance, project it back, and pick height/pitch so its feet land where the box bottom actually is.
Writes calib.json.
"""
import json, glob, math
import numpy as np
from scipy.optimize import least_squares
import geo
from animals import clip_prior

D = 'flox_challenge_a_pixel_to_gps'

# Tree line base seen from camera 068 (image u, v) and its ground distance from the satellite:
# east edge of the field ~209 m due east; ponytail: straight N-S edge assumed, d = 209 / cos(bearing - 90)
TREELINE = {'EDGE-001-000068': dict(uv=[(500, 369), (750, 350), (998, 341), (1250, 345), (1500, 366)], east_m=209)}


def boxes(serial):
    for p in sorted(glob.glob(f'{D}/detections/*/{serial}*/*.json')):
        d = json.load(open(p))
        _, mu, sd = clip_prior(d)
        for fr in d['frames']:
            x, y, w, h = fr['bbox']
            yield dict(top=((x + w / 2) * geo.W, y * geo.H), bot=((x + w / 2) * geo.W, (y + h) * geo.H), mu=mu, sd=sd)


def residuals(params, base, dets, tl):
    cam = dict(base, height=params[0], pitch=params[1], roll=params[2])
    r = []
    for b in dets:
        d = geo.size_distance(b['top'], b['bot'], b['mu'], cam)
        brg = math.radians(geo.bearing_deg(*b['bot'], cam))
        pred = geo.world_to_pixel(d * math.sin(brg), d * math.cos(brg), 0, cam)
        pred_far = geo.world_to_pixel(d * 1.1 * math.sin(brg), d * 1.1 * math.cos(brg), 0, cam)
        # pixel sigma: 2 px box noise + size-prior spread mapped to pixels
        dv_per_rel = abs(pred[1] - pred_far[1]) / 0.1 if pred and pred_far else 50
        sig = math.hypot(2.0, dv_per_rel * b['sd'] / b['mu'])
        r.append((pred[1] - b['bot'][1]) / sig if pred else 10.0)
    if tl:
        for u, v in tl['uv']:
            brg = math.radians(geo.bearing_deg(u, v, cam))
            dist = tl['east_m'] / max(math.sin(brg), 0.3)
            pred = geo.world_to_pixel(dist * math.sin(brg), dist * math.cos(brg), 0, cam)
            r.append((pred[1] - v) / 3.0 if pred else 10.0)
    if not tl:
        r.append(params[2] / 2.0)       # roll unobservable from animals alone -> keep near 0
    return r


# Flox: cameras are mounted 1.5-2 m up. Height and pitch nearly trade off, so fix height and fit pitch/roll.
HEIGHT, HEIGHT_SD = 1.75, 0.25


def fit(serial, base, use_treeline=True):
    dets = list(boxes(serial))
    tl = TREELINE.get(serial) if use_treeline else None
    sol = least_squares(lambda p: residuals([HEIGHT, *p], base, dets, tl), [10.0, 0.0],
                        bounds=([-30, -10], [40, 10]), loss='soft_l1')
    # 1-sigma from the Jacobian (rough; soft_l1 makes it approximate)
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac)
        sd = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        sd = [float('nan')] * 2
    return sol.x, sd, len(dets)


if __name__ == '__main__':
    cams = json.load(open(f'{D}/cameras.json'))
    out = {}
    for c in cams:
        s = c['device_serial']
        base = dict(heading=c['camera_heading_deg'], lat=c['camera_lat'], lon=c['camera_lon'])
        for use_tl in ([False, True] if s in TREELINE else [False]):
            (p, r), sd, n = fit(s, base, use_tl)
            print(f"{s} treeline={use_tl!s:5} n={n:4}  height {HEIGHT} m (fixed)  pitch {p:.1f}±{sd[0]:.1f}°  roll {r:.1f}±{sd[1]:.1f}°")
        out[s] = dict(base, height=HEIGHT, pitch=round(p, 2), roll=round(r, 2), height_sd=HEIGHT_SD, pitch_sd=round(sd[0], 2))
    json.dump(out, open('calib.json', 'w'), indent=1)
    print('wrote calib.json')
