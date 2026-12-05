import json, numpy as np, collections
from scipy.optimize import linear_sum_assignment
from .data import *; from .lens import Fisheye; from .solver import *; from .species import height_prior, CANDIDATES
from .geo import en_to_ll, bearing_to_en
from .terrain import PolarDEM
from .landmarks import calibrated_heading

POSTURE = 1.12          # bbox height / shoulder height (head up vs grazing) -- assumption
SIG_BODY = 0.18         # log-sigma: individual size + posture spread
SIG_YAW = 8.0           # deg, hand-set heading error (README: ~10 deg)
SIG_POS = 3.0           # m, hand-set camera position error
SIG_PX = 2.0            # px box-edge noise
SIG_F = 0.05            # relative focal-length (FOV/circle) uncertainty
CAM_ORDER = ["000013", "000067", "000068"]
DEER = ["Capreolus capreolus", "Cervus elaphus", "Dama dama", "Alces alces"]

def load_lenses():
    c = json.load(open("pix2gps/circles.json")); hz = json.load(open("pix2gps/horizon_068.json"))
    L = {k: Fisheye(v["cx"], v["cy"], v["r"], 110.0) for k, v in c.items()}
    L["000068"] = Fisheye(c["000068"]["cx"], hz["cy"], c["000068"]["r"], 110.0)      # centre row refined jointly with horizon
    hz["pose_source"] = "horizon (field edge) + OSM/EU-DEM"
    if MAP_REFERENCE and os.path.exists("pix2gps/landmark_068.json"):     # pitch/roll fitted to the Lantmäteriet tree line
        lm = json.load(open("pix2gps/landmark_068.json")); hz.update(pitch=lm["pitch"], roll=lm["roll"], pose_source="Lantmäteriet tree line + EU-DEM")
    return L, hz

MAP_REFERENCE = True     # camera 068: use the Lantmäteriet tree line (true distance) as the range reference
SIG_MAP_DEG = 0.2        # elevation error of the map-anchored reference (edge pick ~2.5 px + map/DEM), deg

class TreelineRef:
    """Map-anchored ranging for camera 068. In the feet's image column, the observed field edge is the tree line, whose
    true distance D_T and terrain height z_T are known from the map. Elevation of the feet = true elevation of the edge
    minus the angle between edge and feet measured locally in the image -> independent of the global pitch/roll/lens-centre fit."""
    def __init__(self, terrain):
        t = json.load(open("data/lm/treeline_068.json"))["points"]
        self.b = np.array([p["bearing"] for p in t]); self.D = np.array([p["dist_m"] for p in t]); self.z = np.array([p["z_rel"] for p in t])
        e = np.load("data/horizon_068_raw.npy"); self.eu, self.ev = e[:, 0], e[:, 1]; self.T = terrain
    def range(self, L, M, box, h):
        x, y, w, hh = box; u = x + w / 2
        if not (self.eu[0] <= u <= self.eu[-1]): return dict(R_map=np.nan)
        rf = M @ L.pix_to_ray(u, y + hh); re = M @ L.pix_to_ray(u, np.interp(u, self.eu, self.ev)); b = azim(rf)
        if not (self.b[0] <= b <= self.b[-1]): return dict(R_map=np.nan)
        DT, zT = np.interp(b, self.b, self.D), np.interp(b, self.b, self.z)
        e_edge = np.arctan2(zT - h, DT); e_feet = e_edge - (elev(re) - elev(rf))
        return dict(R_map=self.T.cast(b, e_feet, h), D_treeline=float(DT), e_feet_map=float(e_feet))

def clip_height_prior(sp, cam, restrict_moose_field=True):
    """species posterior (BioCLIP, deer-restricted) -> body-height prior (median m, species log-sigma)."""
    names = sp["names"]; P = np.array(sp["probs"])
    cand = [d for d in DEER if not (cam == "000068" and d == "Alces alces")]
    idx = [names.index(d) for d in cand]; q = P[:, idx]; q = (q / q.sum(1, keepdims=True)).mean(0)
    hs = np.array([height_prior(d)["median_m"] for d in cand]); lm = np.log(hs)
    mu = (q * lm).sum(); sd = np.sqrt((q * (lm - mu) ** 2).sum())
    top = cand[int(np.argmax(q))]
    return dict(H=float(np.exp(mu)) * POSTURE, sig_species=float(sd), top=top, post={d: float(v) for d, v in zip(cand, q)})

TERRAIN = None
def fit_terrain(L, D, yaw, hz, T):
    """camera 068: pitch/roll from (terrain-corrected) horizon; mounting height from animal sizes + DEM:
    h_i = ground(bearing, R_size) - R_size*tan(e_feet) - ground(camera)."""
    M = cam_to_world(yaw, hz["pitch"], hz["roll"]); hs = []
    for d in D:
        rb, rt = box_rays(L, d["box"], M); Rs = range_from_size(rb, rt, d["H"])
        if np.isfinite(Rs) and Rs < 450: hs.append(T.ground(azim(rb), Rs) - Rs * np.tan(elev(rb)) - T.z0)
    hs = np.array(hs); ok = hs > 0.05; lh = np.log(hs[ok])
    return dict(pitch=hz["pitch"], roll=hz["roll"], h=float(np.exp(np.median(lh))), h_i=hs, pitch_free=False, cost=0.0, n=len(D), terrain=True)

def build(events=None):
    global TERRAIN
    if TERRAIN is None: TERRAIN = PolarDEM("000068", 59.412076, 17.466778)
    ev = events or load_events(); lenses, hz = load_lenses(); SP = json.load(open("data/species.json"))
    cams = {c["device_serial"][-6:]: c for c in json.load(open(os.path.join(ROOT, "cameras.json")))}
    det = []
    for e in ev:
        cam = e["device_serial"][-6:]; sp = SP[e["id8"]]; hp = clip_height_prior(sp, cam)
        P = np.array(sp["probs"]); frames = load_detections(e)
        for i, d in enumerate(frames):
            det.append(dict(clip=e["id8"], cam=cam, frame=d["frame_index"], t=d["frame_index"] / 2, score=d["score"], box=bbox_px(d["bbox"]),
                            p_notanimal=float(P[i, -1]), H=hp["H"], sig_species=hp["sig_species"], species=hp["top"], species_post=hp["post"], species_conf=hp["post"][hp["top"]],
                            label=(CANDIDATES[hp["top"]] if hp["post"][hp["top"]] >= 0.6 else "deer (species uncertain)"),
                            utc=e["event_time_utc"], day_night=None))
    # ---- calibration per camera -------------------------------------------------
    calib = {}
    for cam in CAM_ORDER:
        D = [d for d in det if d["cam"] == cam and d["p_notanimal"] < 0.5 and d["score"] > 0.5]
        yaw0, yaw_sd, yaw_source = calibrated_heading(cam, cams[cam]["camera_heading_deg"], SIG_YAW)
        cams[cam].update(heading_deg=yaw0, heading_sd_deg=yaw_sd, heading_source=yaw_source); L = lenses[cam]
        boxes = [d["box"] for d in D]; Hs = [d["H"] for d in D]
        if cam == "000068":
            fit = fit_terrain(L, D, yaw0, hz, TERRAIN); fit["pose_source"] = hz["pose_source"]
        else:
            fit = fit_pose(L, boxes, Hs, yaw0); fit["roll"] = 0.0
        # bootstrap over clips for parameter uncertainty
        clips = sorted({d["clip"] for d in D}); rng = np.random.default_rng(0); bs = []
        for _ in range(30):
            pick = rng.choice(clips, len(clips)); sel = [d for c in pick for d in D if d["clip"] == c]
            f = fit_terrain(L, sel, yaw0, hz, TERRAIN) if cam == "000068" else fit_pose(L, [d["box"] for d in sel], [d["H"] for d in sel], yaw0, roll=fit["roll"])
            bs.append((f["pitch"], f["h"]))
        bs = np.array(bs); fit["boot_pitch_sd"] = float(bs[:, 0].std()); fit["boot_h_sd"] = float(bs[:, 1].std()); fit["n_used"] = len(D)
        fit["h_i_spread_log"] = float(np.nanstd(np.log(fit["h_i"][np.isfinite(fit["h_i"]) & (fit["h_i"] > 0.05)])))
        calib[cam] = fit
    # ---- per-detection positions --------------------------------------------------
    TL = TreelineRef(TERRAIN) if MAP_REFERENCE and os.path.exists("data/lm/treeline_068.json") else None
    for d in det:
        cam = d["cam"]; fit = calib[cam]; L = lenses[cam]; yaw = cams[cam]["heading_deg"]
        loc = locate(L, d["box"], d["H"], (yaw, fit["pitch"], fit["roll"]), fit["h"])
        x, y, w, h = d["box"]; f = L.f
        e = np.radians(abs(loc["elev_deg"]))
        sig_e = np.hypot(SIG_PX / f, np.radians(0.7))       # foot-pixel + pose error (rad)
        d.update(R_map=np.nan, D_treeline=np.nan, H_map=np.nan)
        if cam == "000068":   # terrain-aware ground intersection (EU-DEM) instead of a flat plane
            loc["R_ground"] = TERRAIN.cast(loc["az"], np.radians(loc["elev_deg"]), fit["h"])
            if TL is not None:
                M = cam_to_world(yaw, fit["pitch"], fit["roll"]); r = TL.range(L, M, d["box"], fit["h"]); d.update(r)
                if np.isfinite(r["R_map"]):
                    rb, rt = box_rays(L, d["box"], M)
                    d["H_map"] = float(r["R_map"] * (np.tan(elev(rt)) - np.tan(elev(rb))))   # animal height implied by the map range
                    loc["R_ground"] = r["R_map"]; e = abs(r["e_feet_map"]); sig_e = np.hypot(SIG_PX / f, np.radians(SIG_MAP_DEG))
        s_gp = sig_e / max(np.sin(e) * np.cos(e), 1e-3) if np.isfinite(loc["R_ground"]) else np.inf
        s_sz = np.sqrt(SIG_BODY ** 2 + d["sig_species"] ** 2 + SIG_F ** 2 + (SIG_PX * 1.4 / max(h, 1)) ** 2)
        Rg, Rs = loc["R_ground"], loc["R_size"]
        if np.isfinite(Rg) and np.isfinite(Rs):
            wg, ws = 1 / s_gp ** 2, 1 / s_sz ** 2; lR = (wg * np.log(Rg) + ws * np.log(Rs)) / (wg + ws); s_R = np.sqrt(1 / (wg + ws))
        elif np.isfinite(Rs): lR, s_R = np.log(Rs), s_sz
        else: lR, s_R = np.nan, np.nan
        R = float(np.exp(lR)); bearing = loc["az"]
        E, N = bearing_to_en(bearing, R)
        sig_rad = R * s_R; sig_tan = np.hypot(R * np.radians(cams[cam]["heading_sd_deg"]), R * SIG_PX / f)
        sig_tan = np.hypot(sig_tan, SIG_POS); sig_rad = np.hypot(sig_rad, SIG_POS)
        lat, lon = en_to_ll(E, N, cams[cam]["camera_lat"], cams[cam]["camera_lon"])
        d.update(R_ground_global=float(TERRAIN.cast(loc["az"], np.radians(loc["elev_deg"]), fit["h"])) if cam == "000068" else float(Rg),
                 R_ground=float(Rg), R_size=float(Rs), R=R, bearing=float(bearing), E=float(E), N=float(N), lat=float(lat), lon=float(lon),
                 sig_rad=float(sig_rad), sig_tan=float(sig_tan), sig_gp=float(s_gp), sig_sz=float(s_sz), elev_deg=float(loc["elev_deg"]),
                 w_ground=float((1 / s_gp ** 2) / (1 / s_gp ** 2 + 1 / s_sz ** 2)) if np.isfinite(s_gp) else 0.0)
    return det, calib, lenses, cams

def track(dets, max_gap_s=3.0):
    """Causal pixel-space association, returning {track_id: time-sorted detections}.

    Tracks predict the next box centre from recent observations. Spatial and size
    gates plus explicit unmatched choices prevent forced assignments. Tracks are
    expired *before* association, including when a clip contains no intervening
    detections. No identity is carried between clips. Rejected detections retain
    ``track=''`` so their position rows can still be exported.

    This is geometric tracking, not visual re-identification: prolonged overlap
    or occlusion can still exchange identities.
    """
    if not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("max_gap_s must be finite and positive")

    def valid(d):
        try:
            box = np.asarray(d["box"], dtype=float)
            return (box.shape == (4,) and np.all(np.isfinite(box))
                    and np.all(box[2:] > 0) and np.isfinite(d["t"])
                    and np.isfinite(d["frame"]) and d["frame"] >= 0
                    and bool(d.get("is_animal", True))
                    and np.isfinite(d.get("score", 1.0)) and d.get("score", 1.0) > 0.5
                    and np.isfinite(d.get("p_notanimal", 0.0)) and d.get("p_notanimal", 0.0) < 0.5
                    and all(np.isfinite(d[k]) for k in ("E", "N", "lat", "lon") if k in d))
        except (KeyError, TypeError, ValueError):
            return False

    def centre(d):
        b = np.asarray(d["box"], dtype=float)
        return b[:2] + b[2:] / 2

    def prediction(history, t):
        recent = history[-6:]
        last = recent[-1]
        dt = t - last["t"]
        # Median pairwise slopes resist one misplaced box without using future frames.
        slopes = [(centre(b) - centre(a)) / (b["t"] - a["t"])
                  for i, a in enumerate(recent) for b in recent[i + 1:]
                  if b["t"] > a["t"]]
        velocity = np.median(slopes, axis=0) if slopes else np.zeros(2)
        extent = max(last["box"][2:])
        if slopes:
            gate = max(20.0, 0.6 * extent) + dt * (max(10.0, 0.2 * extent) + 0.15 * np.linalg.norm(velocity))
        else:
            gate = max(20.0, 0.8 * extent) + dt * max(25.0, 1.5 * extent)
        return centre(last) + velocity * dt, gate

    tracks = collections.defaultdict(list)
    by_clip = collections.defaultdict(list)
    for d in dets:
        d["track"] = ""
        if valid(d):
            by_clip[d["clip"]].append(d)
    for clip in sorted(by_clip):
        by_time = collections.defaultdict(list)
        for d in by_clip[clip]:
            by_time[d["t"]].append(d)
        active = []
        next_id = 0
        for t in sorted(by_time):
            cur = sorted(by_time[t], key=lambda d: (*d["box"], d.get("score", 1.0)))
            active = [tid for tid in active if 0 < t - tracks[tid][-1]["t"] <= max_gap_s]
            if active:
                # Each existing track can choose its own unmatched column at cost 1.
                cost = np.full((len(active), len(cur) + len(active)), 1e6)
                for i, tid in enumerate(active):
                    history = tracks[tid]
                    predicted, gate = prediction(history, t)
                    previous_size = np.asarray(history[-1]["box"][2:], dtype=float)
                    cost[i, len(cur) + i] = 1.0
                    for j, d in enumerate(cur):
                        size_change = np.abs(np.log(np.asarray(d["box"][2:]) / previous_size))
                        distance = np.linalg.norm(centre(d) - predicted)
                        if distance <= gate and np.max(size_change) <= np.log(3.0):
                            cost[i, j] = distance / gate + 0.25 * np.mean(size_change)
                rows, cols = linear_sum_assignment(cost)
                for i, j in zip(rows, cols):
                    if j < len(cur) and cost[i, j] < 1.0:
                        cur[j]["track"] = active[i]
            for d in cur:
                if not d["track"]:
                    next_id += 1
                    d["track"] = f"{clip}-{next_id}"
                    active.append(d["track"])
                tracks[d["track"]].append(d)
    return tracks

def theil_sen(t, y):
    s = [(y[j] - y[i]) / (t[j] - t[i]) for i in range(len(t)) for j in range(i + 1, len(t)) if t[j] > t[i]]
    return float(np.median(s)) if s else 0.0

def _slope(t, y):
    """Theil-Sen slope with a data-driven standard error (robust residual scatter, floored by analytic frame-to-frame noise)."""
    v = theil_sen(t, y); res = y - (np.median(y - v * t) + v * t)
    sd = max(1.4826 * np.median(np.abs(res - np.median(res))), 1e-3)
    return v, sd / max(np.sqrt(np.sum((t - t.mean()) ** 2)), 1e-6), sd

def motion(tr, z_min=3.0):
    """Track motion in the ground plane: velocity (E,N), speed, compass heading. Heading is reported only if the
    displacement is significant (z = |v| / SE(v) > z_min) -- otherwise the animal is 'stationary / undetermined'."""
    if len(tr) < 4: return None
    t = np.array([d["t"] for d in tr]); E = np.array([d["E"] for d in tr]); N = np.array([d["N"] for d in tr])
    vE, seE, sdE = _slope(t, E); vN, seN, sdN = _slope(t, N); dur = t.max() - t.min()
    # frame-to-frame floor: pixel noise + posture change (head up/down ~8 %)
    R = np.median([d["R"] for d in tr]); hpx = np.median([d["box"][3] for d in tr]); f = 880.0
    floor = R * np.hypot(np.hypot(0.08, 1.4 * SIG_PX / max(hpx, 1)), SIG_PX / f)
    seE = max(seE, floor / np.sqrt(np.sum((t - t.mean()) ** 2))); seN = max(seN, floor / np.sqrt(np.sum((t - t.mean()) ** 2)))
    z = float(np.hypot(vE / seE, vN / seN)); speed = float(np.hypot(vE, vN))
    heading = float(np.degrees(np.arctan2(vE, vN)) % 360)
    # heading uncertainty (random part) from slope SEs
    sig_head = float(np.degrees(np.arctan2(np.hypot(seE, seN) / np.sqrt(2), max(speed, 1e-6)))) if speed > 0 else 180.0
    return dict(vE=vE, vN=vN, speed=speed, heading=heading, heading_sd=min(sig_head, 180.0), displacement=speed * dur, z=z, significant=bool(z > z_min), n=len(tr), dur=float(dur))
