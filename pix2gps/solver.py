"""Camera pose + animal position from a bbox, using (a) ground-plane intersection and (b) species body-height prior.

World frame: x East, y North, z up (camera at origin). Camera frame: x right, y down, z forward.
Pose: yaw (compass bearing of optical axis), pitch (+ = looking down), roll.
"""
import numpy as np
from scipy.optimize import least_squares

def cam_to_world(yaw_deg, pitch_deg, roll_deg=0.0):
    ps, p, r = np.radians(yaw_deg), np.radians(pitch_deg), np.radians(roll_deg)
    right0 = np.array([np.cos(ps), -np.sin(ps), 0.0])
    fwd = np.array([np.sin(ps) * np.cos(p), np.cos(ps) * np.cos(p), -np.sin(p)])
    down0 = np.cross(fwd, right0)
    right = right0 * np.cos(r) + down0 * np.sin(r); down = down0 * np.cos(r) - right0 * np.sin(r)
    return np.stack([right, down, fwd], 1)            # columns: camera axes in world coords

def box_rays(lens, box_px, M):
    """bbox (x,y,w,h px) -> world rays of feet (bottom-centre) and top (top-centre)."""
    x, y, w, h = box_px; u = x + w / 2
    rb = M @ lens.pix_to_ray(u, y + h); rt = M @ lens.pix_to_ray(u, y)
    return rb, rt

def elev(r): return np.arctan2(r[2], np.hypot(r[0], r[1]))        # + above horizon
def azim(r): return np.degrees(np.arctan2(r[0], r[1])) % 360       # compass bearing

def range_from_size(rb, rt, H):
    """Vertical object of height H: H/R = tan(e_top) - tan(e_bot)  (no camera height needed)."""
    d = np.tan(elev(rt)) - np.tan(elev(rb))
    return H / d if d > 1e-6 else np.nan

def range_from_ground(rb, h):
    e = elev(rb)
    return h / -np.tan(e) if e < -1e-4 else np.inf

def height_from_detection(rb, rt, H):
    """camera height implied by one detection of an animal of height H standing on the ground."""
    return -np.tan(elev(rb)) * range_from_size(rb, rt, H)

def fit_pose(lens, boxes, H_list, yaw0, pitch_fixed=None, roll=0.0, sigma_h=0.25, h_prior=(1.0, 0.8), pitch_bounds=(-20, 45)):
    """Self-calibration from animals: find pitch (and camera height h) so that ground-plane range == size range for all
    detections. Residual per detection = log(h_i(pitch)/h)/sigma_h, robust (soft-L1). Weak log-normal prior on h.
    -> dict(pitch, h, pitch_cov..)"""
    def hs(pitch):
        M = cam_to_world(yaw0, pitch, roll); out = []
        for b, H in zip(boxes, H_list):
            rb, rt = box_rays(lens, b, M); v = height_from_detection(rb, rt, H); out.append(v)
        return np.array(out)
    def resid(p):
        pitch = pitch_fixed if pitch_fixed is not None else p[0]; lh = p[-1]
        v = hs(pitch); ok = np.isfinite(v) & (v > 0.05)
        r = np.full(len(v), 5.0); r[ok] = (np.log(v[ok]) - lh) / sigma_h
        return np.r_[r, (lh - np.log(h_prior[0])) / h_prior[1]]
    x0 = [8.0, np.log(1.0)] if pitch_fixed is None else [np.log(1.0)]
    lb = [pitch_bounds[0], np.log(0.2)] if pitch_fixed is None else [np.log(0.2)]
    ub = [pitch_bounds[1], np.log(5.0)] if pitch_fixed is None else [np.log(5.0)]
    best = None
    for p0 in ([-5, 5, 15, 25] if pitch_fixed is None else [0]):
        x = list(x0); 
        if pitch_fixed is None: x[0] = p0
        s = least_squares(resid, x, bounds=(lb, ub), loss="soft_l1", f_scale=1.5)
        if best is None or s.cost < best.cost: best = s
    s = best
    pitch = pitch_fixed if pitch_fixed is not None else s.x[0]; h = float(np.exp(s.x[-1]))
    J = s.jac; cov = np.linalg.pinv(J.T @ J) if J.size else None
    v = hs(pitch)
    return dict(pitch=float(pitch), h=h, x=s.x, cov=cov, h_i=v, cost=float(s.cost), n=len(boxes), pitch_free=pitch_fixed is None)

def locate(lens, box_px, H, pose, h):
    """Return position (E,N) m relative to camera by ground-plane and by size, plus fused estimate."""
    M = cam_to_world(*pose); rb, rt = box_rays(lens, box_px, M)
    Rg = range_from_ground(rb, h); Rs = range_from_size(rb, rt, H); az = azim(rb)
    return dict(az=az, R_ground=Rg, R_size=Rs, elev_deg=np.degrees(elev(rb)))
