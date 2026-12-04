"""Fisheye lens model (equidistant, r = f * theta) and image-circle detection."""
import numpy as np, cv2
from .data import W, H, video_path

def mean_frame(events, n_per=3):
    acc = []
    for e in events:
        c = cv2.VideoCapture(video_path(e))
        for i in np.linspace(0, 59, n_per).astype(int):
            c.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, f = c.read()
            if ok:
                g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
                acc.append(g / (np.median(g) + 1e-3))     # normalise day/night exposure
    return np.mean(acc, 0)

def fit_image_circle(events, c0=(960, 540), rmin=650, rmax=1000, nrays=120):
    """Find the dark fisheye border: strongest outward brightness drop along rays, then robust circle fit."""
    m = cv2.GaussianBlur(mean_frame(events), (0, 0), 5)
    pts = []
    for a in np.linspace(0, 2 * np.pi, nrays, endpoint=False):
        rs = np.arange(rmin, rmax, 2)
        xs = c0[0] + rs * np.cos(a); ys = c0[1] + rs * np.sin(a)
        ok = (xs > 3) & (xs < W - 4) & (ys > 3) & (ys < H - 4)
        if ok.sum() < 40: continue            # ray leaves the frame before the border (circle is clipped top/bottom)
        v = cv2.remap(m, xs[ok].astype(np.float32).reshape(1, -1), ys[ok].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR)[0]
        g = np.gradient(v)
        i = int(np.argmin(g))
        if g[i] < -0.004: pts.append((xs[ok][i], ys[ok][i]))
    pts = np.array(pts)
    keep = np.ones(len(pts), bool)
    for _ in range(6):
        A = np.c_[2 * pts[keep], np.ones(keep.sum())]; b = (pts[keep] ** 2).sum(1)
        s = np.linalg.lstsq(A, b, rcond=None)[0]
        cx, cy = s[:2]; r = np.sqrt(s[2] + cx ** 2 + cy ** 2)
        res = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        keep = res < max(8, 2.5 * np.median(res[keep]))
    return dict(cx=float(cx), cy=float(cy), r=float(r), n_pts=int(keep.sum()), n_rays=int(len(pts)), rms=float(np.sqrt(np.mean(res[keep] ** 2)))), pts, keep

class Fisheye:
    """Equidistant fisheye. fov_deg = full field of view across the image-circle diameter."""
    def __init__(self, cx, cy, r, fov_deg=110.0):
        self.cx, self.cy, self.r = cx, cy, r
        self.f = r / np.radians(fov_deg / 2)        # px per radian
    def pix_to_ray(self, u, v):
        """pixel -> unit ray in camera frame (x right, y down, z forward)."""
        dx, dy = np.asarray(u, float) - self.cx, np.asarray(v, float) - self.cy
        rho = np.hypot(dx, dy); th = rho / self.f
        s = np.where(rho > 1e-9, np.sin(th) / np.maximum(rho, 1e-9), 1 / self.f)
        return np.stack([dx * s, dy * s, np.cos(th)], -1)
    def ray_to_pix(self, d):
        d = np.asarray(d, float); th = np.arccos(np.clip(d[..., 2], -1, 1))
        rho = np.hypot(d[..., 0], d[..., 1]); k = np.where(rho > 1e-9, self.f * th / np.maximum(rho, 1e-9), self.f)
        return self.cx + d[..., 0] * k, self.cy + d[..., 1] * k
