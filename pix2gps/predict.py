"""Causal, robust short-horizon motion extrapolation in local East/North metres.

This estimates continuation of recent motion, not animal intent. Camera calibration
is supplied by the offline pipeline; no later track observations enter a forecast.
Shared camera/scale errors must not be averaged away like independent box jitter.
"""
from collections import Counter, deque
from dataclasses import asdict, dataclass

import numpy as np

from .geo import en_to_ll

MODEL = "robust-local-velocity-v1"


@dataclass(frozen=True)
class ForecastConfig:
    horizons_s: tuple = (1.0, 3.0, 5.0)
    window_s: float = 6.0
    half_life_s: float = 2.0
    max_gap_s: float = 3.0
    min_observations: int = 4
    min_span_s: float = 1.5
    min_speed_m_s: float = 0.15
    z_min: float = 3.0
    acceleration_sd: float = 0.35  # unobserved future acceleration, m/s^2

    def __post_init__(self):
        positive = (self.window_s, self.half_life_s, self.max_gap_s,
                    self.min_span_s, self.min_speed_m_s, self.z_min, self.acceleration_sd)
        if not all(np.isfinite(v) and v > 0 for v in positive):
            raise ValueError("Forecast settings must be finite and positive")
        if self.min_observations < 4 or self.min_span_s > self.window_s:
            raise ValueError("Need at least four observations and a span within the window")
        if not self.horizons_s or any(not np.isfinite(h) or h <= 0 or h > 5 for h in self.horizons_s):
            raise ValueError("Forecast horizons must be in (0, 5] seconds")


def valid_observation(d):
    try:
        values = [d[k] for k in ("t", "E", "N", "R", "bearing", "sig_rad", "sig_tan")]
        values.extend([d.get("score", 1), d.get("p_notanimal", 0), d.get("w_ground", 0)])
        box = np.asarray(d["box"], dtype=float)
        return bool(np.all(np.isfinite(values)) and d["R"] > 0
                    and d["sig_rad"] >= 0 and d["sig_tan"] >= 0
                    and box.shape == (4,) and np.all(np.isfinite(box)) and np.all(box[2:] > 0)
                    and d.get("score", 1) > 0.5 and d.get("p_notanimal", 0) < 0.5
                    and d.get("is_animal", True))
    except (KeyError, TypeError, ValueError):
        return False


def _covariance(radial, tangential, bearing):
    b = np.radians(bearing)
    axes = np.array([[np.sin(b), np.cos(b)], [np.cos(b), -np.sin(b)]])
    return (axes * np.array([radial ** 2, tangential ** 2])) @ axes.T


def _measurement_covariance(d):
    # Position errors from camera GPS/yaw are shared across a track. Only box
    # jitter and changing posture enter the velocity fit. Ground cue reduces
    # dependence on body height, but never removes the pixel floor.
    r = d["R"]
    ground_weight = np.clip(d.get("w_ground", 0.0), 0, 1)
    radial = max(0.15, r * np.hypot(0.08 * (1 - ground_weight), 2.8 / max(d["box"][3], 1)))
    tangential = max(0.10, r * 2.0 / 880.0)
    return _covariance(radial, tangential, d["bearing"])


def _fit(history, half_life):
    """Huber IRLS with per-observation anisotropic noise and recency weighting."""
    times = np.array([d["t"] for d in history], dtype=float)
    times -= times[-1]
    xy = np.array([[d["E"], d["N"]] for d in history], dtype=float)
    design = np.array([[[1, 0, t, 0], [0, 1, 0, t]] for t in times])
    precision = np.array([np.linalg.inv(_measurement_covariance(d)) for d in history])
    recency = np.exp2(times / half_life)
    slopes = [(xy[j] - xy[i]) / (times[j] - times[i])
              for i in range(len(times)) for j in range(i + 1, len(times))]
    velocity = np.median(slopes, axis=0)
    beta = np.r_[np.median(xy - times[:, None] * velocity, axis=0), velocity]
    for _ in range(12):
        residual = xy - np.einsum("nij,j->ni", design, beta)
        distance = np.sqrt(np.einsum("ni,nij,nj->n", residual, precision, residual))
        weights = recency * np.minimum(1.0, 2.5 / np.maximum(distance, 1e-9))
        normal = np.einsum("n,nij,nik,nkl->jl", weights, design, precision, design)
        rhs = np.einsum("n,nij,nik,nk->j", weights, design, precision, xy)
        new_beta = np.linalg.solve(normal, rhs)
        if np.linalg.norm(new_beta - beta) < 1e-6:
            beta = new_beta
            break
        beta = new_beta
    residual = xy - np.einsum("nij,j->ni", design, beta)
    distance = np.sqrt(np.einsum("ni,nij,nj->n", residual, precision, residual))
    # Residual excess expands uncertainty; robust weights prevent one bad box
    # from rotating the direction. The floor prevents perfect fits implying certainty.
    scale = max(1.0, float(np.sum(weights * np.minimum(distance, 4) ** 2) / max(2 * weights.sum() - 4, 1)))
    covariance = np.linalg.inv(normal) * scale
    return beta, covariance, distance


class MotionForecaster:
    """One instance per track. update() uses only samples already received."""

    def __init__(self, config=None):
        self.config = config or ForecastConfig()
        self.history = deque()
        self.identity = None

    def update(self, d, camera):
        cfg = self.config
        result = dict(clip=d.get("clip"), track=d.get("track", ""), frame=d.get("frame"),
                      t=d.get("t"), status="invalid", heading_deg=None, heading_sd_deg=None,
                      speed_m_s=None, history_count=0, history_span_s=0.0, points=[])
        if not valid_observation(d) or not d.get("track"):
            return result
        identity = (d.get("clip"), d.get("cam"), d["track"])
        if identity != self.identity:
            self.history.clear()
            self.identity = identity
        if self.history:
            gap = d["t"] - self.history[-1]["t"]
            if gap <= 0:
                # Duplicate/out-of-order inputs must not add false evidence.
                result["status"] = "uncertain"
                return result
            if gap > cfg.max_gap_s:
                self.history.clear()
        self.history.append(dict(d))
        while self.history and d["t"] - self.history[0]["t"] > cfg.window_s:
            self.history.popleft()
        history = list(self.history)
        span = float(d["t"] - history[0]["t"])
        result.update(status="insufficient_history", history_count=len(history), history_span_s=span)
        if len(history) < cfg.min_observations or span < cfg.min_span_s:
            return result

        beta, covariance, residual = _fit(history, cfg.half_life_s)
        velocity = beta[2:]
        speed = float(np.linalg.norm(velocity))
        velocity_cov = covariance[2:, 2:]
        # Compare the newest samples with the longer fit. Three samples suffice
        # for this consistency check (but never to initiate a forecast). Allow
        # sparse 1-2 s detections; requiring four samples in 2 s disabled the
        # stop/turn check at the actual dataset's sampling intervals.
        recent = [h for h in history if d["t"] - h["t"] <= 2.0]
        if len(recent) < 3:
            recent = history[-3:]
        if len(recent) >= 3 and recent[-1]["t"] - recent[0]["t"] >= cfg.min_span_s:
            local_beta, local_cov, _ = _fit(recent, cfg.half_life_s)
            local_velocity = local_beta[2:]
            local_speed = np.linalg.norm(local_velocity)
            if local_speed < cfg.min_speed_m_s and speed >= cfg.min_speed_m_s:
                result.update(status="uncertain", speed_m_s=float(local_speed))
                return result
            delta = local_velocity - velocity
            disagreement = float(delta @ np.linalg.solve(local_cov[2:, 2:] + velocity_cov, delta))
            if disagreement > 9.0:
                result.update(status="uncertain", speed_m_s=speed)
                return result
        result["speed_m_s"] = speed
        if residual[-1] > 4.0:
            result["status"] = "uncertain"
            return result
        z = float(np.sqrt(velocity @ np.linalg.solve(velocity_cov, velocity)))
        if speed < cfg.min_speed_m_s:
            # Low estimated speed is not enough to assert stationary if noise
            # still permits appreciable motion.
            upper_speed = speed + 2 * np.sqrt(np.linalg.eigvalsh(velocity_cov)[-1])
            result["status"] = "stationary" if upper_speed < 0.4 else "uncertain"
            return result
        perpendicular = np.array([velocity[1], -velocity[0]]) / speed
        direction_sd = np.hypot(np.degrees(np.arctan2(np.sqrt(perpendicular @ velocity_cov @ perpendicular), speed)), 8.0)
        if z < cfg.z_min or direction_sd > 35.0:
            result["status"] = "uncertain"
            return result

        result.update(status="moving", heading_deg=float(np.degrees(np.arctan2(*velocity)) % 360),
                      heading_sd_deg=float(direction_sd), origin_E=float(beta[0]), origin_N=float(beta[1]))
        # Conservative absolute error: retain the latest location ellipse (camera
        # GPS, heading and range scale), then add velocity + acceleration error.
        absolute_cov = _covariance(d["sig_rad"], d["sig_tan"], d["bearing"])
        scale_cov = 0.10 ** 2 * np.outer(velocity, velocity)
        yaw_cov = np.radians(8) ** 2 * speed ** 2 * np.outer(perpendicular, perpendicular)
        for horizon in sorted(set(cfg.horizons_s)):
            position = beta[:2] + horizon * velocity
            projection = np.array([[1, 0, horizon, 0], [0, 1, 0, horizon]])
            forecast_cov = (absolute_cov + projection @ covariance @ projection.T
                            + horizon ** 2 * (scale_cov + yaw_cov)
                            + np.eye(2) * (0.5 * cfg.acceleration_sd * horizon ** 2) ** 2)
            eigenvalues, eigenvectors = np.linalg.eigh(forecast_cov)
            major = eigenvectors[:, -1]
            lat, lon = en_to_ll(*position, camera["camera_lat"], camera["camera_lon"])
            result["points"].append(dict(horizon_s=float(horizon), E=float(position[0]), N=float(position[1]),
                                         lat=float(lat), lon=float(lon), sigma_major_m=float(np.sqrt(eigenvalues[-1])),
                                         sigma_minor_m=float(np.sqrt(eigenvalues[0])),
                                         ellipse_bearing_deg=float(np.degrees(np.arctan2(*major)) % 180)))
        return result


def predict_detections(detections, cameras, config=None):
    """Forecast every observation, preserving explicit abstentions for export/UI."""
    cfg = config or ForecastConfig()
    forecasters = {}
    predictions = []
    for d in sorted(detections, key=lambda x: (x["clip"], x["t"], x.get("track", ""))):
        key = (d["clip"], d.get("track", ""))
        forecaster = forecasters.setdefault(key, MotionForecaster(cfg))
        prediction = forecaster.update(d, cameras[d["cam"]])
        d["prediction"] = prediction
        predictions.append(prediction)
    return dict(model=MODEL, horizons_s=list(cfg.horizons_s), config=asdict(cfg),
                description="Short-term continuation of observed motion, not animal intent; 1-sigma model ellipses.",
                calibration="Fixed offline camera calibration; causal track history only.",
                status_counts=dict(Counter(p["status"] for p in predictions)), predictions=predictions)
