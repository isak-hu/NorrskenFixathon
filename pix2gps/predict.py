"""Causal short-horizon motion forecasts in local East/North metres.

Model (v2): an interacting-multiple-model (IMM) Kalman filter per track with two
damped-velocity (integrated Ornstein-Uhlenbeck) motion models:

* "still"   - grazing/standing: velocity decays within ~0.3 s and stays tiny;
* "walking" - velocity persists for ~4 s, then decays towards zero.

Each detection enters with its own anisotropic noise (range error along the
sightline is much larger than the cross-range error). Outlying boxes are
down-weighted instead of trusted. Every valid observation gets a position
forecast; a direction is only reported when the walking model dominates and the
velocity is clearly non-zero; it is then kept (hysteresis) until motion is clearly
gone, and its turn rate is limited so a single noisy box cannot flip it. Damping makes long horizons shrink towards the
current position, which beat straight-line extrapolation on this dataset
(rolling-origin, leave-one-clip-out evaluation; see evaluate_predictions.py).

This estimates continuation of recent motion, not animal intent. Camera
calibration is supplied by the offline pipeline; no later track observations
enter a forecast.
"""
from collections import Counter, deque
from dataclasses import asdict, dataclass

import numpy as np

from .geo import en_to_ll

MODEL = "imm-damped-velocity-v2"
HORIZONS_S = tuple(round(0.5 * i, 1) for i in range(1, 11))  # 0.5 ... 5 s


@dataclass(frozen=True)
class ForecastConfig:
    horizons_s: tuple = HORIZONS_S
    # (velocity time constant s, stationary velocity variance (m/s)^2) per motion model
    still_tau_s: float = 0.3
    still_speed_var: float = 0.005
    walk_tau_s: float = 4.0
    walk_speed_var: float = 0.15
    p_stay: float = 0.8            # probability of keeping the same motion model between detections
    prior_walking: float = 0.3
    radial_noise_scale: float = 0.5
    tangential_noise_scale: float = 1.0
    outlier_gate: float = 3.0      # Mahalanobis distance above which a detection is down-weighted
    max_gap_s: float = 3.0
    min_observations: int = 3
    # A direction starts only with clear motion ...
    min_span_s: float = 1.5
    min_walking_probability: float = 0.7
    z_min: float = 2.5             # velocity / its standard error
    max_direction_sd_deg: float = 25.0
    min_speed_m_s: float = 0.15
    # ... and is kept (hysteresis) until motion is clearly gone, so arrows do not flicker.
    keep_walking_probability: float = 0.35
    keep_z: float = 1.0
    keep_direction_sd_deg: float = 45.0
    max_turn_deg: float = 60.0     # largest heading change accepted from one detection to the next
    # Display direction for the viewer (never scored as a forecast). Tiers, best first:
    #   confirmed = status "moving"; likely = weaker velocity evidence; trend = net drift of the
    #   filtered position over the last seconds; held = last shown direction while the animal is in view.
    likely_z: float = 1.0
    likely_direction_sd_deg: float = 60.0
    trend_window_s: float = 6.0
    trend_min_m: float = 0.5
    trend_sd_deg: float = 45.0
    display_max_turn_deg: float = 45.0
    covariance_scale: float = 0.5  # calibrated: ~87% of later positions fall inside the 2-sigma ellipse

    def __post_init__(self):
        positive = (self.still_tau_s, self.still_speed_var, self.walk_tau_s, self.walk_speed_var,
                    self.radial_noise_scale, self.tangential_noise_scale, self.outlier_gate,
                    self.max_gap_s, self.z_min, self.max_direction_sd_deg, self.min_speed_m_s,
                    self.covariance_scale)
        if not all(np.isfinite(v) and v > 0 for v in positive):
            raise ValueError("Forecast settings must be finite and positive")
        if not (0 < self.p_stay < 1 and 0 < self.prior_walking < 1 and 0 < self.min_walking_probability < 1):
            raise ValueError("Probabilities must lie strictly between 0 and 1")
        if not (0 < self.keep_walking_probability <= self.min_walking_probability
                and 0 < self.keep_z <= self.z_min and self.keep_direction_sd_deg >= self.max_direction_sd_deg
                and 0 < self.max_turn_deg <= 180 and self.min_span_s >= 0):
            raise ValueError("Keep thresholds must be looser than start thresholds")
        if self.min_observations < 2:
            raise ValueError("Need at least two observations before reporting a direction")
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


def _measurement_covariance(d, cfg):
    # Position errors from camera GPS/yaw are shared across a track and cancel in
    # motion. Only box jitter and changing posture enter the filter. The ground cue
    # reduces dependence on body height, but never removes the pixel floor.
    r = d["R"]
    ground_weight = np.clip(d.get("w_ground", 0.0), 0, 1)
    radial = max(0.15, cfg.radial_noise_scale * r * np.hypot(0.08 * (1 - ground_weight), 2.8 / max(d["box"][3], 1)))
    tangential = max(0.10, cfg.tangential_noise_scale * r * 2.0 / 880.0)
    return _covariance(radial, tangential, d["bearing"])


def _transition(dt, tau, speed_var):
    """Exact discretisation of integrated Ornstein-Uhlenbeck velocity; state [E, N, vE, vN]."""
    e = np.exp(-dt / tau)
    f = np.array([[1.0, tau * (1 - e)], [0.0, e]])
    q_pp = speed_var * tau ** 2 * (2 * dt / tau - 3 + 4 * e - e ** 2)
    q_pv = speed_var * tau * (1 - e) ** 2
    q_vv = speed_var * (1 - e ** 2)
    return np.kron(f, np.eye(2)), np.kron(np.array([[q_pp, q_pv], [q_pv, q_vv]]), np.eye(2))


_OBSERVE = np.hstack([np.eye(2), np.zeros((2, 2))])


class MotionForecaster:
    """One instance per track. update() uses only samples already received."""

    def __init__(self, config=None):
        self.config = config or ForecastConfig()
        self.models = ((self.config.still_tau_s, self.config.still_speed_var),
                       (self.config.walk_tau_s, self.config.walk_speed_var))
        self.history = deque()
        self.identity = None
        self.state = None
        self.heading = None  # last reported heading while moving
        self.display = None      # (heading, sd) last shown direction in this track
        self.origins = deque()   # (t, E, N) filtered positions for the trend tier

    def _reset(self, d, noise):
        self.history.clear()
        self.heading = None
        self.display = None
        self.origins.clear()
        self.state = []
        for _, speed_var in self.models:
            covariance = np.zeros((4, 4))
            covariance[:2, :2] = noise
            covariance[2:, 2:] = np.eye(2) * speed_var
            self.state.append((np.array([d["E"], d["N"], 0.0, 0.0]), covariance))
        self.probability = np.array([1 - self.config.prior_walking, self.config.prior_walking])

    def _filter(self, d, noise):
        """IMM step. Returns True when the detection was an outlier for every model."""
        cfg = self.config
        dt = d["t"] - self.history[-1]["t"]
        switch = np.array([[cfg.p_stay, 1 - cfg.p_stay], [1 - cfg.p_stay, cfg.p_stay]])
        predicted = switch.T @ self.probability
        mixing = switch * self.probability[:, None] / predicted[None, :]
        z = np.array([d["E"], d["N"]])
        new_state, likelihood, outlier = [], np.zeros(2), True
        for j, (tau, speed_var) in enumerate(self.models):
            x0 = sum(mixing[i, j] * self.state[i][0] for i in range(2))
            p0 = sum(mixing[i, j] * (self.state[i][1] + np.outer(self.state[i][0] - x0, self.state[i][0] - x0))
                     for i in range(2))
            transition, process = _transition(dt, tau, speed_var)
            x = transition @ x0
            p = transition @ p0 @ transition.T + process
            innovation = z - x[:2]
            r = noise
            s = p[:2, :2] + r
            distance2 = float(innovation @ np.linalg.solve(s, innovation))
            if distance2 > cfg.outlier_gate ** 2:
                r = noise * distance2 / cfg.outlier_gate ** 2  # down-weight, never trust blindly
                s = p[:2, :2] + r
                distance2 = float(innovation @ np.linalg.solve(s, innovation))
            else:
                outlier = False
            likelihood[j] = np.exp(-0.5 * distance2) / (2 * np.pi * np.sqrt(np.linalg.det(s)))
            gain = p @ _OBSERVE.T @ np.linalg.inv(s)
            p = (np.eye(4) - gain @ _OBSERVE) @ p
            new_state.append((x + gain @ innovation, (p + p.T) / 2))
        posterior = predicted * likelihood
        self.probability = posterior / posterior.sum() if posterior.sum() > 0 else predicted
        self.state = new_state
        return outlier

    def _forecast(self, horizon, noise):
        means, covariances = [], []
        for (tau, speed_var), (x, p) in zip(self.models, self.state):
            transition, process = _transition(horizon, tau, speed_var)
            means.append((transition @ x)[:2])
            covariances.append((transition @ p @ transition.T + process)[:2, :2])
        mean = sum(w * m for w, m in zip(self.probability, means))
        covariance = sum(w * (c + np.outer(m - mean, m - mean)) for w, m, c in zip(self.probability, means, covariances))
        return mean, (covariance + noise) * self.config.covariance_scale

    def _display_direction(self, result):
        """Direction shown in the viewer: as often as possible, labelled by how much evidence it has."""
        cfg = self.config
        kind = heading = sd = None
        if result["status"] == "moving":
            kind, heading, sd = "confirmed", result["heading_deg"], result["heading_sd_deg"]
        elif (result.get("velocity_z", 0.0) >= cfg.likely_z
              and result.get("velocity_sd_deg", 180.0) <= cfg.likely_direction_sd_deg):
            kind, heading, sd = "likely", result["velocity_heading_deg"], result["velocity_sd_deg"]
        elif len(self.origins) >= 2:
            (_, e0, n0), (_, e1, n1) = self.origins[0], self.origins[-1]
            if np.hypot(e1 - e0, n1 - n0) >= cfg.trend_min_m:
                kind, heading, sd = "trend", float(np.degrees(np.arctan2(e1 - e0, n1 - n0)) % 360), cfg.trend_sd_deg
        if heading is None:
            if self.display is None:
                return
            kind, (heading, sd) = "held", self.display
        elif kind != "confirmed" and self.display is not None:
            # Weaker tiers turn smoothly so the arrow does not swing between detections.
            turn = (heading - self.display[0] + 180) % 360 - 180
            heading = (self.display[0] + float(np.clip(turn, -cfg.display_max_turn_deg, cfg.display_max_turn_deg))) % 360
        self.display = (heading, sd)
        result.update(display_heading_deg=float(heading), display_sd_deg=float(sd), display_kind=kind)

    def update(self, d, camera):
        cfg = self.config
        result = dict(clip=d.get("clip"), track=d.get("track", ""), frame=d.get("frame"),
                      t=d.get("t"), status="invalid", heading_deg=None, heading_sd_deg=None,
                      speed_m_s=None, walking_probability=None, history_count=0, history_span_s=0.0, points=[])
        if not valid_observation(d) or not d.get("track"):
            return result
        noise = _measurement_covariance(d, cfg)
        identity = (d.get("clip"), d.get("cam"), d["track"])
        outlier = False
        if identity != self.identity or not self.history or d["t"] - self.history[-1]["t"] > cfg.max_gap_s:
            self.identity = identity
            self._reset(d, noise)
        else:
            if d["t"] - self.history[-1]["t"] <= 0:
                # Duplicate/out-of-order inputs must not add false evidence.
                result["status"] = "uncertain"
                return result
            outlier = self._filter(d, noise)
        self.history.append(dict(t=d["t"]))
        history = list(self.history)
        span = float(d["t"] - history[0]["t"])
        walking = float(self.probability[1])
        x_walk, p_walk = self.state[1]
        velocity, velocity_cov = x_walk[2:], p_walk[2:, 2:]
        speed = float(np.linalg.norm(velocity))
        result.update(status="insufficient_history", history_count=len(history), history_span_s=span,
                      speed_m_s=speed, walking_probability=walking)
        if len(history) >= cfg.min_observations:
            z = float(np.sqrt(velocity @ np.linalg.solve(velocity_cov, velocity))) if speed > 0 else 0.0
            perpendicular = np.array([velocity[1], -velocity[0]]) / max(speed, 1e-9)
            direction_sd = float(np.degrees(np.arctan2(np.sqrt(perpendicular @ velocity_cov @ perpendicular), speed)))
            start = (span >= cfg.min_span_s and walking >= cfg.min_walking_probability and z >= cfg.z_min
                     and direction_sd <= cfg.max_direction_sd_deg and speed >= cfg.min_speed_m_s)
            keep = (self.heading is not None and walking >= cfg.keep_walking_probability and z >= cfg.keep_z
                    and direction_sd <= cfg.keep_direction_sd_deg and speed >= 0.5 * cfg.min_speed_m_s)
            if speed > 0:
                result.update(velocity_heading_deg=float(np.degrees(np.arctan2(*velocity)) % 360),
                              velocity_z=z, velocity_sd_deg=direction_sd)
            stopped = walking < 0.3 or speed + 2 * np.sqrt(np.linalg.eigvalsh(velocity_cov)[-1]) < 0.3
            if outlier and self.heading is not None and not stopped:
                # An unreliable box neither starts nor flips a direction: hold the last one.
                result.update(status="moving", heading_deg=self.heading, heading_sd_deg=direction_sd)
            elif outlier:
                result["status"] = "uncertain"
            elif start or keep:
                heading = float(np.degrees(np.arctan2(*velocity)) % 360)
                if self.heading is not None:
                    # Rate-limit turns: a reversal must persist over several detections.
                    turn = (heading - self.heading + 180) % 360 - 180
                    heading = (self.heading + float(np.clip(turn, -cfg.max_turn_deg, cfg.max_turn_deg))) % 360
                self.heading = heading
                result.update(status="moving", heading_deg=heading, heading_sd_deg=direction_sd)
            else:
                result["status"] = "stationary" if stopped else "uncertain"
            if result["status"] != "moving":
                self.heading = None
        mean_state = sum(w * x for w, (x, _) in zip(self.probability, self.state))
        result.update(origin_E=float(mean_state[0]), origin_N=float(mean_state[1]))
        self.origins.append((float(d["t"]), float(mean_state[0]), float(mean_state[1])))
        while self.origins and d["t"] - self.origins[0][0] > cfg.trend_window_s:
            self.origins.popleft()
        self._display_direction(result)
        # Absolute map uncertainty also keeps the shared camera GPS/heading/range-scale
        # error of the current position; motion uncertainty excludes it.
        absolute_cov = _covariance(d["sig_rad"], d["sig_tan"], d["bearing"])
        for horizon in sorted(set(cfg.horizons_s)):
            position, motion_cov = self._forecast(horizon, noise)
            lat, lon = en_to_ll(*position, camera["camera_lat"], camera["camera_lon"])
            point = dict(horizon_s=float(horizon), E=float(position[0]), N=float(position[1]), lat=float(lat), lon=float(lon))
            for prefix, covariance in (("motion_", motion_cov), ("", motion_cov + absolute_cov)):
                eigenvalues, eigenvectors = np.linalg.eigh(covariance)
                major = eigenvectors[:, -1]
                point.update({f"{prefix}sigma_major_m": float(np.sqrt(eigenvalues[-1])),
                              f"{prefix}sigma_minor_m": float(np.sqrt(max(eigenvalues[0], 0))),
                              f"{prefix}ellipse_bearing_deg": float(np.degrees(np.arctan2(*major)) % 180)})
            point["motion_covariance"] = [[float(v) for v in row] for row in motion_cov]
            result["points"].append(point)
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
                description=("Two-model (still/walking) damped-velocity Kalman forecast; position forecast for every "
                             "valid observation, direction only when motion is clear. Continuation of observed motion, "
                             "not animal intent. motion_sigma_* = calibrated 1-sigma motion uncertainty; sigma_* adds "
                             "the camera calibration error of the current position."),
                calibration="Fixed offline camera calibration; causal track history only.",
                status_counts=dict(Counter(p["status"] for p in predictions)), predictions=predictions)
