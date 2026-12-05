"""Kalman filter + RTS smoother on map positions (east, north in metres from the camera).

Motion model: velocity that fades back toward zero with time constant tau (Ornstein-Uhlenbeck velocity, a.k.a. the
"correlated random walk" used in movement ecology). tau -> infinity is constant velocity; small tau = grazing.

Measurement noise per detection comes from the pipeline's own distance uncertainty (radial) and the animal's angular
width (tangential), each scaled by a factor; that factor and the process noise are fitted by maximum likelihood over all
tracks, so no noise level is typed in by hand.
"""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize


def meas_cov(d, f, c_r, c_t):
    """2x2 covariance of one detection's map position, rotated to its bearing."""
    s_rel = 1 / np.sqrt(1 / d['sig_gp'] ** 2 + 1 / d['sig_sz'] ** 2) if np.isfinite(d['sig_gp']) else d['sig_sz']
    sr = c_r * d['R'] * s_rel                       # along the line of sight: fused distance error (measurement only)
    st = c_t * d['R'] * d['box'][2] / f             # across: the animal's angular width (where in the box is "it"?)
    b = np.radians(d['bearing']); u = np.array([np.sin(b), np.cos(b)]); w = np.array([np.cos(b), -np.sin(b)])
    return sr ** 2 * np.outer(u, u) + st ** 2 * np.outer(w, w)


def F_Q(dt, q):
    """Exact discretisation (Van Loan). q = (sigma_v, tau): stationary speed sd (m/s) and velocity fade time (s)."""
    sv, tau = q
    A = np.zeros((4, 4)); A[0, 2] = A[1, 3] = 1; A[2, 2] = A[3, 3] = -1 / tau
    GG = np.diag([0, 0, 2 * sv ** 2 / tau, 2 * sv ** 2 / tau])
    M = expm(np.block([[-A, GG], [np.zeros((4, 4)), A.T]]) * dt)
    F = M[4:, 4:].T
    return F, F @ M[:4, 4:]


def kf(track, f, q, c_r, c_t):
    """Causal filter. Returns lists of (mean, cov) after each detection and the total log-likelihood."""
    H = np.hstack([np.eye(2), np.zeros((2, 2))])
    ms, Ps, ll, t_prev = [], [], 0.0, None
    for d in track:
        z, Rm = np.array([d['E'], d['N']]), meas_cov(d, f, c_r, c_t)
        if t_prev is None:
            m = np.r_[z, 0, 0]; P = np.diag([0, 0, q[0] ** 2, q[0] ** 2]); P[:2, :2] = Rm  # stationary velocity prior
        else:
            F, Q = F_Q(d['t'] - t_prev, q)
            m, P = F @ m, F @ P @ F.T + Q
            S = H @ P @ H.T + Rm; y = z - H @ m
            ll += -0.5 * (y @ np.linalg.solve(S, y) + np.log(np.linalg.det(S)) + 2 * np.log(2 * np.pi))
            K = P @ H.T @ np.linalg.inv(S)
            m, P = m + K @ y, (np.eye(4) - K @ H) @ P
        ms.append(m); Ps.append(P); t_prev = d['t']
    return ms, Ps, ll


def rts(track, ms, Ps, q):
    """Rauch-Tung-Striebel smoother: best estimate of each state using the whole track."""
    sm, sP = [ms[-1]], [Ps[-1]]
    for k in range(len(track) - 2, -1, -1):
        F, Q = F_Q(track[k + 1]['t'] - track[k]['t'], q)
        Pp = F @ Ps[k] @ F.T + Q; G = Ps[k] @ F.T @ np.linalg.inv(Pp)
        sm.insert(0, ms[k] + G @ (sm[0] - F @ ms[k])); sP.insert(0, Ps[k] + G @ (sP[0] - Pp) @ G.T)
    return sm, sP


def fit_noise(tracks, fs):
    """Maximum likelihood (sigma_v, tau, c_r, c_t) over all tracks with >= 3 detections."""
    def nll(p):
        sv, tau, c_r, c_t = np.exp(p)
        return -sum(kf(t, fs[t[0]['cam']], (sv, tau), c_r, c_t)[2] for t in tracks if len(t) >= 3)
    best = min((minimize(nll, x0, method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-3, maxiter=600))
                for x0 in (np.log([0.3, 2, 0.3, 0.05]), np.log([1.0, 20, 0.3, 0.05]))), key=lambda r: r.fun)
    sv, tau, c_r, c_t = np.exp(best.x)
    return dict(q=(float(sv), float(tau)), c_r=float(c_r), c_t=float(c_t))


def predict(m, P, q, horizon, dt=0.5):
    """Mean future position + its 2x2 covariance at each step of dt up to horizon seconds."""
    F, Q = F_Q(dt, q)
    means, covs = [], []
    for _ in range(int(round(horizon / dt))):
        m, P = F @ m, F @ P @ F.T + Q; means.append(m[:2]); covs.append(P[:2, :2])
    return np.array(means), np.array(covs)


if __name__ == '__main__':
    # self-check: a target walking 1 m/s east, noisy 0.5 m measurements -> filter recovers velocity
    rng = np.random.default_rng(1)
    tr = [dict(t=k * 0.5, E=k * 0.5 + rng.normal(0, .5), N=rng.normal(0, .5), R=10, bearing=90, sig_gp=.05, sig_sz=.05,
               box=(0, 0, 44, 50), cam='x') for k in range(40)]
    ms, Ps, _ = kf(tr, 880, q=(1.0, 1e4), c_r=1, c_t=1)  # tau huge = constant velocity
    assert abs(ms[-1][2] - 1.0) < 0.3 and abs(ms[-1][3]) < 0.3, ms[-1]
    sm, _ = rts(tr, ms, Ps, (1.0, 1e4))
    assert abs(sm[0][2] - 1.0) < 0.3, sm[0]
    means, covs = predict(ms[-1], Ps[-1], (1.0, 1e4), 5, 0.5)
    assert abs(means[-1, 0] - (ms[-1][0] + 5 * ms[-1][2])) < 0.5 and covs[-1, 0, 0] > Ps[-1][0, 0]  # mean extrapolates, uncertainty grows
    F, _ = F_Q(10.0, (1.0, 1.0))  # tau = 1 s: after 10 s the velocity has faded away
    assert F[2, 2] < 1e-4 and abs(F[0, 2] - 1.0) < 1e-3, F
    print('kalman ok, v =', ms[-1][2:].round(2))
