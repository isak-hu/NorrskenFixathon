"""Behaviour-switching motion model: grazing / alert / walking.

Each animal is in one of three hidden states that switch as a continuous-time Markov chain (hidden Markov model, as
used for animal movement in ecology). Two clues per detection:
  - movement: how well each state's motion model explains the new position (an IMM, "interacting multiple models":
    one Kalman filter per state, mixed every step). Grazing and alert share a 'still' model; walking has its own.
  - head: nose height relative to the shoulders from the pose model. Head down = grazing, head up = alert; the two
    head-position groups are found by a 2-component Gaussian mixture on our own detections.
Switch rates and both motion models are fitted by maximum likelihood over our tracks. Prediction samples futures:
a still animal that switches to walking sets off in the direction its body faces (pose model), with the scatter
measured between body direction and actual walking direction.
"""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm
from .kalman import F_Q, meas_cov

STATES = ('grazing', 'alert', 'walking')
POSE_MIN = 0.3
HEAD_CLIP = (-4.0, 3.0)  # a few keypoint failures land far out; clip so they don't drag the mixture
NOSE, SHOULDERS, PAWS = 2, (5, 8), (7, 10, 13, 16)  # AP-10K keypoints


def head_score(pose):
    """nose below (+) or above (-) the shoulders, in shoulder-to-paw units; nan if not visible enough."""
    kp, sc = np.array(pose['kp']), np.array(pose['score'])
    paws = [i for i in PAWS if sc[i] > POSE_MIN]
    if sc[NOSE] < POSE_MIN or min(sc[list(SHOULDERS)]) < POSE_MIN or not paws:
        return np.nan
    sh = kp[list(SHOULDERS), 1].mean()
    scale = kp[paws, 1].mean() - sh
    return float((kp[NOSE, 1] - sh) / scale) if scale > 5 else np.nan


def fit_head(h):
    """2-component Gaussian mixture (EM, shared width) on head scores -> 'up' and 'down' groups."""
    h = np.clip(h[np.isfinite(h)], *HEAD_CLIP)
    mu, sd, w = np.quantile(h, [.25, .75]), np.full(2, h.std()), np.full(2, .5)
    for _ in range(300):
        r = w * norm.pdf(h[:, None], mu, sd); r /= r.sum(1, keepdims=True)
        w = r.mean(0); mu = (r * h[:, None]).sum(0) / r.sum(0); sd = np.full(2, np.sqrt((r * (h[:, None] - mu) ** 2).sum() / len(h)))
    up, down = np.argsort(mu)
    return dict(up=(float(mu[up]), float(sd[up])), down=(float(mu[down]), float(sd[down])), w_up=float(w[up]), n=int(len(h)))


def emission(h, head):
    """p(head score | state). Walking gets the overall mixture, i.e. the head says nothing about walking."""
    if not np.isfinite(h):
        return np.ones(3)
    h = np.clip(h, *HEAD_CLIP)
    pd, pu = norm.pdf(h, *head['down']), norm.pdf(h, *head['up'])
    return np.array([pd, pu, head['w_up'] * pu + (1 - head['w_up']) * pd]) + 1e-12


def generator(rates):
    G = np.zeros((3, 3)); G[~np.eye(3, dtype=bool)] = rates
    return G - np.diag(G.sum(1))


def stationary(G):
    w, v = np.linalg.eig(G.T); p = np.abs(np.real(v[:, np.argmin(np.abs(w))]))
    return p / p.sum()


def motion(P):
    return [P['still'], P['still'], P['walk']]


def imm(track, f, P, c_r, c_t):
    """Filter one track. Returns [(state probs, per-state means, per-state covs)] per detection and the log-likelihood."""
    Hm = np.hstack([np.eye(2), np.zeros((2, 2))]); I4 = np.eye(4)
    mot, G, tc, fq = motion(P), P['G'], {}, {}
    out, ll = [], 0.0
    for k, d in enumerate(track):
        z, Rm, e = np.array([d['E'], d['N']]), meas_cov(d, f, c_r, c_t), emission(d['head'], P['head'])
        if k == 0:
            ms = [np.r_[z, 0, 0] for _ in range(3)]
            Ps = []
            for sv, _ in mot:
                P0 = np.diag([0, 0, sv ** 2, sv ** 2]); P0[:2, :2] = Rm; Ps.append(P0)
            a = np.log(stationary(G) * e)
        else:
            dt = round(d['t'] - t_prev, 3)
            T = tc.setdefault(dt, expm(G * dt))
            c = mu @ T; W = mu[:, None] * T / c[None, :]
            logL, nms, nPs = np.zeros(3), [], []
            for j in range(3):
                m0 = sum(W[i, j] * ms[i] for i in range(3))
                P0 = sum(W[i, j] * (Ps[i] + np.outer(ms[i] - m0, ms[i] - m0)) for i in range(3))
                F, Q = fq.setdefault((dt, mot[j]), F_Q(dt, mot[j]))
                m, Pp = F @ m0, F @ P0 @ F.T + Q
                S = Hm @ Pp @ Hm.T + Rm; y = z - Hm @ m; Si = np.linalg.inv(S)
                logL[j] = -0.5 * (y @ Si @ y + np.log(np.linalg.det(S))) - np.log(2 * np.pi)
                Kg = Pp @ Hm.T @ Si
                nms.append(m + Kg @ y); nPs.append((I4 - Kg @ Hm) @ Pp)
            ms, Ps = nms, nPs
            a = np.log(c + 1e-300) + logL + np.log(e)
        lse = logsumexp(a); ll += lse; mu = np.exp(a - lse)
        out.append((mu, ms, Ps)); t_prev = d['t']
    return out, ll


def unpack(x, head):
    sv_s, tau_s, dsv, tau_w = np.exp(x[:4])
    return dict(still=(float(sv_s), float(tau_s)), walk=(float(sv_s + dsv), float(tau_w)),
                G=generator(np.exp(x[4:])), head=head)


def fit(tracks, fs, c_r, c_t, head):
    """Maximum likelihood over all tracks with >= 3 detections (measurement scales from the single-state fit)."""
    tr = [t for t in tracks if len(t) >= 3]
    nll = lambda x: -sum(imm(t, fs[t[0]['cam']], unpack(x, head), c_r, c_t)[1] for t in tr)
    x0 = np.log([0.05, 2.0, 0.5, 20.0] + [0.05] * 6)
    bounds = np.log([(0.005, 3), (0.2, 100), (0.01, 3), (0.2, 100)] + [(1e-4, 2)] * 6)  # speeds m/s, fade s, switches /s
    r = minimize(nll, x0, method='Powell', bounds=bounds, options=dict(xtol=1e-2, ftol=1e-4, maxfev=4000))
    return unpack(r.x, head)


def sample_future(mu, ms, Ps, P, facing, facing_sd, horizon, dt, n, rng):
    """n sampled futures. Returns positions (n, steps, 2) and the step at which each first walks (inf = never)."""
    mot, steps = motion(P), int(round(horizon / dt))
    T = expm(P['G'] * dt); cumT = T.cumsum(1)
    FQ = [F_Q(dt, m) for m in (P['still'], P['walk'])]
    LQ = [np.linalg.cholesky(Q + 1e-12 * np.eye(4)) for _, Q in FQ]
    v_walk = P['walk'][0] * np.sqrt(np.pi / 2)  # mean speed of the walking model
    s = rng.choice(3, n, p=mu / mu.sum())
    x = np.empty((n, 4))
    for j in range(3):
        idx = s == j
        if idx.any():
            x[idx] = rng.multivariate_normal(ms[j], Ps[j] + 1e-9 * np.eye(4), size=idx.sum())
    first_walk = np.where(s == 2, 0.0, np.inf)
    out = np.empty((n, steps, 2))
    for k in range(steps):
        s_new = np.minimum((rng.random(n)[:, None] > cumT[s]).sum(1), 2)
        start = (s_new == 2) & (s != 2)
        if start.any():
            ang = (np.radians(facing) + rng.normal(0, facing_sd, start.sum())) if facing is not None else rng.uniform(0, 2 * np.pi, start.sum())
            x[start, 2:] = v_walk * np.stack([np.sin(ang), np.cos(ang)], 1)
            first_walk[start] = np.minimum(first_walk[start], k + 1)
        s = s_new
        for g, idx in ((0, s != 2), (1, s == 2)):
            if idx.any():
                F, _ = FQ[g]
                x[idx] = x[idx] @ F.T + rng.standard_normal((idx.sum(), 4)) @ LQ[g].T
        out[:, k] = x[:, :2]
    return out, first_walk


if __name__ == '__main__':
    # self-check: 10 s standing, then 10 s walking 1 m/s east -> state flips from still to walking
    rng = np.random.default_rng(0)
    tr = [dict(t=k * 0.5, E=max(0, k * 0.5 - 10) + rng.normal(0, .2), N=rng.normal(0, .2), R=10, bearing=90,
               sig_gp=.02, sig_sz=.02, box=(0, 0, 10, 50), cam='x', head=np.nan) for k in range(40)]
    head = dict(up=(-1.5, .5), down=(.5, .5), w_up=.5)
    P = dict(still=(0.05, 2.0), walk=(1.0, 20.0), G=generator([.05] * 6), head=head)
    res, _ = imm(tr, 880, P, 1, 1)
    pw = [r[0][2] for r in res]
    assert np.mean(pw[2:18]) < 0.3 and np.mean(pw[24:]) > 0.8 and np.argmax(np.array(pw) > 0.5) in (21, 22), np.round(pw, 2)  # flips at 10.5 s
    assert np.argmax(emission(1.0, head)[:2]) == 0 and np.argmax(emission(-2.0, head)[:2]) == 1  # head down -> grazing
    Pn = dict(P, G=generator([1e-4] * 6))  # no switching: samples must extrapolate the walking filter's state
    mu, ms, Ps = res[-1]
    S, fw = sample_future(np.array([0, 0, 1.]), ms, Ps, Pn, None, 0.5, 5, 0.5, 2000, rng)
    fade = 20.0 * (1 - np.exp(-5 / 20.0))  # OU velocity: distance covered = v * tau * (1 - e^(-t/tau))
    assert np.allclose(S[:, -1].mean(0), ms[2][:2] + fade * ms[2][2:], atol=0.15) and np.all(fw == 0), S[:, -1].mean(0)
    print('behaviour ok')
