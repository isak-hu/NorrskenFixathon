"""Behaviour layer (pose AI + motion models). Writes out/behaviour.json. Run after make_outputs.py; uses data/pose.json
from run_pose.py. Complements Ahmad's pix2gps/predict.py: his forecast covers clearly moving animals, this covers all.

1. Kalman filter + smoother (one motion model, noise fitted by maximum likelihood): smoothed trail, speed, heading.
2. Body direction from the pose model (front vs back paws cast onto the ground).
3. Behaviour model (grazing / alert / walking, pix2gps/behaviour.py), fitted to our tracks: state per detection and
   sampled futures -> 90% zone 10 s ahead + probability of walking off.
Tests: hold-out prediction of the last 5 s; body direction vs walking direction; does 'alert' precede walking?
"""
import json, collections
import numpy as np
from scipy.spatial import ConvexHull, Delaunay
from pix2gps.pipeline import build, track
from pix2gps.solver import cam_to_world
from pix2gps.terrain import PolarDEM
from pix2gps import kalman as K, behaviour as B

HORIZON = 15.0   # s ahead
DT = 0.5         # s, prediction step (= frame interval)
ZONE_S = 10.0    # s ahead for the 'likely zone' and walk-off probability
N_SAMPLES = 400  # sampled futures per detection
HOLDOUT = 5.0    # s cut from the end of each track for the test
ONSET_S = 3.0    # s: 'starts walking within' for the alert test
WALK_V = 0.3     # m/s: smoothed speed that counts as walking in the tests
PART_OVERLAP = 0.6
POSE_MIN = 0.3                         # keypoint confidence to use a paw
FRONT, BACK = (7, 10), (13, 16)        # AP-10K: front paws, back paws
FACING_WIN = 3.0                       # s, circular mean of body heading over the past this-many seconds


def part_boxes(det):
    """Edge model sometimes adds a head/front-half box inside the full-body box: flag the smaller one."""
    byf = collections.defaultdict(list)
    for i, d in enumerate(det):
        byf[(d['clip'], d['frame'])].append(i)
    part = set()
    for idx in byf.values():
        for i in idx:
            xa, ya, wa, ha = det[i]['box']
            for j in idx:
                xb, yb, wb, hb = det[j]['box']
                if i == j or wa * ha >= wb * hb:
                    continue
                inter = max(0, min(xa + wa, xb + wb) - max(xa, xb)) * max(0, min(ya + ha, yb + hb) - max(ya, yb))
                if inter / (wa * ha) > PART_OVERLAP:
                    part.add(i)
    return part


def body_heading(pose, lens, M, h, dz):
    """Compass heading the body points (back paws -> front paws), both paws cast onto the ground with the
    calibrated camera. dz = ground height at the animal relative to the ground under the camera."""
    kp, sc = np.array(pose['kp']), np.array(pose['score'])
    def foot(idx):
        ok = [i for i in idx if sc[i] > POSE_MIN]
        if not ok:
            return None
        r = M @ lens.pix_to_ray(*kp[ok].mean(0))
        return r[:2] * (dz - h) / r[2] if r[2] < -1e-3 else None
    f, b = foot(FRONT), foot(BACK)
    if f is None or b is None or np.hypot(*(f - b)) < 0.1:
        return None
    return float(np.degrees(np.arctan2(*(f - b))) % 360), float(np.mean(sc[list(FRONT + BACK)]))


def signed_diff(a, b):
    return (a - b + 180) % 360 - 180


def facing_of(t, d):
    """confidence-weighted circular mean of body heading over the past FACING_WIN s (causal). -> (deg or None, agreement 0..1)"""
    win = [e for e in t if 0 <= d['t'] - e['t'] <= FACING_WIN and e['body'] is not None]
    w = sum(e['body_conf'] for e in win)
    if not w:
        return None, 0.0
    vec = sum(e['body_conf'] * np.array([np.sin(np.radians(e['body'])), np.cos(np.radians(e['body']))]) for e in win)
    return float(np.degrees(np.arctan2(*vec)) % 360), float(np.hypot(*vec) / w)


def zone90(pts):
    """region holding 90% of sampled positions: convex hull of the 90% closest to the centre (Mahalanobis)."""
    c, C = pts.mean(0), np.cov(pts.T) + 1e-6 * np.eye(2)
    m = np.einsum('ni,ij,nj->n', pts - c, np.linalg.inv(C), pts - c)
    inner = pts[m <= np.quantile(m, 0.9)]
    return inner[ConvexHull(inner).vertices]


def main():
    det, calib, lenses, cams = build()
    track(det)  # adds d['track'] ('' for excluded detections)
    part = part_boxes(det)
    pose = json.load(open('data/pose.json'))
    terr = {'000068': PolarDEM('000068', cams['000068']['camera_lat'], cams['000068']['camera_lon'])}
    Ms = {c: cam_to_world(cams[c]['camera_heading_deg'], calib[c]['pitch'], calib[c]['roll']) for c in calib}
    for i, d in enumerate(det):
        d['idx'] = i
        d['use'] = bool(d['track']) and d['p_notanimal'] < 0.5 and d['score'] > 0.5 and i not in part and np.isfinite(d['R'])
        c, T = d['cam'], terr.get(d['cam'])
        dz = T.ground(d['bearing'], d['R']) - T.z0 if T and np.isfinite(d['R']) else 0.0
        bh = body_heading(pose[str(i)], lenses[c], Ms[c], calib[c]['h'], dz) if d['use'] else None
        d['body'], d['body_conf'] = bh if bh else (None, 0.0)
        d['head'] = B.head_score(pose[str(i)]) if d['use'] else np.nan
    tracks = collections.defaultdict(list)
    for d in det:
        if d['use']:
            tracks[d['track']].append(d)
    tracks = {k: sorted(v, key=lambda d: d['t']) for k, v in tracks.items()}
    fs = {c: L.f for c, L in lenses.items()}
    print(f'{len(det)} detections, {len(part)} part boxes dropped, {sum(map(len, tracks.values()))} used in {len(tracks)} tracks')

    # ---- 1. single-state Kalman: smoothing, speed, and the 'truth' velocity for the tests ----
    noise = K.fit_noise(list(tracks.values()), fs)
    q, c_r, c_t = noise['q'], noise['c_r'], noise['c_t']
    print(f"Kalman: typical speed {q[0]:.2f} m/s, velocity fades over {q[1]:.1f} s; measurement scale radial ×{c_r:.2f}, across ×{c_t:.2f}")
    for t in tracks.values():
        ms, Ps, _ = K.kf(t, fs[t[0]['cam']], q, c_r, c_t)
        for d, m, P, s in zip(t, ms, Ps, K.rts(t, ms, Ps, q)[0]):
            d['kf'], d['kfP'], d['sm'] = m, P, s
        for d in t:
            d['facing'], d['facing_R'] = facing_of(t, d)

    # ---- 2. body direction vs walking direction ----
    signed = np.array([signed_diff(d['body'], np.degrees(np.arctan2(*d['sm'][2:])) % 360) for t in tracks.values() for d in t
                       if d['body'] is not None and np.hypot(*d['sm'][2:]) > WALK_V])
    diffs = np.abs(signed)
    facing_sd = float(np.radians(np.sqrt(np.mean(signed ** 2))))  # scatter used when sampling a walk-off direction
    test = dict(body_n=len(diffs), body_median_deg=float(np.median(diffs)), body_within45=float(np.mean(diffs < 45)))
    print(f"body direction vs walking direction ({len(diffs)} walking detections): median off by {np.median(diffs):.0f}°, "
          f"within 45° {100 * np.mean(diffs < 45):.0f}% (chance: 90°, 25%)")

    # ---- 3. behaviour model ----
    head = B.fit_head(np.array([d['head'] for t in tracks.values() for d in t]))
    print(f"head groups ({head['n']} detections with nose+shoulders+paws visible): up {head['up'][0]:.2f}±{head['up'][1]:.2f}, "
          f"down {head['down'][0]:.2f}±{head['down'][1]:.2f}, {100 * head['w_up']:.0f}% up")
    P = B.fit(list(tracks.values()), fs, c_r, c_t, head)
    G = P['G']
    print(f"behaviour: still speed {P['still'][0]:.2f} m/s (fades {P['still'][1]:.1f} s), walking {P['walk'][0]:.2f} m/s (fades {P['walk'][1]:.1f} s)")
    print('switches per minute (row = from):  ' + '  '.join(f'{s:>8}' for s in B.STATES))
    for i, s in enumerate(B.STATES):
        print(f'  {s:>8}: ' + '  '.join(f'{60 * G[i, j]:8.2f}' if i != j else '       –' for j in range(3)))
    for t in tracks.values():
        res, _ = B.imm(t, fs[t[0]['cam']], P, c_r, c_t)
        for d, (mu, ms, Ps) in zip(t, res):
            d['mu'], d['ims'], d['iPs'] = mu, ms, Ps

    # ---- test: does 'alert' precede walking more often than 'grazing'? (causal state vs later smoothed speed) ----
    onset = {0: [], 1: []}
    for t in tracks.values():
        for d in t:
            s = int(np.argmax(d['mu']))
            later = [e for e in t if 0 < e['t'] - d['t'] <= ONSET_S]
            if s != 2 and later and np.hypot(*d['sm'][2:]) <= WALK_V:
                onset[s].append(any(np.hypot(*e['sm'][2:]) > WALK_V for e in later))
    test.update(onset_grazing=float(np.mean(onset[0])) if onset[0] else None, onset_alert=float(np.mean(onset[1])) if onset[1] else None,
                onset_n=(len(onset[0]), len(onset[1])))
    print(f"starts walking within {ONSET_S:.0f} s: after 'alert' {100 * (test['onset_alert'] or 0):.0f}% of {len(onset[1])}, "
          f"after 'grazing' {100 * (test['onset_grazing'] or 0):.0f}% of {len(onset[0])}")

    # ---- hold-out test: filter up to T-5 s, predict the last 5 s ----
    rng = np.random.default_rng(0)
    err = collections.defaultdict(list); inside_kf, inside_bh = [], []
    for t in tracks.values():
        if t[-1]['t'] - t[0]['t'] < 2 * HOLDOUT:
            continue
        cut = t[-1]['t'] - HOLDOUT
        past, fut = [d for d in t if d['t'] <= cut], [d for d in t if d['t'] > cut]
        f = fs[t[0]['cam']]
        ms, Ps, _ = K.kf(past, f, q, c_r, c_t)
        res, _ = B.imm(past, f, P, c_r, c_t)
        fac, _ = facing_of(past, past[-1])
        S, _ = B.sample_future(res[-1][0], res[-1][1], res[-1][2], P, fac, facing_sd, fut[-1]['t'] - past[-1]['t'], DT, N_SAMPLES, rng)
        for d in fut:
            z = np.array([d['E'], d['N']]); Rm = K.meas_cov(d, fs[d['cam']], c_r, c_t)
            means, covs = K.predict(ms[-1], Ps[-1], q, d['t'] - past[-1]['t'], DT)
            y = z - means[-1]
            inside_kf.append(y @ np.linalg.solve(covs[-1] + Rm, y) < 4.61)  # 90% ellipse
            pts = S[:, int(round((d['t'] - past[-1]['t']) / DT)) - 1] + rng.multivariate_normal(np.zeros(2), Rm, N_SAMPLES)
            inside_bh.append(Delaunay(zone90(pts)).find_simplex(z) >= 0)
            err['kalman'].append(np.hypot(*y)); err['behaviour'].append(np.hypot(*(z - pts.mean(0))))
            err['stays'].append(np.hypot(d['E'] - past[-1]['E'], d['N'] - past[-1]['N']))
    test.update(n=len(err['stays']), coverage90_kalman=float(np.mean(inside_kf)), coverage90_behaviour=float(np.mean(inside_bh)),
                **{f'median_err_{k}': float(np.median(v)) for k, v in err.items()})
    print(f"hold-out (last {HOLDOUT:.0f} s, {test['n']} detections): median error " +
          ', '.join(f"{k} {np.median(v):.2f} m" for k, v in err.items()) +
          f"; truth inside 90% zone: Kalman {100 * test['coverage90_kalman']:.0f}%, behaviour {100 * test['coverage90_behaviour']:.0f}%")

    # ---- full run: what we'd know live at each detection ----
    zi = int(round(ZONE_S / DT)) - 1
    out = {}
    for t in tracks.values():
        for d in t:
            S, first_walk = B.sample_future(d['mu'], d['ims'], d['iPs'], P, d['facing'], facing_sd, HORIZON, DT, N_SAMPLES, rng)
            v = d['kf'][2:]
            out[d['idx']] = dict(clip=d['clip'], frame=d['frame'],
                E_s=round(float(d['sm'][0]), 2), N_s=round(float(d['sm'][1]), 2),   # smoothed position
                E_f=round(float(d['kf'][0]), 2), N_f=round(float(d['kf'][1]), 2),   # filtered (live) position
                speed=round(float(np.hypot(*v)), 2), heading=round(float(np.degrees(np.arctan2(*v)) % 360)),
                state=np.round(d['mu'], 3).tolist(), moving=bool(np.argmax(d['mu']) == 2),
                p_walk=round(float(np.mean(first_walk <= zi + 1)), 2),               # walking at some point in the next 10 s
                head=None if not np.isfinite(d['head']) else round(d['head'], 2),
                facing=None if d['facing'] is None else round(d['facing']), facing_R=round(d['facing_R'], 2),
                mean=np.round(S.mean(0)[2::3], 2).tolist(), zone=np.round(zone90(S[:, zi]), 2).tolist())
    P_out = dict(still=P['still'], walk=P['walk'], G=P['G'].tolist(), head=head, facing_sd_deg=float(np.degrees(facing_sd)))
    json.dump(dict(noise=noise, behaviour=P_out, test=test, horizon=HORIZON, part_boxes=sorted(part), det=out), open('out/behaviour.json', 'w'))
    n_state = collections.Counter(B.STATES[int(np.argmax(o['state']))] for o in out.values())
    print(f'wrote out/behaviour.json ({len(out)} detections: ' + ', '.join(f'{v} {k}' for k, v in n_state.items()) + ')')


if __name__ == '__main__':
    main()
