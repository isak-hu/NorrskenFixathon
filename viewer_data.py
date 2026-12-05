"""Pack the pipeline's results (out/positions.csv, out/summary.json, computed by make_outputs.py) + boxes into viewer/data.js,
and project map-space results back into the camera image ("map in camera"): per detection its distance arc, 1σ ellipse
and the motion model's output (out/motion.json from predict.py): 90% zone 10 s ahead, mean path if moving, and the
body-facing arrow from the pose model, all on the ground (EU-DEM terrain for the field camera).
Run after make_outputs.py and predict.py:  python viewer_data.py   then open viewer.html
"""
import csv, json, glob, os
import numpy as np
from pix2gps.lens import Fisheye
from pix2gps.solver import cam_to_world
from pix2gps.data import ROOT, W, H
from pix2gps.terrain import PolarDEM
from pix2gps.geo import en_to_ll

# forest cameras see ~30 m at most; far rings only crowd the horizon there
# pixel spacing goes ~1/distance, so near rings need 1 m steps to read e.g. 7.7 m correctly
FOREST = [2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 30]
RINGS_M = {'000013': FOREST, '000067': FOREST, '000068': [10, 15, 20, 25, 30, 40, 50, 75, 100, 200]}
MAJOR = {2, 5, 10, 20, 25, 50, 100, 200}
BEARING_STEP = 15


def lenses():
    c = json.load(open('pix2gps/circles.json')); hz = json.load(open('pix2gps/horizon_068.json'))
    L = {k: Fisheye(v['cx'], v['cy'], v['r'], 110.0) for k, v in c.items()}
    L['000068'] = Fisheye(c['000068']['cx'], hz['cy'], c['000068']['r'], 110.0)  # same as pipeline.load_lenses
    return L


def project(lens, M, h, e, n, up=0.0):
    """ground point (east, north, height above the ground under the camera) -> normalised (u, v) or None."""
    d = M.T @ np.array([e, n, up - h], float)
    d /= np.linalg.norm(d)
    if d[2] < np.cos(np.radians(80)):  # outside the 110° lens (+ margin)
        return None
    u, v = lens.ray_to_pix(d)
    return (round(float(u) / W, 4), round(float(v) / H, 4)) if 0 <= u < W and 0 <= v < H else None


def lines(points):
    """split a point list at gaps (None) into polylines"""
    out, cur = [], []
    for p in points + [None]:
        if p is None:
            if len(cur) > 1: out.append(cur)
            cur = []
        else:
            cur.append(p)
    return out


def rings(lens, yaw, pitch, roll, h, radii, terrain=None):
    """Distance rings + bearing lines on the ground. terrain: PolarDEM (camera 068, same as the pipeline) else flat."""
    M = cam_to_world(yaw, pitch, roll)
    z = (lambda b, d: terrain.ground(b, d) - terrain.z0) if terrain else (lambda b, d: 0.0)
    out = []
    for r in radii:
        pts = [project(lens, M, h, r * np.sin(np.radians(b)), r * np.cos(np.radians(b)), z(b, r)) for b in np.arange(0, 360.5, 1)]
        out += [dict(kind='ring', label=f'{r} m', major=r in MAJOR, pts=l) for l in lines(pts)]
    for b in range(0, 360, BEARING_STEP):
        pts = [project(lens, M, h, d * np.sin(np.radians(b)), d * np.cos(np.radians(b)), z(b, d)) for d in np.geomspace(2, 300, 60)]
        out += [dict(kind='bearing', label=f'{b}°', pts=l) for l in lines(pts)]
    return out


ARC_DEG = 12    # half-width of the distance arc drawn through the animal


class Ground:
    """world (east, north) on the ground -> image (u, v), with the camera's fitted pose."""
    def __init__(self, lens, yaw, pitch, roll, h, terrain=None):
        self.lens, self.M, self.h, self.T = lens, cam_to_world(yaw, pitch, roll), h, terrain

    def __call__(self, e, n):
        up = 0.0
        if self.T:
            b, d = np.degrees(np.arctan2(e, n)) % 360, np.hypot(e, n)
            up = self.T.ground(b, d) - self.T.z0
        return project(self.lens, self.M, self.h, e, n, up)


def en(bearing, d):
    return d * np.sin(np.radians(bearing)), d * np.cos(np.radians(bearing))


def facing_tip(mo, R):
    """end of the body-facing arrow on the ground (length scales with distance so it stays visible)"""
    e, n = en(mo['facing'], max(1.5, 0.06 * R))
    return mo['E_f'] + e, mo['N_f'] + n


def detection_overlay(g, E, N, R, bearing, sig_rad, sig_tan, mo):
    """Shapes to draw on the video for one detection (normalised image coords)."""
    out = dict(arc=lines([g(*en(b, R)) for b in np.arange(bearing - ARC_DEG, bearing + ARC_DEG + 0.1, 1.0)]))
    if sig_rad and sig_tan:
        br = np.radians(bearing)
        ring = []
        for a in np.radians(np.arange(0, 361, 15)):
            dr, dt = sig_rad * np.cos(a), sig_tan * np.sin(a)
            ring.append(g(E + dr * np.sin(br) + dt * np.cos(br), N + dr * np.cos(br) - dt * np.sin(br)))
        out['ell'] = lines(ring)
    if mo:
        start = (mo['E_f'], mo['N_f'])
        out['zone'] = lines([g(*q) for q in mo['zone']])
        if mo['moving']:
            out['pred'] = lines([g(*start)] + [g(*q) for q in mo['mean']])
        elif mo['facing'] is not None and mo['facing_R'] >= 0.5:
            out['facing'] = lines([g(*start), g(*facing_tip(mo, R))])
    return out


def main():
    S = json.load(open('out/summary.json'))
    cams = {c['device_serial'][-6:]: c for c in json.load(open(os.path.join(ROOT, 'cameras.json')))}
    L = lenses()
    rows = list(csv.DictReader(open('out/positions.csv')))
    by_clip = {}
    for i, r in enumerate(rows):  # row index = detection index used by predict.py
        r['idx'] = str(i)
        by_clip.setdefault(r['clip'], []).append(r)

    MO = json.load(open('out/motion.json'))
    motion = MO['det']
    grounds = {k: Ground(L[k], cams[k]['camera_heading_deg'], c['pitch_deg'], c['roll_deg'], c['height_m'],
                         PolarDEM(k, cams[k]['camera_lat'], cams[k]['camera_lon']) if k == '000068' else None)
               for k, c in S['calibration'].items()}
    events = {e['event_id'][:8]: e for e in map(json.loads, open(os.path.join(ROOT, 'events.jsonl')))}
    clips = []
    for cid, rs in by_clip.items():
        e = events[cid]
        frames = json.load(open(os.path.join(ROOT, e['detections'])))['frames']
        assert [f['frame_index'] for f in frames] == [int(r['frame']) for r in rs], cid  # CSV rows follow JSON order
        pts = []
        for r, f in zip(rs, frames):
            num = lambda k: None if r[k] in ('', 'nan', 'inf') else round(float(r[k]), 2)
            p = dict(t=float(r['t']), track=r['track'], bbox=f['bbox'], lat=float(r['lat']), lon=float(r['lon']),
                     R=num('R'), R_ground=num('R_ground'), R_size=num('R_size'), w_ground=num('w_ground'),
                     bearing=num('bearing'), sig_rad=num('sig_rad'), sig_tan=num('sig_tan'), animal=r['is_animal'] == 'True')
            mo = motion.get(r['idx'])
            if mo:
                assert (mo['clip'], mo['frame']) == (cid, int(r['frame'])), r['idx']
                cam = cams[r['cam']]; ll = lambda e, n: [round(float(x), 7) for x in en_to_ll(e, n, cam['camera_lat'], cam['camera_lon'])]
                p['k'] = dict(s=ll(mo['E_s'], mo['N_s']), f=ll(mo['E_f'], mo['N_f']), speed=mo['speed'], heading=mo['heading'],
                              moving=mo['moving'], facing=mo['facing'], facing_R=mo['facing_R'], state=mo['state'], p_walk=mo['p_walk'],
                              zone=[ll(*q) for q in mo['zone']],
                              mean=[ll(*q) for q in mo['mean']] if mo['moving'] else None,
                              facing_tip=ll(*facing_tip(mo, float(r['R']))) if mo['facing'] is not None and mo['facing_R'] >= 0.5 and not mo['moving'] else None)
            if p['animal'] and p['R']:
                p['ov'] = detection_overlay(grounds[r['cam']], float(r['E']), float(r['N']), float(r['R']), float(r['bearing']),
                                            p['sig_rad'], p['sig_tan'], mo)
            pts.append(p)
        clips.append(dict(id=cid, cam=rs[0]['cam'], time=e['event_time_local'], video=os.path.relpath(os.path.join(ROOT, e['video'])),
                          label=rs[0]['label'], species=rs[0]['species'], conf=round(float(rs[0]['species_conf']), 2),
                          H=round(float(rs[0]['H']), 2), edge_taxa=e['taxa_names_en'], points=pts))
    clips.sort(key=lambda c: (c['cam'], c['time']))

    out_cams = {}
    for k, c in S['calibration'].items():
        cam = cams[k]
        out_cams[k] = dict(lat=cam['camera_lat'], lon=cam['camera_lon'], heading=cam['camera_heading_deg'],
                           height=round(c['height_m'], 2), pitch=round(c['pitch_deg'], 1), source=c['pitch_source'],
                           overlay=rings(L[k], cam['camera_heading_deg'], c['pitch_deg'], c['roll_deg'], c['height_m'], RINGS_M[k],
                                         PolarDEM(k, cam['camera_lat'], cam['camera_lon']) if k == '000068' else None))
    os.makedirs('viewer', exist_ok=True)
    with open('viewer/data.js', 'w') as f:
        f.write('const DATA = ' + json.dumps(dict(cameras=out_cams, clips=clips, motion=dict(noise=MO['noise'], test=MO['test'])), separators=(',', ':')) + ';\n')
    print(f'wrote viewer/data.js: {len(clips)} clips, {len(rows)} detections, {len(motion)} with motion model')


if __name__ == '__main__':
    main()
