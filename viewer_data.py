"""Pack Isak's outputs (out/positions.csv, out/summary.json) + boxes + ground distance rings into viewer/data.js.
Run after make_outputs.py:  python viewer_data.py   then open viewer.html
"""
import csv, json, glob, os
import numpy as np
from pix2gps.lens import Fisheye
from pix2gps.solver import cam_to_world
from pix2gps.data import ROOT, W, H
from pix2gps.terrain import PolarDEM

# forest cameras see ~30 m at most; far rings only crowd the horizon there
RINGS_M = {'000013': [2, 5, 10, 15, 20, 30], '000067': [2, 5, 10, 15, 20, 30], '000068': [10, 25, 50, 100, 200]}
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
        out += [dict(kind='ring', label=f'{r} m', pts=l) for l in lines(pts)]
    for b in range(0, 360, BEARING_STEP):
        pts = [project(lens, M, h, d * np.sin(np.radians(b)), d * np.cos(np.radians(b)), z(b, d)) for d in np.geomspace(2, 300, 60)]
        out += [dict(kind='bearing', label=f'{b}°', pts=l) for l in lines(pts)]
    return out


def main():
    S = json.load(open('out/summary.json'))
    cams = {c['device_serial'][-6:]: c for c in json.load(open(os.path.join(ROOT, 'cameras.json')))}
    L = lenses()
    rows = list(csv.DictReader(open('out/positions.csv')))
    by_clip = {}
    for r in rows:
        by_clip.setdefault(r['clip'], []).append(r)

    events = {e['event_id'][:8]: e for e in map(json.loads, open(os.path.join(ROOT, 'events.jsonl')))}
    clips = []
    for cid, rs in by_clip.items():
        e = events[cid]
        frames = json.load(open(os.path.join(ROOT, e['detections'])))['frames']
        assert [f['frame_index'] for f in frames] == [int(r['frame']) for r in rs], cid  # CSV rows follow JSON order
        pts = []
        for r, f in zip(rs, frames):
            num = lambda k: None if r[k] in ('', 'nan', 'inf') else round(float(r[k]), 2)
            pts.append(dict(t=float(r['t']), track=r['track'], bbox=f['bbox'], lat=float(r['lat']), lon=float(r['lon']),
                            R=num('R'), R_ground=num('R_ground'), R_size=num('R_size'), w_ground=num('w_ground'),
                            bearing=num('bearing'), sig_rad=num('sig_rad'), sig_tan=num('sig_tan'), animal=r['is_animal'] == 'True'))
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
    tracks = {k: dict(speed=round(m['speed'], 2), heading=round(m['heading']), heading_sd=round(m['heading_sd']))
              for k, m in S['tracks'].items() if m.get('significant')}
    os.makedirs('viewer', exist_ok=True)
    with open('viewer/data.js', 'w') as f:
        f.write('const DATA = ' + json.dumps(dict(cameras=out_cams, clips=clips, tracks=tracks)) + ';\n')
    print(f'wrote viewer/data.js: {len(clips)} clips, {len(rows)} detections, {len(tracks)} moving tracks')


if __name__ == '__main__':
    main()
