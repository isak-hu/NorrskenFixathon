"""Pack Isak's outputs (out/positions.csv, out/summary.json) + boxes + ground distance rings into viewer/data.js.
Run after make_outputs.py:  python viewer_data.py   then open viewer.html
"""
import csv, json, math, os
from datetime import datetime
import numpy as np
from pix2gps.lens import Fisheye
from pix2gps.solver import cam_to_world
from pix2gps.data import ROOT, W, H
from pix2gps.terrain import PolarDEM
from pix2gps.geo import en_to_ll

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


def en(bearing, d):
    return d * np.sin(np.radians(bearing)), d * np.cos(np.radians(bearing))


ARC_DEG = 12  # half-width of the distance arc drawn through an animal in the camera view


def behaviour_view(b, R, ll, proj):
    """Behaviour layer (make_behaviour.py) for one detection: state, walk-off chance, body facing (pose AI),
    10 s likely zone. Map coordinates via ll(), camera-image lines via proj() (same projection as the overlays)."""
    start = (b['E_f'], b['N_f'])
    tip = None
    if b['facing'] is not None and b['facing_R'] >= 0.5:
        de, dn = en(b['facing'], max(1.5, 0.06 * R))  # arrow length scales with distance so it stays visible
        tip = (start[0] + de, start[1] + dn)
    return dict(state=b['state'], p_walk=b['p_walk'], facing=b['facing'] if tip else None,
                origin=ll(*start), tip=ll(*tip) if tip else None, zone=[ll(*q) for q in b['zone']],
                cam=dict(zone=lines([proj(*q) for q in b['zone']]), facing=lines([proj(*start), proj(*tip)]) if tip else []))


def treeline(lens, yaw, pitch, roll, h):
    """camera 068: tree line from the Lantmäteriet orthophoto (data/lm/treeline_068.json) projected into the camera,
    with labelled ticks at its true distance. Returns (overlay item, [[lat, lon, dist_m, bearing], ...] for the map)."""
    tl = json.load(open('data/lm/treeline_068.json'))['points']; M = cam_to_world(yaw, pitch, roll)
    pts, ticks = [], []
    for t in tl:
        p = project(lens, M, h, t['E'], t['N'], t['z_rel'])
        inside = p is not None and np.hypot(p[0] * W - lens.cx, p[1] * H - lens.cy) < 0.95 * lens.r
        pts.append(p if inside else None)
        if inside and abs(t['bearing'] % 15) < 0.26: ticks.append(dict(pt=p, label=f"{t['dist_m']:.0f} m", bearing=t['bearing']))
    item = dict(kind='treeline', label='tree line (Lantmäteriet)', pts=max(lines(pts), key=len), ticks=ticks)
    return item, [[round(t['lat'], 7), round(t['lon'], 7), round(t['dist_m'], 1), t['bearing']] for t in tl]


def main():
    S = json.load(open('out/summary.json'))
    cams = {c['device_serial'][-6:]: c for c in json.load(open(os.path.join(ROOT, 'cameras.json')))}
    L = lenses()
    basemap_file = 'viewer/basemaps.json'
    basemaps = json.load(open(basemap_file, encoding='utf-8')) if os.path.exists(basemap_file) else {}
    terrain = {k: PolarDEM(k, c['camera_lat'], c['camera_lon']) if k == '000068' else None for k, c in cams.items()}
    rows = list(csv.DictReader(open('out/positions.csv')))
    forecast_file = 'out/predictions.json'
    forecasts = json.load(open(forecast_file, encoding='utf-8')) if os.path.exists(forecast_file) else {}
    by_detection = {(p['clip'], int(p['frame']), p['track']): p for p in forecasts.get('predictions', [])}
    by_clip = {}
    for i, r in enumerate(rows):  # row index = detection index used by make_behaviour.py
        r['idx'] = str(i)
        by_clip.setdefault(r['clip'], []).append(r)
    behaviour_file = 'out/behaviour.json'
    BEH = json.load(open(behaviour_file))['det'] if os.path.exists(behaviour_file) else {}

    events = {e['event_id'][:8]: e for e in map(json.loads, open(os.path.join(ROOT, 'events.jsonl')))}
    clips = []
    night_ids = set(json.load(open('data/clip_modes.json'))['night_clip_ids'])
    for cid, rs in by_clip.items():
        e = events[cid]
        local_time = datetime.fromisoformat(e['event_time_local'])
        lighting = 'night' if cid in night_ids else 'day'
        period = 'night' if lighting == 'night' else ('morning' if local_time.hour < 12 else 'afternoon')
        cam_id = rs[0]['cam']; cam = cams[cam_id]; calibration = S['calibration'][cam_id]
        pose = cam_to_world(cam['camera_heading_deg'], calibration['pitch_deg'], calibration['roll_deg'])
        def camera_projection(east, north):
            dem = terrain[cam_id]
            up = dem.ground(np.degrees(np.arctan2(east, north)) % 360, np.hypot(east, north)) - dem.z0 if dem else 0.0
            return project(L[cam_id], pose, calibration['height_m'], east, north, up)
        frames = json.load(open(os.path.join(ROOT, e['detections'])))['frames']
        assert [f['frame_index'] for f in frames] == [int(r['frame']) for r in rs], cid  # CSV rows follow JSON order
        pts = []
        for r, f in zip(rs, frames):
            def num(k, digits=2):
                value = float(r[k]) if r[k] else math.nan
                return round(value, digits) if math.isfinite(value) else None
            animal = r['is_animal'] == 'True'
            prediction = by_detection.get((cid, int(r['frame']), r['track'])) if animal else None
            if prediction and prediction['status'] == 'moving':
                origin = [prediction['origin_E'], prediction['origin_N']]
                lat, lon = en_to_ll(*origin, cam['camera_lat'], cam['camera_lon'])
                prediction.update(origin_lat=float(lat), origin_lon=float(lon))
                start = camera_projection(*origin)
                heading = np.radians(prediction['heading_deg'])
                end = camera_projection(origin[0] + np.sin(heading), origin[1] + np.cos(heading))
                if start is not None and end is not None:
                    delta = (np.array(end) - np.array(start)) * [W, H]
                    length = np.linalg.norm(delta)
                    if length > 1e-6:
                        prediction['camera_direction'] = (delta / length).tolist()
            ll = lambda e_, n_: [round(float(x), 7) for x in en_to_ll(e_, n_, cam['camera_lat'], cam['camera_lon'])]
            b = BEH.get(r['idx']) if animal else None
            if b:
                assert (b['clip'], b['frame']) == (cid, int(r['frame'])), r['idx']
            # Ahmad's forecast covers clearly moving animals; the behaviour layer covers the rest
            behaviour = behaviour_view(b, float(r['R']), ll, camera_projection) if b and not (prediction and prediction['status'] == 'moving') else None
            arc = None
            if animal and num('R') is not None and num('bearing') is not None:
                R_, b_ = float(r['R']), float(r['bearing'])
                arc = lines([camera_projection(*en(a, R_)) for a in np.arange(b_ - ARC_DEG, b_ + ARC_DEG + 0.1, 1.0)])
            profile = None
            dem = terrain[cam_id]
            if dem and num('R') is not None and dem.bs[0] <= float(r['bearing']) <= dem.bs[-1]:
                distance = float(r['R']); bearing = float(r['bearing'])
                distances = np.linspace(0, min(200, max(50, distance * 1.3)), 41)
                profile = dict(samples=[[round(float(d), 2), round(dem.ground(bearing, d) - dem.z0, 3)] for d in distances],
                               target_z=round(dem.ground(bearing, distance) - dem.z0, 3), camera_height=calibration['height_m'],
                               source='EU-DEM · 25 m grid', distance=distance)
            pts.append(dict(t=float(r['t']), track=r['track'], bbox=f['bbox'], label=r['label'], lat=num('lat', 8), lon=num('lon', 8), terrain=profile,
                            R=num('R'), R_ground=num('R_ground'), R_size=num('R_size'), w_ground=num('w_ground'),
                            R_map=num('R_map'), D_treeline=num('D_treeline'), H_map=num('H_map'),
                            bearing=num('bearing'), sig_rad=num('sig_rad'), sig_tan=num('sig_tan'), animal=animal,
                            prediction=prediction, behaviour=behaviour, arc=arc))
        clips.append(dict(id=cid, cam=rs[0]['cam'], time=e['event_time_local'], lighting=lighting, period=period,
                          local_minute=local_time.hour*60+local_time.minute+local_time.second/60,
                          video=os.path.relpath(os.path.join(ROOT, e['video'])).replace(os.sep, '/'),
                          label=rs[0]['label'], species=rs[0]['species'], conf=round(float(rs[0]['species_conf']), 2),
                          H=round(float(rs[0]['H']), 2), edge_taxa=e['taxa_names_en'], points=pts))
    clips.sort(key=lambda c: (c['cam'], c['time']))

    out_cams = {}
    for k, c in S['calibration'].items():
        cam = cams[k]
        cells = []
        if terrain[k]:
            dem = terrain[k]
            for b in range(25, 155, 10):
                for d in range(10, 160, 15):
                    polygon = [list(en_to_ll(r*np.sin(np.radians(a)), r*np.cos(np.radians(a)), cam['camera_lat'], cam['camera_lon'])) for a, r in [(b,d),(b+10,d),(b+10,d+15),(b,d+15)]]
                    cells.append(dict(polygon=polygon, z=round(dem.ground(b+5,d+7.5)-dem.z0,2)))
        out_cams[k] = dict(lat=cam['camera_lat'], lon=cam['camera_lon'], heading=cam['camera_heading_deg'],
                           height=round(c['height_m'], 2), pitch=round(c['pitch_deg'], 1), source=c['pitch_source'],
                           basemap=basemaps.get(k), terrain_cells=cells,
                           overlay=rings(L[k], cam['camera_heading_deg'], c['pitch_deg'], c['roll_deg'], c['height_m'], RINGS_M[k],
                                         terrain[k]))
    if os.path.exists('data/lm/treeline_068.json'):
        k = '000068'; cam = cams[k]; c = S['calibration'][k]
        item, ll = treeline(L[k], cam['camera_heading_deg'], c['pitch_deg'], c['roll_deg'], c['height_m'])
        out_cams[k]['overlay'].append(item); out_cams[k]['treeline'] = ll
    tracks = {k: dict(speed=round(m['speed'], 2), heading=round(m['heading']), heading_sd=round(m['heading_sd']))
              for k, m in S['tracks'].items() if m.get('significant')}
    os.makedirs('viewer', exist_ok=True)
    with open('viewer/data.js', 'w', encoding='utf-8') as f:
        f.write('const DATA = ' + json.dumps(dict(cameras=out_cams, clips=clips, tracks=tracks,
                                                forecast_model=forecasts.get('model'),
                                                forecast_horizons_s=forecasts.get('horizons_s', [1, 3, 5])), allow_nan=False) + ';\n')
    print(f'wrote viewer/data.js: {len(clips)} clips, {len(rows)} detections, {len(forecasts.get("predictions", []))} forecast records')


if __name__ == '__main__':
    main()
