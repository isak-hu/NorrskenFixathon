"""Every detection box -> lat/lon with an uncertainty, using calib.json.
Distance = inverse-variance fusion of ground-plane distance and size distance.  Writes positions.js for map.html.
"""
import json, glob, math
import geo
from animals import height_prior

D = 'flox_challenge_a_pixel_to_gps'
BOX_PX_SD = 2.0      # box edge noise, px
HEADING_SD = 10.0    # deg, installer heading error (README) -> lateral uncertainty


def ground_dist(u, v, cam):
    g = geo.ground_hit(u, v, cam)
    return math.hypot(*g) if g else None


def locate(top, bot, mu, sd, cam):
    """Returns dict with fused distance + sigmas, or None."""
    d_size = geo.size_distance(top, bot, mu, cam)
    h_px = bot[1] - top[1]
    s_size = d_size * math.hypot(sd / mu, BOX_PX_SD / max(h_px, 1))

    d_g = ground_dist(*bot, cam)
    s_g = None
    if d_g:
        # spread from box noise + calibration uncertainty, by finite differences
        alts = [ground_dist(bot[0], bot[1] + BOX_PX_SD, cam), ground_dist(bot[0], bot[1] - BOX_PX_SD, cam),
                ground_dist(*bot, dict(cam, pitch=cam['pitch'] + cam.get('pitch_sd', 1))),
                ground_dist(*bot, dict(cam, height=cam['height'] + cam.get('height_sd', 0.3)))]
        if all(alts):
            s_g = math.sqrt(((alts[0] - alts[1]) / 2) ** 2 + (alts[2] - d_g) ** 2 + (alts[3] - d_g) ** 2)
        else:
            d_g = None  # near the horizon: ground method useless
    if d_g and s_g:
        w1, w2 = 1 / s_size ** 2, 1 / s_g ** 2
        d, s = (d_size * w1 + d_g * w2) / (w1 + w2), (w1 + w2) ** -0.5
    else:
        d, s = d_size, s_size
    brg = geo.bearing_deg(*bot, cam)
    return dict(d=d, sd=s, d_size=d_size, sd_size=s_size, d_ground=d_g, sd_ground=s_g, bearing=brg,
                sd_lateral=d * math.radians(HEADING_SD))


if __name__ == '__main__':
    calib = json.load(open('calib.json'))
    clips = []
    for p in sorted(glob.glob(f'{D}/detections/*/*/*.json')):
        k = json.load(open(p))
        cam = calib[k['device_serial']]
        label, mu, sd = height_prior(k['taxa_names_en'])
        pts = []
        for fr in k['frames']:
            x, y, w, h = fr['bbox']
            top, bot = ((x + w / 2) * geo.W, y * geo.H), ((x + w / 2) * geo.W, (y + h) * geo.H)
            r = locate(top, bot, mu, sd, cam)
            b = math.radians(r['bearing'])
            lat, lon = geo.enu_to_latlon(r['d'] * math.sin(b), r['d'] * math.cos(b), cam['lat'], cam['lon'])
            pts.append(dict(frame=fr['frame_index'], t=fr['frame_index'] / 2, score=fr['score'], bbox=fr['bbox'],
                            lat=round(lat, 7), lon=round(lon, 7), **{k2: (round(v, 2) if isinstance(v, float) else v) for k2, v in r.items()}))
        clips.append(dict(id=k['event_id'][:8], serial=k['device_serial'], time=k['event_time_local'], video=f"{D}/{k['video']}",
                          species=label, height_m=round(mu, 2), taxa=k['taxa_names_en'], points=pts))
        ds = sorted(q['d'] for q in pts)
        print(f"{k['device_serial'][-3:]} {k['event_time_local'][:16]} {label:22} n={len(pts):3} dist median {ds[len(ds)//2]:.1f} m  range {ds[0]:.0f}-{ds[-1]:.0f} m")
    cams = [dict(serial=s, lat=c['lat'], lon=c['lon'], heading=c['heading'], height=c['height'], pitch=c['pitch']) for s, c in calib.items()]
    with open('positions.js', 'w') as f:
        f.write('const DATA = ' + json.dumps(dict(cameras=cams, clips=clips)) + ';\n')
    print('wrote positions.js')
