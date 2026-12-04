"""Pixel <-> ground geometry for Flox fisheye cameras.

Frames: camera x right, y down, z forward.  World ENU in metres, origin on the ground below the camera.
Lens: equidistant fisheye, r = f * theta.  FOV 110 deg (Flox) across the visible circle (radius ~848 px).
"""
import math
import numpy as np

W, H = 1920, 1080
F = 848 / math.radians(55)  # ~883 px/rad
CX, CY = 998, 540           # ponytail: cy unmeasurable from the soft vignette; pitch absorbs the error
EARTH_R = 6371000.0


def rotation(heading_deg, pitch_deg, roll_deg=0.0):
    """Columns = camera right, down, forward as world ENU vectors. pitch > 0 tilts the lens down."""
    h, p, r = map(math.radians, (heading_deg, pitch_deg, roll_deg))
    fwd = np.array([math.sin(h), math.cos(h), 0.0])
    right = np.array([math.cos(h), -math.sin(h), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    fwd, down = fwd * math.cos(p) + down * math.sin(p), down * math.cos(p) - fwd * math.sin(p)
    right, down = right * math.cos(r) + down * math.sin(r), down * math.cos(r) - right * math.sin(r)
    return np.column_stack([right, down, fwd])


def pixel_to_ray(u, v, cam):
    """Pixel -> unit ray in world ENU."""
    dx, dy = u - cam.get('cx', CX), v - cam.get('cy', CY)
    th = math.hypot(dx, dy) / cam.get('f', F)
    ph = math.atan2(dy, dx)
    c = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
    return rotation(cam['heading'], cam['pitch'], cam.get('roll', 0)) @ c


def world_to_pixel(e, n, u_up, cam):
    """World ENU point (metres from the ground point below the camera) -> pixel, or None if behind the lens."""
    d = rotation(cam['heading'], cam['pitch'], cam.get('roll', 0)).T @ np.array([e, n, u_up - cam['height']])
    th = math.atan2(math.hypot(d[0], d[1]), d[2])
    if th > math.radians(89):
        return None
    ph = math.atan2(d[1], d[0])
    f = cam.get('f', F)
    return cam.get('cx', CX) + f * th * math.cos(ph), cam.get('cy', CY) + f * th * math.sin(ph)


def ground_hit(u, v, cam):
    """Where the pixel's ray meets flat ground: (east, north) or None if at/above the horizon."""
    d = pixel_to_ray(u, v, cam)
    if d[2] > -1e-4:
        return None
    t = cam['height'] / -d[2]
    return t * d[0], t * d[1]


def bearing_deg(u, v, cam):
    d = pixel_to_ray(u, v, cam)
    return math.degrees(math.atan2(d[0], d[1])) % 360


def size_distance(top_uv, bottom_uv, real_height_m, cam):
    """Distance from angular size: angle between rays through box top and bottom. Works anywhere in a fisheye."""
    a, b = pixel_to_ray(*top_uv, cam), pixel_to_ray(*bottom_uv, cam)
    ang = math.acos(max(-1.0, min(1.0, float(a @ b))))
    return real_height_m / (2 * math.tan(ang / 2)) if ang > 0 else math.inf


def enu_to_latlon(e, n, lat0, lon0):
    # ponytail: flat-earth offset, fine for < 1 km
    return lat0 + math.degrees(n / EARTH_R), lon0 + math.degrees(e / (EARTH_R * math.cos(math.radians(lat0))))


def latlon_to_enu(lat, lon, lat0, lon0):
    return (math.radians(lon - lon0) * EARTH_R * math.cos(math.radians(lat0)), math.radians(lat - lat0) * EARTH_R)


if __name__ == '__main__':
    cam = dict(heading=90, pitch=6, roll=1, height=1.5)
    # round trip: ground point -> pixel -> ground point
    for e, n in [(30, 0), (20, 10), (60, -25), (8, 3)]:
        uv = world_to_pixel(e, n, 0, cam)
        g = ground_hit(*uv, cam)
        assert abs(g[0] - e) < 1e-6 and abs(g[1] - n) < 1e-6, (e, n, g)
        assert abs(bearing_deg(*uv, cam) - math.degrees(math.atan2(e, n)) % 360) < 1e-6
    # size distance: a 1 m tall pole 25 m away, straight ahead
    top, bot = world_to_pixel(25, 0, 1.0, cam), world_to_pixel(25, 0, 0.0, cam)
    d = size_distance(top, bot, 1.0, cam)
    assert abs(d - 25) < 0.1, d  # slant vs horizontal differs a few cm
    # centre pixel looks along heading, tilted down by pitch
    r = pixel_to_ray(CX, CY, cam)
    assert abs(math.degrees(math.atan2(r[0], r[1])) - 90) < 1e-6 and abs(math.degrees(math.asin(-r[2])) - 6) < 1e-6
    lat, lon = enu_to_latlon(100, 50, 59.4, 17.4)
    assert all(abs(a - b) < 1e-6 for a, b in zip(latlon_to_enu(lat, lon, 59.4, 17.4), (100, 50)))
    print('geo ok')
