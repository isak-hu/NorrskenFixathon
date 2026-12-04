"""Draw the map into the camera: ground distance rings + compass bearings + boxes, using calib.json.
Usage: python overlay.py [serial-suffix]   -> out/overlay_<serial>.jpg (one per clip's first frame with boxes)
"""
import sys, json, glob, math
import cv2, numpy as np
import geo

D = 'flox_challenge_a_pixel_to_gps'
RINGS = [(5, (0, 140, 255)), (10, (0, 200, 255)), (25, (0, 255, 255)), (50, (0, 255, 0)), (100, (255, 200, 0)), (200, (255, 0, 255))]


def draw(img, cam, boxes=()):
    for d, col in RINGS:
        pts = [p for b in np.arange(0, 360, 0.5) if (p := geo.world_to_pixel(d * math.sin(math.radians(b)), d * math.cos(math.radians(b)), 0, cam))]
        pts = [p for p in pts if 0 <= p[0] < geo.W and 0 <= p[1] < geo.H]
        if len(pts) > 1:
            cv2.polylines(img, [np.int32(pts)], False, col, 2)
            mid = min(pts, key=lambda p: abs(p[0] - geo.CX))
            cv2.putText(img, f'{d} m', (int(mid[0]) + 6, int(mid[1]) - 6), 0, 0.9, col, 2)
    for b in range(0, 360, 15):
        pts = [p for d in np.geomspace(2, 400, 60) if (p := geo.world_to_pixel(d * math.sin(math.radians(b)), d * math.cos(math.radians(b)), 0, cam))]
        pts = [p for p in pts if 0 <= p[0] < geo.W and 0 <= p[1] < geo.H]
        if len(pts) > 1:
            cv2.polylines(img, [np.int32(pts)], False, (255, 255, 255), 1)
            cv2.putText(img, f'{b}', (int(pts[0][0]) - 15, int(pts[0][1]) - 8), 0, 0.7, (255, 255, 255), 2)
    for x, y, w, h in boxes:
        cv2.rectangle(img, (int(x * geo.W), int(y * geo.H)), (int((x + w) * geo.W), int((y + h) * geo.H)), (0, 0, 255), 2)
    return img


if __name__ == '__main__':
    calib = json.load(open('calib.json'))
    want = sys.argv[1] if len(sys.argv) > 1 else ''
    for serial, cam in calib.items():
        if not serial.endswith(want):
            continue
        det = json.load(open(sorted(glob.glob(f'{D}/detections/*/{serial}*/*.json'))[0]))
        fr = det['frames'][0]
        cap = cv2.VideoCapture(f"{D}/{det['video']}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, fr['frame_index'])
        _, img = cap.read()
        boxes = [f['bbox'] for f in det['frames'] if f['frame_index'] == fr['frame_index']]
        cv2.imwrite(f'out/overlay_{serial}.jpg', cv2.resize(draw(img, cam, boxes), (1280, 720)))
        print('wrote', f'out/overlay_{serial}.jpg')
