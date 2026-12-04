# Mock: project ground-plane distance rings + bearing lines into the field camera's fisheye frame.
# ponytail: h, pitch, f, centre are eyeballed guesses, not calibrated.
import sys, json, glob, math, cv2, numpy as np
D = '/Users/sahibkazimli/fixathon26/NorrskenFixathon/flox_challenge_a_pixel_to_gps'
H_CAM, PITCH, CX, CY, F = float(sys.argv[1]), math.radians(float(sys.argv[2])), 997, int(sys.argv[4]), 540  # f = 848px radius / (pi/2)
HDG = 90

def project(b_deg, d):
    """ground point at compass bearing b, distance d -> pixel (equidistant fisheye)"""
    a = math.radians(b_deg - HDG)
    X, Y, Z = d*math.sin(a), H_CAM, d*math.cos(a)          # camera frame: x right, y down, z forward (level)
    Y, Z = Y*math.cos(PITCH) - Z*math.sin(PITCH), Y*math.sin(PITCH) + Z*math.cos(PITCH)  # tilt down by PITCH
    th = math.atan2(math.hypot(X, Y), Z)
    if th > math.radians(88): return None
    ph = math.atan2(Y, X)
    return int(CX + F*th*math.cos(ph)), int(CY + F*th*math.sin(ph))

cap = cv2.VideoCapture(f'{D}/videos/sattra_gard_field/EDGE-001-000068_hdg090/20261103T111721Z_0de7cda7.mp4'); _, img = cap.read()
for d, col in [(10, (0,200,255)), (25, (0,255,255)), (50, (0,255,0)), (100, (255,200,0)), (200, (255,0,255))]:
    pts = [p for b in np.arange(5, 176, 1) if (p := project(b, d))]
    cv2.polylines(img, [np.array(pts)], False, col, 3)
    if (p := project(HDG, d)): cv2.putText(img, f'{d} m', (p[0]+8, p[1]-6), 0, 1.0, col, 3)
for b in range(30, 151, 20):
    pts = [p for d in np.geomspace(3, 400, 80) if (p := project(b, d))]
    cv2.polylines(img, [np.array(pts)], False, (255,255,255), 1)
    if pts: cv2.putText(img, f'{b}', (pts[0][0]-20, pts[0][1]-10), 0, .9, (255,255,255), 2)
cv2.imwrite(sys.argv[3], cv2.resize(img, (1280, 720)))
