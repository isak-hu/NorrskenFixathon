"""Load Flox clips: camera metadata, per-frame detections, video frames."""
import json, glob, os
import cv2
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "flox_challenge_a_pixel_to_gps")
W, H = 1920, 1080

def load_events():
    ev = [json.loads(l) for l in open(os.path.join(ROOT, "events.jsonl"))]
    ev.sort(key=lambda e: (e["device_serial"], e["event_time_utc"]))
    for e in ev:
        e["id8"] = e["event_id"][:8]
    return ev

def load_detections(e):
    d = json.load(open(os.path.join(ROOT, e["detections"])))
    return d["frames"]

def video_path(e):
    return os.path.join(ROOT, e["video"])

def read_frame(e, frame_index):
    c = cv2.VideoCapture(video_path(e)); c.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, f = c.read(); c.release()
    return f if ok else None

def bbox_px(b):
    x, y, w, h = b
    return x * W, y * H, w * W, h * H
