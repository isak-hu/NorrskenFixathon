"""Step 1: BioCLIP species probabilities for every detection crop -> data/species.json"""
import json, sys, numpy as np, cv2
from pix2gps.data import *; from pix2gps.bio import BioClip
bc = BioClip(); out = {}
for e in load_events():
    fr = load_detections(e); cap = cv2.VideoCapture(video_path(e)); crops = []; meta = []
    for i, d in enumerate(fr):
        cap.set(cv2.CAP_PROP_POS_FRAMES, d["frame_index"]); ok, img = cap.read()
        crops.append(bc.crop(img, bbox_px(d["bbox"]))); meta.append(i)
    P = bc.probs(crops); names = bc.sci + ["(not an animal)"]
    out[e["id8"]] = dict(names=names, probs=P.tolist(), edge_taxa=e["taxa_names_en"], cam=e["device_serial"][-3:])
    m = P.mean(0); top = np.argsort(-m)[:3]
    print(e["device_serial"][-3:], e["id8"], "edge:", e["taxa_names_en"][:3], "| BioCLIP:", [(names[j], round(float(m[j]), 2)) for j in top], flush=True)
json.dump(out, open("data/species.json", "w"))
