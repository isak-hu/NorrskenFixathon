"""Animal keypoints for every detection with ViTPose++ (AP-10K head: 17 animal keypoints). Cached to data/pose.json.
Model: usyd-community/vitpose-plus-base (downloads ~400 MB on first run).
"""
import json, os
import cv2, numpy as np, torch
from PIL import Image
from transformers import AutoProcessor, VitPoseForPoseEstimation
from pix2gps.data import load_events, load_detections, video_path, bbox_px

AP10K = 3  # ViTPose++ dataset index for AP-10K (animal pose)
# AP-10K order: 0 L_eye 1 R_eye 2 nose 3 neck 4 tail_root 5 L_shoulder 6 L_elbow 7 L_front_paw 8 R_shoulder 9 R_elbow
#               10 R_front_paw 11 L_hip 12 L_knee 13 L_back_paw 14 R_hip 15 R_knee 16 R_back_paw


def main():
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    proc = AutoProcessor.from_pretrained('usyd-community/vitpose-plus-base')
    model = VitPoseForPoseEstimation.from_pretrained('usyd-community/vitpose-plus-base').to(dev).eval()
    out, i = {}, 0
    for e in load_events():  # same order as pipeline.build() -> same detection index
        cap = cv2.VideoCapture(video_path(e))
        for d in load_detections(e):
            cap.set(cv2.CAP_PROP_POS_FRAMES, d['frame_index'])
            ok, img = cap.read()
            box = list(bbox_px(d['bbox']))
            inp = proc(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), boxes=[[box]], return_tensors='pt').to(dev)
            with torch.no_grad():
                res = proc.post_process_pose_estimation(model(**inp, dataset_index=torch.tensor([AP10K], device=dev)), boxes=[[box]])[0][0]
            out[i] = dict(kp=np.round(res['keypoints'].cpu().numpy(), 1).tolist(), score=np.round(res['scores'].cpu().numpy(), 3).tolist())
            i += 1
        print(e['id8'], i)
    json.dump(out, open('data/pose.json', 'w'))
    print(f'wrote data/pose.json ({i} detections)')


if __name__ == '__main__':
    main()
