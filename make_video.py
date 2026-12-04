"""Step 3: demo videos - camera view (boxes, species, range, bearing) next to a live map of estimated positions."""
import sys, numpy as np, cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from pix2gps.pipeline import *; from pix2gps.geo import *
det, calib, lenses, cams = build(); tracks = track(det); mot = {k: motion(t) for k, t in tracks.items()}
CLIPS = sys.argv[1:] or ["1b9933d6", "2ac6d215", "7bd43634"]
ev = {e["id8"]: e for e in load_events()}
for clip in CLIPS:
    e = ev[clip]; cam = e["device_serial"][-6:]; c = cams[cam]
    D = [d for d in det if d["clip"] == clip and d["p_notanimal"] < 0.5 and d["score"] > 0.5]
    half = 1.3 * max(max(abs(d["E"]), abs(d["N"])) for d in D) + 5
    sat, ext = satellite_mosaic(c["camera_lat"], c["camera_lon"], half_m=half + 40, z=18)
    cap = cv2.VideoCapture(video_path(e)); vw = None; tids = sorted({d["track"] for d in D}); col = {t: plt.cm.tab10(i % 10) for i, t in enumerate(tids)}
    for fi in range(60):
        ok, img = cap.read()
        if not ok: break
        shown = [d for d in D if d["frame"] <= fi and fi - d["frame"] < 4]
        for d in shown:
            x, y, w, h = map(int, d["box"]); bgr = tuple(int(255 * v) for v in col[d["track"]][2::-1])
            cv2.rectangle(img, (x, y), (x + w, y + h), bgr, 3)
            txt = f"{d['label']}  {d['R']:.0f} m  {d['bearing']:.0f} deg" if d["box"][3] > 60 else f"{d['R']:.0f} m"
            cv2.putText(img, txt, (x, max(30, y - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5); cv2.putText(img, txt, (x, max(30, y - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, bgr, 2)
        cv2.putText(img, f"cam {cam[-3:]}  {e['event_time_local'][:19]}  t={fi/2:.1f}s", (30, 1050), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        fig, ax = plt.subplots(figsize=(5.4, 5.4), dpi=100); ax.imshow(sat, extent=ext)
        yaw = c["camera_heading_deg"]
        for dd in (-55, 55):
            dx, dy = bearing_to_en(yaw + dd, half * 2); ax.plot([0, dx], [0, dy], c="cyan", lw=1)
        ax.plot(0, 0, "r*", ms=15, mec="k")
        for t in tids:
            P = [d for d in D if d["track"] == t and d["frame"] <= fi]
            if not P: continue
            ax.plot([d["E"] for d in P], [d["N"] for d in P], "-", c=col[t], lw=1.5)
            last = P[-1]
            ax.add_patch(Ellipse((last["E"], last["N"]), 2 * last["sig_rad"], 2 * last["sig_tan"], angle=90 - last["bearing"], fc=col[t], alpha=0.25))
            ax.plot(last["E"], last["N"], "o", c=col[t], mec="k", ms=7)
            m = mot.get(t)
            if m and m["significant"] and len(P) > 3:
                dx, dy = bearing_to_en(m["heading"], max(2, half * 0.15)); ax.annotate("", (last["E"] + dx, last["N"] + dy), (last["E"], last["N"]), arrowprops=dict(arrowstyle="-|>", color="w", lw=2))
        ax.set_xlim(-half, half); ax.set_ylim(-half, half); ax.set_title(f"Estimated positions (m from camera), 1σ ellipses", fontsize=9); ax.tick_params(labelsize=7)
        fig.tight_layout(); fig.canvas.draw(); m_img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[..., :3], cv2.COLOR_RGB2BGR); plt.close(fig)
        m_img = cv2.resize(m_img, (1080, 1080)); frame = np.hstack([img, m_img])
        frame = cv2.resize(frame, (frame.shape[1] * 2 // 3, frame.shape[0] * 2 // 3))
        if vw is None: vw = cv2.VideoWriter(f"out/demo_{clip}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 4, (frame.shape[1], frame.shape[0]))
        vw.write(frame); vw.write(frame)        # 2 fps source -> 4 fps file, real time
        if fi == 40: cv2.imwrite(f"out/demo_{clip}_f40.jpg", frame)
    vw.release(); print("wrote out/demo_%s.mp4" % clip)
