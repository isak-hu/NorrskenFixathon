"""Step 3: demo videos - camera view (boxes, species, range, bearing) next to a live map of estimated positions.
Field camera 068: green line = tree line from the Lantmäteriet orthophoto, projected into the camera, with its true distance;
map panel = Lantmäteriet orthophoto (SWEREF 99 TM grid)."""
import sys, json, numpy as np, cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from pix2gps.pipeline import *; from pix2gps.geo import *
from pix2gps.landmark import ortho, TO_TM

det, calib, lenses, cams = build(); tracks = track(det); mot = {k: motion(t) for k, t in tracks.items()}
CLIPS = sys.argv[1:] or ["1b9933d6", "2ac6d215", "7bd43634"]
ev = {e["id8"]: e for e in load_events()}
GREEN = (60, 255, 60)

def treeline_overlay(cam):
    """map tree line -> pixel polyline + labelled ticks (true distance), using the final calibration."""
    tl = json.load(open("data/lm/treeline_068.json"))["points"]; f = calib[cam]; L = lenses[cam]
    M = cam_to_world(cams[cam]["camera_heading_deg"], f["pitch"], f["roll"])
    P = []
    for t in tl:
        d = M.T @ np.array([t["E"], t["N"], t["z_rel"] - f["h"]]); d /= np.linalg.norm(d); P.append(L.ray_to_pix(d))
    P = np.array(P)
    keep = np.hypot(P[:, 0] - L.cx, P[:, 1] - L.cy) < 0.95 * L.r          # inside the fisheye image circle only
    P = P[keep]; tl = [t for t, k in zip(tl, keep) if k]; ticks = []
    for b in (45, 60, 75, 90, 105, 120):
        i = int(np.argmin([abs(t["bearing"] - b) for t in tl]))
        if abs(tl[i]["bearing"] - b) < 1.0: ticks.append((P[i], tl[i]["dist_m"], b))
    return P, ticks, tl

def draw_treeline(img, P, ticks):
    cv2.polylines(img, [P.astype(np.int32).reshape(-1, 1, 2)], False, (0, 0, 0), 7)
    cv2.polylines(img, [P.astype(np.int32).reshape(-1, 1, 2)], False, GREEN, 3)
    for (u, v), D, b in ticks:
        u, v = int(u), int(v); cv2.line(img, (u, v), (u, v - 34), GREEN, 2)
        txt = f"{D:.0f} m"
        cv2.putText(img, txt, (u - 30, v - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 0), 5); cv2.putText(img, txt, (u - 30, v - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.85, GREEN, 2)
    lbl = "green: tree line from Lantmateriet orthophoto - true distance"
    cv2.putText(img, lbl, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 0), 5); cv2.putText(img, lbl, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.95, GREEN, 2)

def to_grid(cam, E, N):
    """local true East/North (m) -> SWEREF 99 TM metres relative to the camera (the orthophoto's grid)."""
    c = cams[cam]; X0, Y0 = TO_TM.transform(c["camera_lon"], c["camera_lat"])
    la, lo = en_to_ll(np.asarray(E), np.asarray(N), c["camera_lat"], c["camera_lon"]); X, Y = TO_TM.transform(lo, la)
    return np.asarray(X) - X0, np.asarray(Y) - Y0

for clip in CLIPS:
    e = ev[clip]; cam = e["device_serial"][-6:]; c = cams[cam]; field = cam == "000068"
    D = [d for d in det if d["clip"] == clip and d["p_notanimal"] < 0.5 and d["score"] > 0.5]
    if field:   # Lantmäteriet orthophoto, grid metres relative to camera
        img_o, mo = ortho(cam, c["camera_lat"], c["camera_lon"]); X0, Y0 = mo["cam"]; x0, y0, x1, y1 = mo["bbox"]
        bg, ext = cv2.cvtColor(img_o, cv2.COLOR_BGR2RGB), [x0 - X0, x1 - X0, y0 - Y0, y1 - Y0]
        P_tl, ticks, tl = treeline_overlay(cam); tgx, tgy = to_grid(cam, [t["E"] for t in tl], [t["N"] for t in tl])
        xlim, ylim = (-25, 330), (-175, 180); xy = lambda E, N: to_grid(cam, E, N)
        tag = "Lantmäteriet orthophoto, SWEREF 99 TM (m from camera)"
    else:
        half = 1.3 * max(max(abs(d["E"]), abs(d["N"])) for d in D) + 5
        bg, ext = satellite_mosaic(c["camera_lat"], c["camera_lon"], half_m=half + 40, z=18)
        xlim = ylim = (-half, half); xy = lambda E, N: (np.asarray(E), np.asarray(N)); tag = "Esri imagery (m from camera)"
    cap = cv2.VideoCapture(video_path(e)); vw = None; tids = sorted({d["track"] for d in D}); col = {t: plt.cm.tab10(i % 10) for i, t in enumerate(tids)}
    for fi in range(60):
        ok, img = cap.read()
        if not ok: break
        if field: draw_treeline(img, P_tl, ticks)
        shown = [d for d in D if d["frame"] <= fi and fi - d["frame"] < 4]
        for d in shown:
            x, y, w, h = map(int, d["box"]); bgr = tuple(int(255 * v) for v in col[d["track"]][2::-1])
            cv2.rectangle(img, (x, y), (x + w, y + h), bgr, 3)
            txt = f"{d['label']}  {d['R']:.0f} m  {d['bearing']:.0f} deg" if d["box"][3] > 60 else f"{d['R']:.0f} m"
            ty = y + h + 30 if field else max(30, y - 12)       # field: label below the box, the tree line labels sit above
            cv2.putText(img, txt, (x - 10, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5); cv2.putText(img, txt, (x - 10, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.9, bgr, 2)
        cv2.putText(img, f"cam {cam[-3:]}  {e['event_time_local'][:19]}  t={fi/2:.1f}s", (30, 1050), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        fig, ax = plt.subplots(figsize=(5.4, 5.4), dpi=100); ax.imshow(bg, extent=ext)
        yaw = c["camera_heading_deg"]
        for dd in (-55, 55):
            ex, ny = bearing_to_en(yaw + dd, 600); gx, gy = xy([0, ex], [0, ny]); ax.plot(gx, gy, c="cyan", lw=1)
        ax.plot(0, 0, "r*", ms=15, mec="k")
        if field:
            ax.plot(tgx, tgy, "-", c="lime", lw=2.2)
            for (_, Dt, b) in ticks:
                ex, ny = bearing_to_en(b, Dt); gx, gy = xy(ex, ny); ax.plot([0, gx], [0, gy], ":", c="lime", lw=0.8)
                ax.text(gx + 4, gy, f"{Dt:.0f} m", color="lime", fontsize=7, weight="bold")
        for t in tids:
            P = [d for d in D if d["track"] == t and d["frame"] <= fi]
            if not P: continue
            gx, gy = xy([d["E"] for d in P], [d["N"] for d in P]); ax.plot(gx, gy, "-", c=col[t], lw=1.5)
            last = P[-1]; lx, ly = xy(last["E"], last["N"])
            ax.add_patch(Ellipse((lx, ly), 2 * last["sig_rad"], 2 * last["sig_tan"], angle=90 - last["bearing"], fc=col[t], alpha=0.3))
            ax.plot(lx, ly, "o", c=col[t], mec="k", ms=6)
            m = mot.get(t)
            if m and m["significant"] and len(P) > 3:
                dx, dy = bearing_to_en(m["heading"], max(2, (xlim[1] - xlim[0]) * 0.07))
                ax.annotate("", (lx + dx, ly + dy), (lx, ly), arrowprops=dict(arrowstyle="-|>", color="w", lw=2))
        ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_title(f"Estimated positions, 1σ ellipses\n{tag}", fontsize=8); ax.tick_params(labelsize=7)
        fig.tight_layout(); fig.canvas.draw(); m_img = cv2.cvtColor(np.asarray(fig.canvas.buffer_rgba())[..., :3], cv2.COLOR_RGB2BGR); plt.close(fig)
        m_img = cv2.resize(m_img, (1080, 1080)); frame = np.hstack([img, m_img])
        frame = cv2.resize(frame, (frame.shape[1] * 2 // 3, frame.shape[0] * 2 // 3))
        if vw is None: vw = cv2.VideoWriter(f"out/demo_{clip}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 4, (frame.shape[1], frame.shape[0]))
        vw.write(frame); vw.write(frame)        # 2 fps source -> 4 fps file, real time
        if fi == 40: cv2.imwrite(f"out/demo_{clip}_f40.jpg", frame)
    vw.release(); print("wrote out/demo_%s.mp4" % clip)
