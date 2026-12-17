"""Core tracking logic (notebook theke neya, app-e use korar moto function kora)."""
import json
import os
import shutil
import subprocess
from collections import deque
from dataclasses import dataclass, asdict

import cv2
import numpy as np
from ultralytics import YOLO

_MODEL_CACHE = {}


def _ffmpeg_exe():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


@dataclass
class Settings:
    model_name: str = "yolo11m-pose.pt"   # fast: yolo11n-pose.pt | accurate: yolo11l-pose.pt
    conf: float = 0.35
    imgsz: int = 960
    vid_stride: int = 1
    move_thresh: float = 0.006
    window_sec: float = 1.0
    min_seen_sec: float = 2.0
    kp_conf: float = 0.5


def hms(sec):
    sec = int(round(sec))
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def color_for(pid):
    rng = np.random.RandomState(pid * 7 + 3)
    return tuple(int(x) for x in rng.randint(60, 255, 3))


def get_model(name):
    if name not in _MODEL_CACHE:
        _MODEL_CACHE[name] = YOLO(name)
    return _MODEL_CACHE[name]


class PersonStat:
    def __init__(self, t, win):
        self.first_t = t
        self.last_t = t
        self.frames = 0
        self.work_time = 0.0
        self.prev = {"L": None, "R": None}
        self.dist_px = {"L": 0.0, "R": 0.0}
        self.dist_norm = {"L": 0.0, "R": 0.0}
        self.motion = deque(maxlen=win)
        self.trail = {"L": deque(maxlen=25), "R": deque(maxlen=25)}
        self.active = False
        self.timeline = []


def work_segments(timeline, dt, merge_gap=1.0):
    segs, start, last = [], None, None
    for t, a in timeline:
        if a:
            if start is None:
                start = t
            elif t - last > merge_gap:
                segs.append([start, last + dt])
                start = t
            last = t
    if start is not None:
        segs.append([start, last + dt])
    return [{"start_sec": round(a, 2), "end_sec": round(b, 2),
             "start": hms(a), "end": hms(b)} for a, b in segs]


def _tracker_yaml(path):
    with open(path, "w") as f:
        f.write(
            "tracker_type: bytetrack\n"
            "track_high_thresh: 0.25\n"
            "track_low_thresh: 0.1\n"
            "new_track_thresh: 0.25\n"
            "track_buffer: 90\n"
            "match_thresh: 0.8\n"
            "fuse_score: True\n"
        )


def process_video(video_path, out_dir, settings=None, progress_cb=None):
    """Returns (annotated_video_path, report_dict)."""
    s_ = settings or Settings()
    os.makedirs(out_dir, exist_ok=True)
    tracker_cfg = os.path.join(out_dir, "custom_bytetrack.yaml")
    _tracker_yaml(tracker_cfg)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W, H = int(cap.get(3)), int(cap.get(4))
    total_frames = int(cap.get(7))
    cap.release()

    dt = s_.vid_stride / fps
    out_fps = fps / s_.vid_stride
    win = max(1, int(s_.window_sec * out_fps))
    raw_path = os.path.join(out_dir, "raw_out.mp4")
    final_path = os.path.join(out_dir, "output_tracked.mp4")
    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W, H))

    model = get_model(s_.model_name)
    stats = {}
    per_sec, heat = {}, []

    results = model.track(
        source=video_path, stream=True, persist=True,
        tracker=tracker_cfg, conf=s_.conf, imgsz=s_.imgsz,
        classes=[0], vid_stride=s_.vid_stride, verbose=False,
    )

    n_steps = max(1, total_frames // s_.vid_stride)
    for i, r in enumerate(results):
        t = i * dt
        frame = r.plot(boxes=False, labels=False)
        seen = set()

        if r.boxes is not None and r.boxes.id is not None and r.keypoints is not None:
            ids = r.boxes.id.int().cpu().tolist()
            boxes = r.boxes.xyxy.cpu().numpy()
            kxy = r.keypoints.xy.cpu().numpy()
            kcf = (r.keypoints.conf.cpu().numpy()
                   if r.keypoints.conf is not None else np.ones(kxy.shape[:2]))

            for pid, box, kp, kc in zip(ids, boxes, kxy, kcf):
                seen.add(pid)
                x1, y1, x2, y2 = [int(v) for v in box]
                bh = max(y2 - y1, 1)
                s = stats.setdefault(pid, PersonStat(t, win))
                s.last_t = t + dt
                s.frames += 1

                frame_motion = 0.0
                for side, idx in (("L", 9), ("R", 10)):
                    if kc[idx] > s_.kp_conf:
                        p = kp[idx]
                        if s.prev[side] is not None:
                            d = float(np.linalg.norm(p - s.prev[side]))
                            s.dist_px[side] += d
                            s.dist_norm[side] += d / bh
                            if i % 2 == 0 and d / bh > s_.move_thresh:
                                heat.append((int(p[0]), int(p[1])))
                            frame_motion += d / bh
                        s.prev[side] = p
                        s.trail[side].append((int(p[0]), int(p[1])))
                    else:
                        s.prev[side] = None

                s.motion.append(frame_motion)
                s.active = (sum(s.motion) / len(s.motion)) > s_.move_thresh
                if s.active:
                    s.work_time += dt
                s.timeline.append((round(t, 2), s.active))

                col = color_for(pid)
                status_col = (0, 200, 0) if s.active else (0, 0, 220)
                cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
                for side in ("L", "R"):
                    pts = np.array(s.trail[side], dtype=np.int32)
                    if len(pts) > 1:
                        cv2.polylines(frame, [pts], False, col, 2)
                    if len(pts) > 0:
                        cv2.circle(frame, tuple(int(v) for v in pts[-1]), 6, (0, 255, 255), -1)
                label = f"ID{pid} {'WORKING' if s.active else 'IDLE'} {hms(s.work_time)}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, max(y1 - th - 10, 0)),
                              (x1 + tw + 6, max(y1, th + 10)), status_col, -1)
                cv2.putText(frame, label, (x1 + 3, max(y1 - 5, th + 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        for pid, s in stats.items():
            if pid not in seen:
                s.prev = {"L": None, "R": None}
                s.motion.clear()
                s.active = False

        n_work = sum(1 for pid in seen if stats[pid].active)
        ps = per_sec.setdefault(int(t), [0, 0, 0])
        ps[0] += len(seen); ps[1] += n_work; ps[2] += 1

        cv2.putText(frame, f"Time {hms(t)}  People: {len(seen)}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
        writer.write(frame)

        if progress_cb and i % 5 == 0:
            progress_cb(min(1.0, (i + 1) / n_steps))

    writer.release()
    if progress_cb:
        progress_cb(1.0)

    # browser-friendly H.264
    ff = _ffmpeg_exe()
    if ff:
        subprocess.run(
            [ff, "-y", "-loglevel", "error", "-i", raw_path, "-vcodec", "libx264",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", final_path],
            check=True,
        )
        os.remove(raw_path)
    else:
        os.replace(raw_path, final_path)

    cap = cv2.VideoCapture(video_path)
    ok, f0 = cap.read()
    cap.release()
    if ok:
        cv2.imwrite(os.path.join(out_dir, "frame0.jpg"), f0)

    people = []
    for pid, s in sorted(stats.items()):
        present = s.frames * dt
        if present < s_.min_seen_sec:
            continue
        work = s.work_time
        people.append({
            "person_id": pid,
            "first_seen_sec": round(s.first_t, 2),
            "last_seen_sec": round(s.last_t, 2),
            "present_time_sec": round(present, 2),
            "present_time": hms(present),
            "working_time_sec": round(work, 2),
            "working_time": hms(work),
            "idle_time_sec": round(present - work, 2),
            "idle_time": hms(present - work),
            "working_percent": round(100 * work / present, 1),
            "hand_movement": {
                "left_total_px": round(s.dist_px["L"], 1),
                "right_total_px": round(s.dist_px["R"], 1),
                "left_total_normalized": round(s.dist_norm["L"], 3),
                "right_total_normalized": round(s.dist_norm["R"], 3),
                "avg_normalized_per_sec": round(
                    (s.dist_norm["L"] + s.dist_norm["R"]) / present, 4),
            },
            "working_segments": work_segments(s.timeline, dt),
        })

    report = {
        "video": {"file": os.path.basename(video_path), "fps": round(fps, 2),
                  "width": W, "height": H,
                  "duration_sec": round(total_frames / fps, 2)},
        "settings": {"model": s_.model_name, "move_thresh": s_.move_thresh,
                     "window_sec": s_.window_sec, "vid_stride": s_.vid_stride},
        "total_people": len(people),
        "people": people,
        "analytics": {
            "per_second": [{"t": k, "people": round(v[0] / v[2], 1),
                            "working": round(v[1] / v[2], 1)}
                           for k, v in sorted(per_sec.items())],
            "heat_points": heat[::max(1, len(heat) // 6000)],
        },
    }
    with open(os.path.join(out_dir, "output_report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return final_path, report
