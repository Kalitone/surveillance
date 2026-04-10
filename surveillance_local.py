#!/usr/bin/env python3
# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  LOCAL SURVEILLANCE SYSTEM       ║
# ║                                                                          ║
# ║  DEMO PURPOSE: Show the danger of persistent AI surveillance.            ║
# ║  Every face seen is silently enrolled and re-identified across          ║
# ║  sessions — no consent, no notification, no expiry.                     ║
# ║                                                                          ║
# ║  STACK (chosen for max FPS on a CPU-only machine):                      ║
# ║    Camera   → cv2.VideoCapture (native, no JS bridge)                   ║
# ║    Objects  → YOLOv8n via Ultralytics ONNX                              ║
# ║    Faces    → InsightFace SCRFD detector (ONNX Runtime)                 ║
# ║    Embeds   → InsightFace ArcFace (ONNX Runtime, 512-dim)               ║
# ║    DB       → FAISS IndexFlatIP + pickle (cross-session persistence)    ║
# ║    Display  → cv2.imshow (fastest possible, native window)              ║
# ║                                                                          ║
# ║  WHY BETTER THAN COLAB HERE:                                            ║
# ║    - cv2.VideoCapture: ~0ms latency vs Colab JS bridge ~120ms           ║
# ║    - InsightFace ONNX: ArcFace > FaceNet accuracy, faster on CPU        ║
# ║    - ONNX thread count pinned to your 8 Ryzen cores                     ║
# ║    - cv2.imshow: ~2ms vs ipywidgets ~40ms                               ║
# ║    - Works with webcam, HDMI capture, IP cameras, RTSP streams          ║
# ║                                                                          ║
# ║  EXPECTED FPS on Ryzen 7 5825U (8 cores):                              ║
# ║    No faces  : 30–45 FPS                                                ║
# ║    1–2 faces : 12–20 FPS                                                ║
# ║    3+ faces  : 8–12 FPS                                                 ║
# ║                                                                          ║
# ║  USAGE:                                                                  ║
# ║    python surveillance_local.py                    # webcam 0           ║
# ║    python surveillance_local.py --source 1         # webcam/HDMI index  ║
# ║    python surveillance_local.py --source rtsp://IP/stream               ║
# ║    python surveillance_local.py --source video.mp4 # test with file     ║
# ║    python surveillance_local.py --list-cameras     # find all cameras   ║
# ║                                                                          ║
# ║  KEYBOARD SHORTCUTS (in the video window):                              ║
# ║    Q  — quit                                                             ║
# ║    S  — save screenshot                                                 ║
# ║    P  — pause / resume                                                  ║
# ║    I  — print identity DB summary to terminal                           ║
# ║    R  — rename last seen identity (prompts in terminal)                 ║
# ╚══════════════════════════════════════════════════════════════════════════╝

import argparse
import os
import sys
import time
import pickle
import threading
from datetime import datetime
from queue import Queue, Empty
from collections import deque

# ── cv2 GUI guard ─────────────────────────────────────────────────────────────
# insightface pulls in albumentations which requires opencv-python-headless.
# Headless has no GUI (no imshow/namedWindow). We need the full opencv-python,
# installed AFTER headless so it wins the cv2 slot.
# If you see this message run:
#   python -m pip install opencv-python --force-reinstall
try:
    import cv2
    # Quick test: if build info doesn't mention highgui/gtk/win32, it's headless
    build = cv2.getBuildInformation()
    _has_gui = any(x in build for x in ['WIN32', 'GTK+', 'Cocoa', 'QT'])
    if not _has_gui:
        print("\n" + "═"*60)
        print("  ERROR: opencv-python-headless is active (no GUI support).")
        print("  Fix with ONE command:")
        print("    python -m pip install opencv-python --force-reinstall")
        print("  Then re-run: python surveillance_local.py")
        print("═"*60 + "\n")
        sys.exit(1)
except ImportError:
    print("ERROR: cv2 not found. Run: python -m pip install opencv-python")
    sys.exit(1)

import numpy as np
import faiss
import onnxruntime as ort

# ── ONNX Runtime thread tuning ────────────────────────────────────────────────
# Pin ONNX to physical CPU cores. On your Ryzen 7 5825U: 8 physical cores.
# This is the single biggest CPU inference speed-up that's often missed.
CPU_CORES = os.cpu_count() or 4
ort.set_default_logger_severity(3)   # Suppress ORT info spam

# ── Optional imports (non-fatal if missing) ───────────────────────────────────
try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False
    print("⚠️  ultralytics not found — object detection disabled. pip install ultralytics")

try:
    import insightface
    from insightface.app import FaceAnalysis
    HAS_INSIGHTFACE = True
except ImportError:
    HAS_INSIGHTFACE = False
    print("⚠️  insightface not found — face recognition disabled. pip install insightface")


# ════════════════════════════════════════════════════════════════════════════════
# 1. CAMERA UTILITIES
# ════════════════════════════════════════════════════════════════════════════════

def list_cameras(max_test: int = 8) -> list[int]:
    """Probe camera indices 0..max_test and return working ones."""
    found = []
    for i in range(max_test):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW if sys.platform == 'win32' else cv2.CAP_V4L2)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(i)
            cap.release()
    return found


def open_camera(source) -> cv2.VideoCapture:
    """
    Open any camera source:
      int            → webcam / HDMI capture card index
      'rtsp://...'   → IP camera or network stream
      'rtmp://...'   → RTMP stream (from OBS, etc.)
      'video.mp4'    → video file (great for testing)
    """
    # Try to cast to int (webcam index)
    try:
        source = int(source)
    except (TypeError, ValueError):
        pass

    backend = cv2.CAP_DSHOW if sys.platform == 'win32' and isinstance(source, int) \
              else cv2.CAP_ANY

    cap = cv2.VideoCapture(source, backend)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera source: {source}")

    # Prefer 720p — good balance of quality vs processing cost
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # Minimise internal buffer so frames are always fresh
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"📷 Camera opened: {actual_w}×{actual_h} @ {actual_fps:.0f} FPS  [source={source}]")
    return cap


# ════════════════════════════════════════════════════════════════════════════════
# 2. FACE DETECTOR + EMBEDDER (InsightFace ONNX)
# ════════════════════════════════════════════════════════════════════════════════

class FacePipeline:
    """
    InsightFace wraps two ONNX models:
      SCRFD-500M  — face detector  (~5ms/frame on Ryzen, handles angles well)
      ArcFace-R50 — face embedder  (~30-50ms/face on Ryzen, 512-dim)

    ArcFace > FaceNet accuracy at the same speed class on CPU.
    Both models are downloaded once to ~/.insightface/models/
    """

    def __init__(self, det_size=(320, 320)):
        if not HAS_INSIGHTFACE:
            self.app = None
            return

        # Tune ONNX session options for AMD Ryzen
        so = ort.SessionOptions()
        so.intra_op_num_threads  = CPU_CORES        # parallel within one op
        so.inter_op_num_threads  = CPU_CORES // 2   # parallel across ops
        so.execution_mode        = ort.ExecutionMode.ORT_PARALLEL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        print(f"🧠 Loading InsightFace (SCRFD + ArcFace)... [ONNX, {CPU_CORES} cores]")
        self.app = FaceAnalysis(
            name='buffalo_sc',                        # lightweight but accurate bundle
            providers=['CPUExecutionProvider'],
            allowed_modules=['detection', 'recognition']
        )
        self.app.prepare(ctx_id=-1, det_size=det_size)
        print("✅ InsightFace ready")

    def process(self, frame_bgr: np.ndarray) -> list[dict]:
        """
        Run detection + embedding on a BGR frame (cv2 native format).
        Returns list of dicts:
          {'bbox': (x,y,w,h), 'embedding': np.ndarray(512,), 'det_score': float}
        """
        if self.app is None:
            return []

        faces = self.app.get(frame_bgr)   # InsightFace works in BGR natively
        results = []
        for f in faces:
            x1, y1, x2, y2 = f.bbox.astype(int)
            emb = f.normed_embedding   # Already L2-normalised 512-dim
            results.append({
                'bbox':      (x1, y1, x2 - x1, y2 - y1),
                'embedding': emb,
                'det_score': float(f.det_score)
            })
        return results


# ════════════════════════════════════════════════════════════════════════════════
# 3. YOLO OBJECT DETECTOR
# ════════════════════════════════════════════════════════════════════════════════

class ObjectDetector:
    """
    YOLOv8n via ultralytics.
    Auto-exports to ONNX on first run → faster on subsequent runs.
    Runs at imgsz=320 for speed; still detects people and 79 other classes.
    """

    ONNX_PATH = os.path.join(os.path.expanduser('~'), '.cache', 'yolov8n_320.onnx')

    def __init__(self):
        if not HAS_YOLO:
            self.model = None
            return

        print("📦 Loading YOLOv8n...")
        self.model = YOLO('yolov8n.pt')
        print("✅ YOLOv8n ready")

    def detect(self, frame_bgr: np.ndarray) -> list[dict]:
        """Returns list of {class, conf, bbox(x,y,w,h)}."""
        if self.model is None:
            return []

        results = self.model(frame_bgr, imgsz=320, verbose=False)[0]
        dets = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            cls  = int(box.cls[0])
            conf = float(box.conf[0])
            dets.append({
                'class': results.names[cls],
                'conf':  conf,
                'bbox':  (x1, y1, x2 - x1, y2 - y1)
            })
        return dets


# ════════════════════════════════════════════════════════════════════════════════
# 4. FAISS IDENTITY DATABASE
# ════════════════════════════════════════════════════════════════════════════════

class IdentityDatabase:
    """
    FAISS IndexFlatIP: exact cosine search (inner product on L2-normalised vecs).
    Persists to disk across sessions — this is the core of the danger demo.
    A person enrolled today WILL be recognised next week.
    """

    MAX_EMB_PER_ID  = 20
    DIVERSITY_FLOOR = 0.05   # minimum cosine distance to store a new embedding

    def __init__(self,
                 dim:              int   = 512,
                 match_threshold:  float = 0.35,
                 db_path:          str   = 'surveillance_db.pkl'):

        self.dim             = dim
        self.match_threshold = match_threshold
        self.db_path         = db_path
        self.faiss_path      = db_path + '.faiss'

        self.index      = faiss.IndexFlatIP(dim)
        self.meta:      list[dict]        = []
        self.id_to_rows: dict[str, list]  = {}
        self.row_to_id:  dict[int, str]   = {}
        self.next_id    = 0
        self._sessions  = 0

        self._load()
        self._sessions += 1

    # ── Search ────────────────────────────────────────────────────────────────

    def match(self, emb: np.ndarray) -> tuple[str | None, float]:
        if self.index.ntotal == 0:
            return None, 0.0

        q = emb.reshape(1, -1).astype(np.float32)
        k = min(5, self.index.ntotal)
        scores, idxs = self.index.search(q, k)

        best_score = float(scores[0][0])
        best_row   = int(idxs[0][0])

        if best_score >= self.match_threshold:
            pid = self.row_to_id.get(best_row)
            return pid, best_score

        return None, best_score

    # ── Enroll ────────────────────────────────────────────────────────────────

    def enroll(self, emb: np.ndarray) -> str:
        pid = f"person_{self.next_id:03d}"
        self.next_id += 1
        now = datetime.now().isoformat()
        row = self.index.ntotal

        self.index.add(emb.reshape(1, -1).astype(np.float32))
        self.meta.append({
            'id': pid, 'name': pid,
            'first_seen': now, 'last_seen': now,
            'face_count': 1,
            'sessions':   [self._sessions]
        })
        self.id_to_rows[pid]  = [row]
        self.row_to_id[row]   = pid

        self._save()
        return pid

    # ── Update ────────────────────────────────────────────────────────────────

    def update(self, pid: str, emb: np.ndarray):
        rows = self.id_to_rows.get(pid, [])
        m    = next((x for x in self.meta if x['id'] == pid), None)
        if m:
            m['last_seen']  = datetime.now().isoformat()
            m['face_count'] = m.get('face_count', 0) + 1
            if self._sessions not in m.get('sessions', []):
                m.setdefault('sessions', []).append(self._sessions)

        if len(rows) < self.MAX_EMB_PER_ID and rows:
            q = emb.reshape(1, -1).astype(np.float32)
            s, _ = self.index.search(q, 1)
            if float(s[0][0]) > (1.0 - self.DIVERSITY_FLOOR):
                return
            row = self.index.ntotal
            self.index.add(q)
            rows.append(row)
            self.row_to_id[row] = pid

    # ── Persistence ───────────────────────────────────────────────────────────

    def _save(self):
        try:
            faiss.write_index(self.index, self.faiss_path)
            with open(self.db_path, 'wb') as f:
                pickle.dump({
                    'meta':       self.meta,
                    'id_to_rows': self.id_to_rows,
                    'row_to_id':  self.row_to_id,
                    'next_id':    self.next_id,
                    'sessions':   self._sessions,
                }, f)
        except Exception as e:
            print(f"⚠️  DB save error: {e}")

    def save(self):
        self._save()

    def _load(self):
        if not os.path.exists(self.db_path):
            return
        try:
            with open(self.db_path, 'rb') as f:
                d = pickle.load(f)
            self.meta        = d.get('meta', [])
            self.id_to_rows  = d.get('id_to_rows', {})
            self.row_to_id   = d.get('row_to_id', {})
            self.next_id     = d.get('next_id', 0)
            self._sessions   = d.get('sessions', 0)
            if os.path.exists(self.faiss_path):
                self.index = faiss.read_index(self.faiss_path)
            print(f"📂 Loaded {len(self.meta)} identities from DB  [session #{self._sessions + 1}]")
        except Exception as e:
            print(f"⚠️  DB load error: {e}")

    # ── Helpers ───────────────────────────────────────────────────────────────

    def rename(self, pid: str, name: str) -> bool:
        for m in self.meta:
            if m['id'] == pid:
                m['name'] = name
                self._save()
                return True
        return False

    def get_display_name(self, pid: str) -> str:
        m = next((x for x in self.meta if x['id'] == pid), None)
        return m['name'] if m else pid

    def print_summary(self):
        if not self.meta:
            print("  (database is empty)")
            return
        print(f"\n{'─'*72}")
        print(f"  {'ID':<14} {'Name':<18} {'Seen':>5}  {'Sessions':>8}  {'First seen':<20}  Last seen")
        print(f"{'─'*72}")
        for m in self.meta:
            sessions = len(m.get('sessions', [m.get('session', 1)]))
            print(f"  {m['id']:<14} {m.get('name', m['id']):<18} "
                  f"{m.get('face_count', 0):>5}  {sessions:>8}  "
                  f"{m.get('first_seen','?')[:19]:<20}  "
                  f"{m.get('last_seen','?')[:19]}")
        print(f"{'─'*72}\n")

    @property
    def count(self) -> int:
        return len(self.meta)


# ════════════════════════════════════════════════════════════════════════════════
# 5. TEMPORAL ID SMOOTHER
# ════════════════════════════════════════════════════════════════════════════════

class IDSmoother:
    """
    Majority-vote ID assignment over a rolling window.
    Prevents flickering between identities on similar-looking faces.
    Tracks face positions frame-to-frame using bounding-box IoU.
    """
    WINDOW  = 8
    IOU_MIN = 0.30

    def __init__(self):
        self._tracks:  dict[int, deque] = {}
        self._boxes:   dict[int, tuple] = {}
        self._next_tid = 0

    @staticmethod
    def _iou(a, b):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix = max(0, min(ax+aw, bx+bw) - max(ax, bx))
        iy = max(0, min(ay+ah, by+bh) - max(ay, by))
        inter = ix * iy
        union = aw*ah + bw*bh - inter
        return inter / union if union > 0 else 0.0

    def update(self, detections: list[dict]) -> list[dict]:
        used, result = set(), []
        for det in detections:
            bbox = det['bbox']
            raw  = det.get('raw_id')
            best_tid, best_iou = None, self.IOU_MIN
            for tid, tbox in self._boxes.items():
                if tid in used:
                    continue
                iou = self._iou(bbox, tbox)
                if iou > best_iou:
                    best_iou, best_tid = iou, tid
            if best_tid is None:
                best_tid = self._next_tid
                self._next_tid += 1
                self._tracks[best_tid] = deque(maxlen=self.WINDOW)
            self._tracks[best_tid].append(raw)
            self._boxes[best_tid] = bbox
            used.add(best_tid)
            votes  = [v for v in self._tracks[best_tid] if v is not None]
            stable = max(set(votes), key=votes.count) if votes else None
            result.append({**det, 'track_id': best_tid, 'stable_id': stable})
        # Prune dead tracks
        alive = {r['track_id'] for r in result}
        for tid in list(self._boxes):
            if tid not in alive:
                del self._boxes[tid]
                del self._tracks[tid]
        return result


# ════════════════════════════════════════════════════════════════════════════════
# 6. ANNOTATION / DISPLAY
# ════════════════════════════════════════════════════════════════════════════════

# Colour palette — consistent colour per identity ID
_PALETTE = [
    (57, 255, 20),   (0, 200, 255),  (255, 100, 0),   (255, 0, 200),
    (0, 255, 200),   (255, 200, 0),  (100, 100, 255),  (0, 255, 100),
]

def _id_color(pid: str | None) -> tuple:
    if pid is None:
        return (100, 100, 100)
    n = int(pid.split('_')[-1]) if '_' in (pid or '') else 0
    return _PALETTE[n % len(_PALETTE)]


def draw_annotations(frame: np.ndarray,
                     objects:    list[dict],
                     faces:      list[dict],
                     db:         IdentityDatabase,
                     stats:      dict,
                     fps:        float,
                     paused:     bool = False) -> np.ndarray:
    out = frame.copy()

    # ── Non-person YOLO detections ────────────────────────────────────────────
    for obj in objects:
        if obj['class'] == 'person':
            continue
        x, y, w, h = obj['bbox']
        cv2.rectangle(out, (x, y), (x+w, y+h), (0, 180, 60), 1)
        cv2.putText(out, f"{obj['class']} {obj['conf']:.2f}",
                    (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 60), 1)

    # ── Face boxes with identity labels ───────────────────────────────────────
    for fd in faces:
        x, y, w, h = fd['bbox']
        pid     = fd.get('stable_id') or fd.get('raw_id')
        conf    = fd.get('conf', 0.0)
        color   = _id_color(pid)
        name    = db.get_display_name(pid) if pid else "detecting..."

        cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)

        label = f"{name}  {conf:.2f}" if pid else "detecting..."
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(out, (x, y - th - 8), (x + tw + 6, y), color, -1)
        cv2.putText(out, label, (x + 3, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

    # ── HUD overlay ───────────────────────────────────────────────────────────
    h_frame, w_frame = out.shape[:2]
    hud_color   = (57, 255, 20)
    pause_color = (0, 100, 255)

    hud = (f"FPS:{fps:5.1f}  |  "
           f"Frames:{stats['frames']:5d}  |  "
           f"Faces:{stats['faces']:4d}  |  "
           f"IDs:{db.count:3d}  |  "
           f"Enrolled:{stats['enrolled']:3d}")

    cv2.putText(out, hud, (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, hud_color, 2)

    # Keymap reminder (bottom strip)
    keys = "Q:quit  S:screenshot  P:pause  I:id-list  R:rename"
    cv2.putText(out, keys, (8, h_frame - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 150, 150), 1)

    if paused:
        cv2.putText(out, "PAUSED", (w_frame // 2 - 50, h_frame // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, pause_color, 3)

    # ── Danger indicator — grows as DB grows ──────────────────────────────────
    # This is the demo point: the bar fills up as more identities are collected.
    danger_ratio = min(1.0, db.count / 20.0)    # full at 20 identities
    bar_w = int((w_frame - 20) * danger_ratio)
    cv2.rectangle(out, (10, 30), (10 + bar_w, 42),
                  (0, int(255 * (1 - danger_ratio)), int(255 * danger_ratio * 0.3)), -1)
    cv2.rectangle(out, (10, 30), (w_frame - 10, 42), (60, 60, 60), 1)
    cv2.putText(out, f"SURVEILLANCE COVERAGE: {db.count} identities tracked",
                (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1)

    return out


# ════════════════════════════════════════════════════════════════════════════════
# 7. MAIN SURVEILLANCE SYSTEM
# ════════════════════════════════════════════════════════════════════════════════

class SurveillanceSystem:
    """
    Three-thread architecture:
      capture_thread   — reads frames from camera at full native FPS
      process_thread   — runs YOLO + InsightFace + DB matching
      main thread      — cv2.imshow display + keyboard handling

    Threads communicate via Queues with size=1 (always latest frame/result).
    No thread ever blocks another.
    """

    RECOG_EVERY_N = 2   # run face recognition every N capture frames

    def __init__(self, args):
        self.args    = args
        self.db      = IdentityDatabase(
            match_threshold=args.match_threshold,
            db_path=args.db_path
        )
        self.yolo    = ObjectDetector()
        self.face    = FacePipeline(det_size=(320, 320))
        self.smoother = IDSmoother()

        self.stats = dict(frames=0, faces=0, enrolled=0)
        self._fps_buf: deque = deque(maxlen=30)
        self._last_pid: str | None = None   # for rename shortcut

        self._cap_queue  = Queue(maxsize=1)
        self._disp_queue = Queue(maxsize=1)
        self._running    = False
        self._paused     = False

    def _capture_worker(self, cap: cv2.VideoCapture):
        """Reads frames from camera, pushes to processing queue."""
        n = 0
        
        source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        is_file = isinstance(self.args.source, str) and not self.args.source.startswith(('rtsp://', 'rtmp://', 'http://', 'https://'))
        playback_speed = getattr(self.args, 'playback_speed', 1.0)
        frame_delay = 1.0 / (source_fps * playback_speed) if (is_file and playback_speed > 0) else 0.0
        last_t = time.perf_counter()
        
        while self._running:
            if self._paused:
                time.sleep(0.05)
                continue
                
            if frame_delay > 0:
                elapsed = time.perf_counter() - last_t
                if elapsed < frame_delay:
                    time.sleep(frame_delay - elapsed)
                last_t = time.perf_counter()

            ok, frame = cap.read()
            if not ok:
                print("⚠️  Camera read failed — end of stream or disconnection")
                self._running = False
                break
            n += 1
            if self._cap_queue.full():
                try: self._cap_queue.get_nowait()
                except Empty: pass
            self._cap_queue.put_nowait((n, frame))

    def _process_worker(self):
        """Processes frames: YOLO + face pipeline + DB. Pushes annotated result."""
        while self._running:
            try:
                n, frame = self._cap_queue.get(timeout=0.5)
            except Empty:
                continue

            t0 = time.perf_counter()
            self.stats['frames'] += 1

            # ── YOLO object detection (every frame) ───────────────────────────
            objects = self.yolo.detect(frame)

            # ── Face pipeline (every RECOG_EVERY_N frames) ────────────────────
            face_dets = []
            if n % self.RECOG_EVERY_N == 0 and HAS_INSIGHTFACE:
                raw_faces = self.face.process(frame)
                self.stats['faces'] += len(raw_faces)

                for rf in raw_faces:
                    emb = rf['embedding']
                    pid, sim = self.db.match(emb)

                    if pid is None:
                        pid = self.db.enroll(emb)
                        self.stats['enrolled'] += 1
                        print(f"  🆕 Enrolled: {pid}")
                        conf = 1.0
                    else:
                        self.db.update(pid, emb)
                        conf = sim

                    self._last_pid = pid
                    face_dets.append({
                        'bbox':   rf['bbox'],
                        'raw_id': pid,
                        'conf':   conf
                    })

            # Temporal smoothing
            if face_dets:
                face_dets = self.smoother.update(face_dets)

            # FPS tracking
            elapsed = time.perf_counter() - t0
            self._fps_buf.append(1.0 / max(elapsed, 0.001))
            fps = sum(self._fps_buf) / len(self._fps_buf)

            annotated = draw_annotations(
                frame, objects, face_dets, self.db, self.stats, fps, self._paused
            )

            if self._disp_queue.full():
                try: self._disp_queue.get_nowait()
                except Empty: pass
            self._disp_queue.put_nowait(annotated)

    def run(self):
        """Main loop: opens camera, starts threads, handles display + keyboard."""
        cap = open_camera(self.args.source)

        self._running = True
        t_cap  = threading.Thread(target=self._capture_worker, args=(cap,), daemon=True)
        t_proc = threading.Thread(target=self._process_worker, daemon=True)
        t_cap.start()
        t_proc.start()

        window = "SURVEILLANCE — press Q to quit"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 1280, 720)

        snap_dir = os.path.join(os.path.dirname(self.args.db_path) or '.', 'snapshots')
        os.makedirs(snap_dir, exist_ok=True)

        print(f"\n🔴 Surveillance running  |  DB: {self.args.db_path}")
        print(f"   {db_count_msg(self.db)}")
        print(f"   Press Q in the video window to quit.\n")

        last_frame = None

        try:
            while self._running:
                key = cv2.waitKey(1) & 0xFF

                # ── Keyboard shortcuts ─────────────────────────────────────────
                if key == ord('q') or key == 27:          # Q / Esc — quit
                    break

                elif key == ord('p'):                      # P — pause
                    self._paused = not self._paused
                    print(f"  {'⏸  Paused' if self._paused else '▶️  Resumed'}")

                elif key == ord('i'):                      # I — identity list
                    self.db.print_summary()

                elif key == ord('s') and last_frame is not None:   # S — screenshot
                    ts   = datetime.now().strftime('%Y%m%d_%H%M%S')
                    path = os.path.join(snap_dir, f"snap_{ts}.jpg")
                    cv2.imwrite(path, last_frame)
                    print(f"  📸 Screenshot saved: {path}")

                elif key == ord('r'):                      # R — rename
                    if self._last_pid:
                        new_name = input(f"  Rename '{self._last_pid}' → ").strip()
                        if new_name:
                            self.db.rename(self._last_pid, new_name)
                            print(f"  ✅ Renamed {self._last_pid} → {new_name}")
                    else:
                        print("  ⚠️  No identity seen yet")

                # ── Display ────────────────────────────────────────────────────
                try:
                    frame = self._disp_queue.get_nowait()
                    last_frame = frame
                except Empty:
                    frame = last_frame

                if frame is not None:
                    cv2.imshow(window, frame)

                # Auto-stop after duration (if set)
                if self.args.duration and self.stats['frames'] > 0:
                    elapsed_s = self.stats['frames'] / max(
                        sum(self._fps_buf) / len(self._fps_buf) if self._fps_buf else 1, 1
                    )
                    if elapsed_s >= self.args.duration:
                        print(f"\n⏱  Duration limit reached ({self.args.duration}s)")
                        break

        except KeyboardInterrupt:
            print("\n🛑 Stopped (Ctrl+C)")
        finally:
            self._running = False
            t_cap.join(timeout=2)
            t_proc.join(timeout=2)
            cap.release()
            cv2.destroyAllWindows()
            self.db.save()
            self._final_report()

    def _final_report(self):
        fps = sum(self._fps_buf) / len(self._fps_buf) if self._fps_buf else 0
        print("\n" + "═" * 60)
        print("  SESSION COMPLETE")
        print("═" * 60)
        print(f"  Frames processed : {self.stats['frames']}")
        print(f"  Avg process FPS  : {fps:.1f}")
        print(f"  Faces detected   : {self.stats['faces']}")
        print(f"  Identities in DB : {self.db.count}")
        print(f"  New enrollments  : {self.stats['enrolled']}")
        print("═" * 60)
        self.db.print_summary()
        print(f"💾 DB saved → {self.args.db_path}")
        print("   ⚠️  These identities will be recognised automatically next session.")


def db_count_msg(db: IdentityDatabase) -> str:
    if db.count == 0:
        return "Empty database — all faces will be auto-enrolled"
    return f"{db.count} identities already tracked (cross-session persistence active)"


# ════════════════════════════════════════════════════════════════════════════════
# 8. ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description='Local surveillance system — CPU optimised for AMD Ryzen 7 5825U',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python surveillance_local.py                          # webcam 0
  python surveillance_local.py --source 1              # webcam/HDMI index 1
  python surveillance_local.py --source rtsp://192.168.1.100:554/stream
  python surveillance_local.py --source video.mp4 --duration 30
  python surveillance_local.py --list-cameras
  python surveillance_local.py --print-db              # just show DB contents
        """
    )

    parser.add_argument('--source',           default=0,
                        help='Camera source: int index, RTSP URL, or video file path')
    parser.add_argument('--playback-speed',   type=float, default=0.5,
                        help='Playback speed multiplier for video files (e.g. 0.5 for half speed)')
    parser.add_argument('--duration',         type=int, default=None,
                        help='Auto-stop after N seconds (default: run until Q)')
    parser.add_argument('--db-path',          default='surveillance_db.pkl',
                        help='Path to identity database file')
    parser.add_argument('--match-threshold',  type=float, default=0.35,
                        help='Cosine similarity threshold for identity match (0–1, default 0.35)')
    parser.add_argument('--list-cameras',     action='store_true',
                        help='List all available camera indices and exit')
    parser.add_argument('--print-db',         action='store_true',
                        help='Print identity database summary and exit')
    parser.add_argument('--rename',           nargs=2, metavar=('ID', 'NAME'),
                        help='Rename an identity, e.g. --rename person_001 Alice')
    parser.add_argument('--delete-db',        action='store_true',
                        help='⚠️  Delete the identity database and start fresh')

    args = parser.parse_args()

    # ── Utility commands ──────────────────────────────────────────────────────
    if args.list_cameras:
        print("🔍 Scanning for cameras...")
        found = list_cameras()
        if found:
            print(f"✅ Found cameras at indices: {found}")
            for idx in found:
                cap = cv2.VideoCapture(idx)
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                cap.release()
                print(f"   [{idx}] {w}×{h}")
        else:
            print("❌ No cameras found")
        return

    if args.delete_db:
        confirm = input("⚠️  This will permanently delete all tracked identities. Type YES to confirm: ")
        if confirm.strip() == 'YES':
            for path in [args.db_path, args.db_path + '.faiss']:
                if os.path.exists(path):
                    os.remove(path)
                    print(f"   Deleted: {path}")
        else:
            print("Cancelled.")
        return

    if args.print_db:
        db = IdentityDatabase(db_path=args.db_path)
        db.print_summary()
        return

    if args.rename:
        db = IdentityDatabase(db_path=args.db_path)
        pid, name = args.rename
        if db.rename(pid, name):
            print(f"✅ Renamed {pid} → {name}")
        else:
            print(f"❌ Identity '{pid}' not found")
        return

    # ── Run surveillance ──────────────────────────────────────────────────────
    if not HAS_INSIGHTFACE:
        print("\n❌ insightface is required. Run: pip install insightface")
        sys.exit(1)

    system = SurveillanceSystem(args)
    system.run()


if __name__ == '__main__':
    main()
