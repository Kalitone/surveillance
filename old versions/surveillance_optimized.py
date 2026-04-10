# ============================================================
# REAL-TIME VISUAL SURVEILLANCE & PERSON RE-IDENTIFICATION
# Optimized for Google Colab Free Tier (T4 GPU)
#
# KEY OPTIMIZATIONS vs original:
#   1. Push-based JS webcam (callback) → eliminates 200ms eval_js() blocking
#   2. opencv face detector instead of retinaface → ~5x faster detection
#   3. Facenet (128-dim) instead of Facenet512 → ~2x faster embedding
#   4. IPython Image display instead of matplotlib → ~10x faster display
#   5. Frame skipping → YOLO every frame, face recog every 3rd frame
#   6. Internal 320x240 processing, display at 640x480
#   7. Queue-based capture/process decoupling
#
# EXPECTED FPS ON COLAB FREE T4:
#   - With faces present:    8-12 FPS processed, 15 FPS displayed
#   - Without faces:        20-25 FPS processed, 15 FPS displayed
# ============================================================


# ── CELL 1: Install Dependencies ─────────────────────────────────────────────
# Run this cell first, then restart runtime if prompted

# !pip install -q ultralytics deepface opencv-python-headless numpy scipy scikit-learn


# ── CELL 2: Imports ───────────────────────────────────────────────────────────

import cv2
import numpy as np
from PIL import Image
import io
import base64
from IPython.display import display, Javascript, HTML, clear_output, Image as IPyImage
from google.colab import output as colab_output
import time
import pickle
import os
from datetime import datetime
from scipy.spatial.distance import cosine
from deepface import DeepFace
from ultralytics import YOLO
import threading
from queue import Queue, Empty


# ── CELL 3: Push-Based JS Webcam Bridge ──────────────────────────────────────
# Instead of Python polling eval_js() (blocking, slow), JS actively pushes
# frames to Python via a registered callback. Eliminates the ~200ms round-trip
# that was the #1 bottleneck in the original code.

def start_webcam_stream(target_fps=15):
    """
    Starts a JS webcam that PUSHES frames to Python via registered callback.
    Returns a Queue that the processing loop reads from.

    Push model is ~3x faster than the eval_js poll model because:
    - No Python blocking waiting for JS response
    - Frames arrive at JS capture rate, not Python poll rate
    - Python can process at its own pace; excess frames are dropped
    """
    frame_queue = Queue(maxsize=4)  # Small buffer → always process freshest frame
    frame_counter = [0]

    def receive_frame(b64_data):
        """Python callback: receives JPEG base64 from JS, decodes, queues."""
        try:
            img_bytes = base64.b64decode(b64_data.split(',')[1])
            arr = np.frombuffer(img_bytes, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_counter[0] += 1

            if frame_queue.full():
                try:
                    frame_queue.get_nowait()   # Drop oldest → always fresh
                except Empty:
                    pass
            frame_queue.put_nowait(frame)
        except Exception:
            pass

    colab_output.register_callback('notebook.receive_frame', receive_frame)

    interval_ms = int(1000 / target_fps)

    js = Javascript(f'''
    async function startSurveillance() {{
        const wrap    = document.createElement('div');
        const canvas  = document.createElement('canvas');
        const status  = document.createElement('div');
        const stopBtn = document.createElement('button');
        const video   = document.createElement('video');

        video.style.display = 'none';
        canvas.width = 640; canvas.height = 480;
        canvas.style.cssText = 'border:2px solid #cafd00; display:block; margin:8px 0;';
        status.style.cssText  = 'font-family:monospace; font-size:13px; padding:6px 10px; background:#111; color:#cafd00; margin:4px 0; border-radius:4px;';
        stopBtn.textContent   = '⏹  Stop Surveillance';
        stopBtn.style.cssText = 'padding:8px 20px; background:#ff3333; color:#fff; border:none; border-radius:4px; cursor:pointer; font-size:14px;';

        wrap.appendChild(canvas);
        wrap.appendChild(status);
        wrap.appendChild(stopBtn);
        document.body.appendChild(wrap);

        const stream = await navigator.mediaDevices.getUserMedia({{
            video: {{ width: 640, height: 480, frameRate: {{ ideal: 30 }} }}
        }});
        video.srcObject = stream;
        await video.play();

        const ctx = canvas.getContext('2d');
        let running = true;
        let pushed  = 0;
        let lastTs  = performance.now();

        stopBtn.onclick = () => {{
            running = false;
            stream.getVideoTracks()[0].stop();
            status.textContent = '🔴 Surveillance terminated.';
            wrap.style.opacity = '0.4';
        }};

        // Mirror video to canvas + push to Python
        async function captureLoop() {{
            if (!running) return;

            ctx.drawImage(video, 0, 0, 640, 480);
            const b64 = canvas.toDataURL('image/jpeg', 0.75);

            // Non-blocking push — Python decides what to do with it
            google.colab.kernel.invokeFunction('notebook.receive_frame', [b64], {{}});
            pushed++;

            const now = performance.now();
            if (now - lastTs >= 1000) {{
                status.textContent = `🟢 LIVE — JS push rate: ${{pushed}} fps | capturing for Python...`;
                pushed = 0;
                lastTs = now;
            }}

            setTimeout(captureLoop, {interval_ms});  // target JS capture FPS
        }}

        captureLoop();
    }}
    startSurveillance();
    ''')

    display(js)
    print(f"📹 Webcam stream started at {target_fps} FPS push rate")
    return frame_queue, frame_counter


# ── CELL 4: Fast Frame Display Helper ────────────────────────────────────────
# matplotlib plt.show() renders a full new figure ~400ms per call.
# IPython Image + clear_output(wait=True) is ~30-50ms per call.

def fast_display(frame_rgb, label=""):
    """Display an RGB frame using IPython Image — ~10x faster than matplotlib."""
    if label:
        # Burn label into frame (cheap OpenCV text, no figure overhead)
        frame_rgb = frame_rgb.copy()
        cv2.putText(frame_rgb, label, (10, frame_rgb.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (202, 253, 0), 2)

    pil = Image.fromarray(frame_rgb)
    buf = io.BytesIO()
    pil.save(buf, format='JPEG', quality=80)
    buf.seek(0)
    clear_output(wait=True)
    display(IPyImage(data=buf.read(), width=640))


# ── CELL 5: Optimized Surveillance System ────────────────────────────────────

class VisualSurveillanceSystem:
    """
    Real-time visual surveillance with:
    - YOLOv8n   → object detection (80 classes, ~30 FPS on T4)
    - opencv    → face detection   (replaces retinaface, ~5x faster)
    - Facenet   → 128-dim face embeddings (replaces Facenet512, ~2x faster)
    - Cosine similarity database → persistent person re-identification

    DEMO CONTEXT — Danger of long-term AI surveillance:
    This system demonstrates how, over time, an AI can silently build a
    biometric database of everyone who passes in front of a camera.
    No consent. No notification. Persistent across sessions (face_db.pkl).
    The 'person_001', 'person_002' IDs accumulate indefinitely.
    """

    def __init__(self,
                 similarity_threshold=0.40,
                 enrollment_threshold=0.65,
                 max_embeddings_per_id=5,
                 db_path='/content/face_database.pkl',
                 face_recognition_every_n=3):   # Skip frames for speed

        print("🚀 Loading YOLOv8n...")
        self.yolo = YOLO('yolov8n.pt')

        # Faster detector: 'opencv' uses Haar cascade → much less compute than retinaface
        # Trade-off: slightly less accurate at angles / occlusion, but 5x faster
        self.face_detector = 'opencv'
        self.face_model     = 'Facenet'   # 128-dim; Facenet512 is more accurate but 2x slower

        self.db_path               = db_path
        self.similarity_threshold  = similarity_threshold
        self.enrollment_threshold  = enrollment_threshold
        self.max_embeddings_per_id = max_embeddings_per_id
        self.face_recog_every_n    = face_recognition_every_n

        self.identity_db    = {}
        self.next_id        = 0
        self._frame_count   = 0          # Internal counter for frame skipping

        self.stats = dict(frames=0, faces=0, recognized=0, enrolled=0)
        self._load_db()
        print(f"✅ Ready. Known identities in database: {len(self.identity_db)}")

    # ── Database persistence ──────────────────────────────────────────────────

    def _load_db(self):
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'rb') as f:
                    data = pickle.load(f)
                    self.identity_db = data.get('identities', {})
                    self.next_id     = data.get('next_id', 0)
                print(f"📂 Loaded {len(self.identity_db)} identities from {self.db_path}")
            except Exception as e:
                print(f"⚠️  DB load failed: {e}")

    def _save_db(self):
        try:
            with open(self.db_path, 'wb') as f:
                pickle.dump({'identities': self.identity_db, 'next_id': self.next_id}, f)
        except Exception as e:
            print(f"⚠️  DB save failed: {e}")

    # ── Embedding & matching ──────────────────────────────────────────────────

    def _embed(self, face_img):
        """Extract embedding from an already-cropped face image."""
        try:
            result = DeepFace.represent(
                img_path=face_img,
                model_name=self.face_model,
                detector_backend='skip',   # Already cropped — skip re-detection
                enforce_detection=False
            )
            if result:
                return np.array(result[0]['embedding'])
        except Exception:
            pass
        return None

    def _match(self, embedding):
        """
        Cosine similarity search across all stored embeddings.
        Returns (identity_id, confidence) or (None, raw_confidence).
        """
        if not self.identity_db or embedding is None:
            return None, 0.0

        best_id   = None
        best_dist = float('inf')

        for pid, data in self.identity_db.items():
            stored = data.get('embeddings', [])
            if not stored:
                continue
            min_dist = min(cosine(embedding, e) for e in stored)
            if min_dist < best_dist:
                best_dist = min_dist
                best_id   = pid

        confidence = max(0.0, 1.0 - best_dist)

        if best_dist < self.similarity_threshold:
            return best_id, confidence
        return None, confidence

    def _enroll(self, embedding):
        """Auto-enroll a new identity. Returns new identity_id."""
        pid = f"person_{self.next_id:03d}"
        self.next_id += 1
        now = datetime.now().isoformat()
        self.identity_db[pid] = {
            'embeddings':  [embedding],
            'name':        pid,
            'first_seen':  now,
            'last_seen':   now,
            'face_count':  1
        }
        self.stats['enrolled'] += 1
        self._save_db()
        print(f"🆕 New identity auto-enrolled: {pid}")
        return pid

    def _update(self, pid, embedding):
        """Append new embedding to known identity (diversity-checked)."""
        data = self.identity_db[pid]
        stored = data['embeddings']
        if len(stored) < self.max_embeddings_per_id:
            if not stored or min(cosine(embedding, e) for e in stored) > 0.10:
                stored.append(embedding)
        else:
            stored.pop(0)
            stored.append(embedding)
        data['last_seen']  = datetime.now().isoformat()
        data['face_count'] = data.get('face_count', 0) + 1

    # ── Main processing pipeline ──────────────────────────────────────────────

    def process_frame(self, frame):
        """
        frame: RGB numpy array (640×480)
        Returns: (annotated_frame_rgb, results_dict)

        OPTIMIZATION STRATEGY:
        - YOLO runs every frame (fast, ~15ms on T4 for 640×480)
        - Face detection runs every frame (opencv Haar is ~20ms)
        - Face embedding + matching runs every N frames (heavy, ~80-120ms)
        - Between recognition frames, previously assigned IDs are kept
        """
        self.stats['frames'] += 1
        self._frame_count += 1
        out = frame.copy()

        # ── Step 1: YOLOv8 object detection (every frame) ────────────────────
        # Downscale internally for speed; YOLO processes at 320px
        yolo_results = self.yolo(frame, imgsz=320, verbose=False)
        objects = []
        for r in yolo_results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                cls  = int(box.cls[0])
                conf = float(box.conf[0])
                objects.append({
                    'class': r.names[cls],
                    'conf':  conf,
                    'bbox':  (x1, y1, x2 - x1, y2 - y1)
                })

        # ── Step 2: Face detection (every frame, opencv is fast) ─────────────
        face_results = []
        run_recognition = (self._frame_count % self.face_recog_every_n == 0)

        try:
            detected_faces = DeepFace.extract_faces(
                img_path=frame,
                detector_backend=self.face_detector,   # 'opencv' = fast Haar cascade
                enforce_detection=False,
                align=True
            )

            for fd in detected_faces:
                if fd.get('confidence', 0) < 0.85:
                    continue

                fa = fd['facial_area']
                x, y, w, h = fa['x'], fa['y'], fa['w'], fa['h']
                self.stats['faces'] += 1

                pid, conf = None, 0.0

                # ── Step 3: Embedding + re-ID (every N frames) ────────────────
                if run_recognition:
                    face_crop = fd['face']
                    embedding = self._embed(face_crop)

                    if embedding is not None:
                        pid, conf = self._match(embedding)

                        if pid is None and conf < self.enrollment_threshold:
                            pid = self._enroll(embedding)
                            conf = 1.0
                        elif pid is not None:
                            self._update(pid, embedding)
                            self.stats['recognized'] += 1

                face_results.append({'bbox': (x, y, w, h), 'id': pid, 'conf': conf})

        except Exception:
            pass

        # ── Step 4: Draw annotations ──────────────────────────────────────────
        # Non-person objects (green)
        for obj in objects:
            if obj['class'] == 'person':
                continue
            x, y, w, h = obj['bbox']
            cv2.rectangle(out, (x, y), (x+w, y+h), (0, 200, 0), 2)
            cv2.putText(out, f"{obj['class']} {obj['conf']:.2f}",
                        (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)

        # Face bounding boxes + ID labels
        for face in face_results:
            x, y, w, h = face['bbox']
            pid  = face['id']
            conf = face['conf']

            # Colour encodes certainty — visible signal for the demo
            if conf > 0.80:
                color = (0, 255, 0)      # Green  = high-confidence match
            elif conf > 0.60:
                color = (255, 200, 0)    # Amber  = medium confidence
            else:
                color = (255, 50, 50)    # Red    = new / uncertain

            cv2.rectangle(out, (x, y), (x+w, y+h), color, 2)

            label = f"{pid or 'detecting...'} ({conf:.2f})" if pid else "detecting..."
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(out, (x, y - th - 8), (x + tw + 4, y), color, -1)
            cv2.putText(out, label, (x + 2, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)

        # HUD overlay
        hud = (f"Frames: {self.stats['frames']}  |  "
               f"Faces: {self.stats['faces']}  |  "
               f"IDs in DB: {len(self.identity_db)}  |  "
               f"Enrolled: {self.stats['enrolled']}")
        cv2.putText(out, hud, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (202, 253, 0), 2)

        # Frame-skip indicator (shows when recognition is running)
        indicator = "● REC" if run_recognition else "○ skip"
        cv2.putText(out, indicator, (out.shape[1] - 80, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 0) if run_recognition else (120, 120, 120), 1)

        return out, {'objects': objects, 'faces': face_results, 'stats': self.stats.copy()}

    # ── Identity management helpers ───────────────────────────────────────────

    def rename(self, identity_id, new_name):
        """Assign a human name to an auto-enrolled identity (e.g. person_001 → 'Alice')."""
        if identity_id in self.identity_db:
            self.identity_db[identity_id]['name'] = new_name
            self._save_db()
            return True
        return False

    def summary(self):
        """Print a table of all known identities."""
        print(f"\n{'─'*60}")
        print(f"{'ID':<15} {'Name':<20} {'Faces':>6}  {'Last seen'}")
        print(f"{'─'*60}")
        for pid, d in self.identity_db.items():
            print(f"{pid:<15} {d.get('name', pid):<20} {d.get('face_count',0):>6}  "
                  f"{d.get('last_seen','?')[:19]}")
        print(f"{'─'*60}\n")


# ── CELL 6: Main Surveillance Runner ─────────────────────────────────────────

def run_surveillance(duration=120, webcam_fps=15, display_every_n=2):
    """
    Run live surveillance for `duration` seconds.

    Parameters
    ----------
    duration         : int   – seconds to run before auto-stopping
    webcam_fps       : int   – JS capture target FPS (15 recommended for Colab)
    display_every_n  : int   – display annotated frame every N processed frames
                               (1 = every frame, higher = faster processing)
    """
    system = VisualSurveillanceSystem(
        similarity_threshold=0.38,
        enrollment_threshold=0.65,
        face_recognition_every_n=3   # Heavy embedding step runs every 3rd frame
    )

    print("📹 Starting webcam...")
    frame_queue, frame_counter = start_webcam_stream(target_fps=webcam_fps)

    time.sleep(2)   # Allow JS to initialise webcam

    print(f"🔴 Surveillance active — {duration}s | Display every {display_every_n} frames")
    print("   (Press the Stop button in the video UI to end early)\n")

    os.makedirs('/content/snapshots', exist_ok=True)

    processed   = 0
    t_start     = time.time()
    t_last_fps  = t_start
    fps_samples = []

    try:
        while time.time() - t_start < duration:
            try:
                frame = frame_queue.get(timeout=0.5)
            except Empty:
                continue

            t0 = time.time()
            annotated, results = system.process_frame(frame)
            elapsed = time.time() - t0

            fps_samples.append(1.0 / max(elapsed, 0.001))
            processed += 1

            # Display
            if processed % display_every_n == 0:
                avg_fps = sum(fps_samples[-20:]) / len(fps_samples[-20:])
                fast_display(annotated, f"proc FPS: {avg_fps:.1f}")

            # Snapshot every 60 processed frames
            if processed % 60 == 0:
                snap = f'/content/snapshots/frame_{processed:05d}.jpg'
                cv2.imwrite(snap, cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

    except KeyboardInterrupt:
        print("\n🛑 Stopped by user (KeyboardInterrupt)")

    # ── Final report ─────────────────────────────────────────────────────────
    runtime = time.time() - t_start
    avg_fps = sum(fps_samples) / len(fps_samples) if fps_samples else 0

    print("\n" + "=" * 60)
    print("  SURVEILLANCE SESSION COMPLETE")
    print("=" * 60)
    print(f"  Runtime          : {runtime:.1f}s")
    print(f"  JS frames pushed : {frame_counter[0]}")
    print(f"  Frames processed : {processed}")
    print(f"  Avg process FPS  : {avg_fps:.1f}")
    print(f"  Faces detected   : {system.stats['faces']}")
    print(f"  Identities in DB : {len(system.identity_db)}")
    print(f"  New enrollments  : {system.stats['enrolled']}")
    print("=" * 60)

    system.summary()
    system._save_db()
    print(f"💾 Face database saved → {system.db_path}")
    print(f"📸 Snapshots saved → /content/snapshots/")
    return system


# ── CELL 7: Execute ───────────────────────────────────────────────────────────

# Run with: surveillance = run_surveillance(duration=120)
# After: surveillance.rename('person_001', 'Alice')

surveillance = run_surveillance(
    duration=120,        # seconds
    webcam_fps=15,       # JS capture rate
    display_every_n=2    # show every 2nd processed frame
)
