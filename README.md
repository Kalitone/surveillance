# Local AI Surveillance Demo
# Brad Mulwenge


> **Note:** This is an educational and exploratory project built simply for fun. It demonstrates how easily modern AI tools can be combined to create a local, persistent surveillance system. 

This project shows the "danger" of persistent AI surveillance: every face seen by the camera is silently enrolled, embedded, and re-identified across sessions without consent, notification, or expiration. It runs entirely locally, optimized for CPU inference on standard laptops (originally tuned for an AMD Ryzen 7 5825U).

## Wait, what does it do?
As soon as it sees a face, it extracts a 512-dimensional embedding and checks its local database. 
- If the face is **new**, it enrolls it as a new person (e.g., `person_000`).
- If the face is **known**, it updates their last-seen timestamp and tracking count.

This database persists across sessions. A face seen today will be effortlessly recognized next week. To emphasize the nature of surveillance, the system's GUI includes a "Danger Bar" that fills up as more unique identities are collected.

---

## Architecture & Code Highlights

The codebase (`surveillance_local.py`) is designed for maximum FPS on a CPU environment without utilizing heavy graphics cards. 

### 1. Three-Thread Architecture
To maintain real-time responsiveness, the system uses three isolated threads communicating via size=1 Queues (dropping old frames in favor of fresh ones):
- **Capture Thread:** Reads from the camera at its native FPS without blocking.
- **Process Thread:** Runs YOLO, InsightFace, and DB matching.
- **Display Thread:** Main thread that updates the `cv2.imshow` window and listens for keyboard input.

### 2. The AI Pipeline
- **Object Detection (YOLOv8n):** Uses Ultralytics YOLOv8 nano to detect persons and objects. Automatically exported to ONNX for speed.
- **Face Detection (InsightFace SCRFD-500M):** A fast face detector that handles faces at various angles. Runs via ONNX Runtime.
- **Face Embedding (InsightFace ArcFace-R50):** Generates normalized 512-dimensional embeddings for each detected face. Chosen because ArcFace offers better accuracy than FaceNet at the same speed class.
- **Thread Tuning:** ONNX Runtime is explicitly configured to pin intra-op scaling to your physical CPU cores, significantly reducing CPU inference latency.

### 3. Identity Tracking & Database
- **FAISS (IndexFlatIP):** Uses Facebook AI Similarity Search. `IndexFlatIP` performs exact cosine similarity searches (inner product on L2-normalized vectors) to match live faces against enrolled faces instantly.
- **Temporal ID Smoother:** Uses Bounding Box Intersection over Union (IoU) to track face locations frame-to-frame. This employs a rolling-window majority vote to stop the system from "flickering" between similar-looking identities.
- **Pickle Persistence:** The system writes the FAISS index and a metadata pickle file (`surveillance_db.pkl`) to disk on exit, cementing the identities for future sessions.

---

## Installation

### Requirements
- Python 3.10+
- A webcam, IP Camera (RTSP), or video file to process

### Setup
A bash script is provided for easy installation on Linux systems (Ubuntu/Debian):
```bash
bash install_local.sh
```

**Manual Install (Pip):**
```bash
pip install "numpy>=2.0.0" ultralytics insightface onnxruntime opencv-python faiss-cpu scipy
```

*Troubleshooting OpenCV:* InsightFace installs `opencv-python-headless` (which lacks GUI support). The script actively removes it and ensures the standard `opencv-python` is installed so `cv2.imshow` works correctly.

---

## Usage Matrix

You can run the script against virtually any video source:

```bash
# 1. Default Webcam
python surveillance_local.py

# 2. Specific USB Camera / HDMI Capture Card (Index 1)
python surveillance_local.py --source 1

# 3. RTSP / Network Stream
python surveillance_local.py --source rtsp://192.168.1.100:554/stream

# 4. Local Video File (great for testing)
python surveillance_local.py --source video.mp4

# Utility: Find camera indices
python surveillance_local.py --list-cameras
```

### Keyboard Shortcuts (In-Window)
While the surveillance window has focus, use the following keys:
- `Q` or `Esc` — Quit and save database
- `P` — Pause / Resume processing
- `S` — Save a screenshot (saved to `./snapshots/`)
- `I` — Print a summary of the identity database to the terminal
- `R` — Rename the last seen identity (prompts in your terminal window)

### Command-Line Arguments
- `--print-db`: Just prints the current tracked identities and exits.
- `--delete-db`: Safely purges your surveillance database to start fresh.
- `--duration <seconds>`: Automatically closes the app after N seconds.
- `--match-threshold <float>`: Cosine similarity threshold (default `0.35`). Lower means stricter matching.

---

**Disclaimer:** This is an experimental proof-of-concept for educational purposes. Do not use this for actual non-consensual surveillance.
