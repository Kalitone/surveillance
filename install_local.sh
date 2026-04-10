#!/bin/bash
# ══════════════════════════════════════════════════════════════════
#  INSTALL — Local Surveillance System (Linux)
#  |  CPU-only  |  Python 3.10+
# ══════════════════════════════════════════════════════════════════

set -e

echo ""
echo " Installing surveillance system dependencies..."
echo " This will take 2-5 minutes on first run."
echo ""

# System deps (Ubuntu/Debian) — needed for cv2 display
if command -v apt-get &> /dev/null; then
    sudo apt-get install -y \
        libgl1-mesa-glx \
        libglib2.0-0 \
        libsm6 libxext6 libxrender-dev \
        libgomp1 \
        --quiet 2>/dev/null || true
fi

# Remove headless OpenCV if present (no GUI windows)
pip uninstall opencv-python-headless -y 2>/dev/null || true

# Python packages — numpy>=2 required by opencv-python 4.13+
pip install "numpy>=2.0.0" --upgrade -q
pip install ultralytics --upgrade -q
pip install insightface --upgrade -q
pip install onnxruntime --upgrade -q
pip install opencv-python --upgrade -q
pip install faiss-cpu --upgrade -q
pip install scipy -q

echo ""
echo " Verifying installation..."
python3 -c "import cv2; print('  cv2:', cv2.__version__)"
python3 -c "import insightface; print('  insightface: OK')"
python3 -c "import onnxruntime as ort; print('  onnxruntime:', ort.__version__)"
python3 -c "import faiss; print('  faiss: OK')"
python3 -c "from ultralytics import YOLO; print('  ultralytics: OK')"

echo ""
echo " ✅ Done! Run the system with:"
echo "    python surveillance_local.py"
echo "    python3 surveillance_local.py --source 1        (HDMI capture card)"
echo "    python3 surveillance_local.py --list-cameras    (find all cameras)"
echo "    python3 surveillance_local.py --source rtsp://IP:554/st