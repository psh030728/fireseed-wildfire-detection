
import os
import time
import threading
from typing import Iterator

import cv2
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

from ultralytics import YOLO

# ---------------- Config ----------------
PORT = int(os.getenv("VIDEO_PORT", "5050"))
CAM_INDEX = int(os.getenv("CAM_INDEX", "0"))          # iPhone/웹캠 인덱스
FRAME_W = int(os.getenv("FRAME_W", "1280"))
FRAME_H = int(os.getenv("FRAME_H", "720"))
CONF     = float(os.getenv("YOLO_CONF", "0.5"))
MODEL_WEIGHTS = os.getenv("YOLO_WEIGHTS", "best.pt")
JPEG_QUALITY  = int(os.getenv("JPEG_QUALITY", "75"))  # 60~85 권장

# -------------- App ---------------------
app = FastAPI(title="YOLO MJPEG Stream", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------- YOLO / Camera ----------
try:
    import torch
    DEVICE = "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() \
             else "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    DEVICE = "cpu"

model = YOLO(MODEL_WEIGHTS)
model.to(DEVICE)

cap = cv2.VideoCapture(CAM_INDEX)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

lock = threading.Lock()
last_frame = None
running = True

def _grab_loop():
    global last_frame, running
    while running:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.02)
            continue
        with lock:
            last_frame = frame

grabber = threading.Thread(target=_grab_loop, daemon=True)
grabber.start()

def mjpeg_generator() -> Iterator[bytes]:
    """YOLO로 주석된 프레임을 MJPEG 멀티파트로 전송"""
    while True:
        with lock:
            frame = None if last_frame is None else last_frame.copy()
        if frame is None:
            time.sleep(0.01)
            continue

        # 추론
        results = model(frame, conf=CONF, verbose=False)[0]
        annotated = results.plot()

        # JPEG 인코딩
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok:
            continue
        jpg = buf.tobytes()

        # 멀티파트로 전송
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n"
               b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" +
               jpg + b"\r\n")

@app.get("/", response_class=HTMLResponse)
def root():
    # 테스트용 간단 HTML
    return f"""
<!doctype html>
<meta charset="utf-8">
<title>YOLO Live</title>
<body style="margin:0;background:#000;display:grid;place-items:center;height:100vh">
  <img src="/video" style="max-width:95vw;max-height:95vh" />
</body>
"""

@app.get("/video")
def video():
    return StreamingResponse(mjpeg_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/health")
def health():
    return {"ok": True, "device": DEVICE}

@app.on_event("shutdown")
def _shutdown():
    global running
    running = False
    try:
        grabber.join(timeout=1.0)
    except Exception:
        pass
    cap.release()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("yolo_mjpeg_fastapi:app", host="0.0.0.0", port=PORT, reload=False)
