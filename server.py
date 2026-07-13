import cv2
import asyncio
import json
import time
import base64
import os
import threading
import queue
import urllib.parse
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

app = FastAPI()

# Load YOLOv8 model
MODEL_PATH = "best.pt"
model = YOLO(MODEL_PATH)
CLASS_NAMES = model.names

# Setup Image Saving Folder
SAVE_DIR = "violations"
os.makedirs(SAVE_DIR, exist_ok=True)

app.mount("/violations", StaticFiles(directory=SAVE_DIR), name="violations")

active_cameras = {}
last_saved_time = {}
executor = ThreadPoolExecutor(max_workers=8)


class CameraStream:
    def __init__(self, src, name):
        self.src = src
        self.name = name
        self.cap = None
        self.q = queue.Queue(maxsize=1)
        self.running = True
        self.connected = False
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        self.cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
        
        if not self.cap.isOpened():
            self.connected = False
            print(f"[ERROR] Cannot open RTSP stream: {self.name}")
            return
        
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.connected = True
        print(f"[OK] RTSP stream connected: {self.name}")
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print(f"[WARN] Frame read failed, reconnecting: {self.name}")
                self.cap.release()
                time.sleep(1)
                self.cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
                if self.cap.isOpened():
                    self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    self.connected = True
                    continue
                else:
                    self.connected = False
                    break
            
            if self.q.full():
                try:
                    self.q.get_nowait()
                except queue.Empty:
                    pass
            self.q.put(frame)

    def read(self, timeout=2.0):
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            return None

    def is_connected(self):
        return self.connected

    def stop(self):
        self.running = False
        if self.cap and self.cap.isOpened():
            self.cap.release()


async def process_and_stream(cam_id: str, websocket: WebSocket):
    cam_data = active_cameras.get(cam_id)
    if not cam_data:
        return
    
    stream = cam_data["stream"]
    cam_name = cam_data["name"]
    loop = asyncio.get_event_loop()
    
    target_fps = 15
    frame_interval = 1.0 / target_fps
    last_frame_time = 0
    
    try:
        while cam_data["running"]:
            current_time = time.time()
            
            if not stream.is_connected():
                print(f"[ERROR] Stream disconnected: {cam_name}")
                try:
                    await websocket.send_text(json.dumps({
                        "error": "Camera disconnected",
                        "frame": "",
                        "latency": 0,
                        "objects": 0,
                        "violations": 0,
                        "new_violations": []
                    }))
                except:
                    pass
                await asyncio.sleep(2)
                continue
            
            if current_time - last_frame_time < frame_interval:
                await asyncio.sleep(0.001)
                continue
            
            frame = await loop.run_in_executor(executor, stream.read)
            
            if frame is None:
                await asyncio.sleep(0.1)
                continue
            
            last_frame_time = current_time
            start_time = time.time()
            
            results = await loop.run_in_executor(executor, model, frame)
            if hasattr(results, '__len__'):
                results = results[0]
            
            annotated_frame = await loop.run_in_executor(executor, results.plot)
            latency = int((time.time() - start_time) * 1000)
            
            violation_count = 0
            new_violations = []
            
            for box in results.boxes:
                cls_id = int(box.cls[0])
                class_name = CLASS_NAMES[cls_id]
                confidence = float(box.conf[0])
                
                is_violation = "NO" in class_name.upper() or "VIOLATION" in class_name.upper()
                
                if is_violation:
                    violation_count += 1
                    current_save_time = time.time()
                    save_key = f"{cam_id}_{class_name}"
                    
                    if save_key not in last_saved_time or (current_save_time - last_saved_time[save_key] > 5.0):
                        last_saved_time[save_key] = current_save_time
                        now = datetime.now()
                        time_str = now.strftime("%H%M%S")
                        
                        try:
                            safe_cam = "".join(c if c.isalnum() else "_" for c in cam_name)
                            safe_class = "".join(c if c.isalnum() else "_" for c in class_name)
                            img_filename = f"{time_str}_{safe_cam}_{safe_class}.jpg"
                            img_path = os.path.join(SAVE_DIR, img_filename)
                            await loop.run_in_executor(executor, cv2.imwrite, img_path, annotated_frame)
                            img_web_url = f"/violations/{img_filename}"
                            
                            new_violations.append({
                                "time": now.strftime("%H:%M:%S"),
                                "camera": cam_name,
                                "type": class_name,
                                "conf": round(confidence, 2),
                                "img_url": img_web_url
                            })
                        except Exception as e:
                            print(f"[ERROR] Saving image failed: {e}")
            
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 40]
            _, buffer = await loop.run_in_executor(
                executor, cv2.imencode, '.jpg', annotated_frame, encode_param
            )
            img_base64 = base64.b64encode(buffer).decode('utf-8')
            
            payload = {
                "frame": img_base64,
                "latency": latency,
                "objects": len(results.boxes),
                "violations": violation_count,
                "new_violations": new_violations
            }
            
            if websocket.client_state.name == "CONNECTED":
                await websocket.send_text(json.dumps(payload))
            
            await asyncio.sleep(0.001)
            
    except WebSocketDisconnect:
        print(f"Client disconnected from {cam_name}")
    except Exception as e:
        print(f"[ERROR] Stream error for {cam_name}: {e}")
    finally:
        if cam_id in active_cameras:
            active_cameras[cam_id]["running"] = False
            active_cameras[cam_id]["stream"].stop()
            del active_cameras[cam_id]


@app.websocket("/ws/{cam_id}")
async def websocket_endpoint(websocket: WebSocket, cam_id: str):
    await websocket.accept()
    await process_and_stream(cam_id, websocket)


@app.post("/api/start_camera")
async def start_camera(data: dict):
    cam_id = str(data.get("id"))
    url = data.get("url")
    name = data.get("name", cam_id)
    
    if cam_id in active_cameras:
        return {"status": "already_running"}
    
    decoded_url = urllib.parse.unquote(url)
    print(f"[INFO] Original URL: {url}")
    print(f"[INFO] Decoded URL:  {decoded_url}")
    
    os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp'
    
    stream = CameraStream(decoded_url, name)
    
    max_wait = 5
    start_wait = time.time()
    
    while time.time() - start_wait < max_wait:
        if stream.is_connected():
            print(f"[OK] Camera connected successfully: {name}")
            active_cameras[cam_id] = {
                "stream": stream,
                "running": True,
                "name": name
            }
            return {"status": "started"}
        time.sleep(0.1)
    
    stream.stop()
    print(f"[ERROR] Camera connection timeout: {name}")
    return {"status": "connection_failed", "message": "Cannot connect to RTSP stream"}


@app.get("/")
async def get():
    return FileResponse("index.html")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, ws_ping_interval=10, ws_ping_timeout=5)