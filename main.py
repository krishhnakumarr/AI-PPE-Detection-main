import cv2
import asyncio
import json
import time
import base64
import os
import math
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

MODEL_PATH = "best.pt"
model = YOLO(MODEL_PATH)
CLASS_NAMES = model.names

SAVE_DIR = "violations"
os.makedirs(SAVE_DIR, exist_ok=True)
app.mount("/violations", StaticFiles(directory=SAVE_DIR), name="violations")

active_cameras = {}
last_saved_time = {}
executor = ThreadPoolExecutor(max_workers=8)

# ==========================================
# STOCK MONITORING TRACKER
# ==========================================
class SimpleTracker:
    def __init__(self, max_dist=50, max_disappeared=15):
        self.next_id = 0
        self.objects = {} 
        self.disappeared = {} 
        self.max_dist = max_dist
        self.max_disappeared = max_disappeared
        self.counted_ids = set() 

    def update(self, bboxes):
        centroids = [(int((b[0]+b[2])/2), int((b[1]+b[3])/2)) for b in bboxes]
        for oid in list(self.disappeared.keys()):
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.max_disappeared:
                del self.objects[oid]
                del self.disappeared[oid]
                self.counted_ids.discard(oid)
        used_oids = set()
        for c in centroids:
            best_oid, best_dist = None, self.max_dist
            for oid, oc in self.objects.items():
                if oid in used_oids: continue
                d = math.sqrt((c[0]-oc[0])**2 + (c[1]-oc[1])**2)
                if d < best_dist: best_dist, best_oid = d, oid
            if best_oid is not None:
                self.objects[best_oid] = c
                self.disappeared[best_oid] = 0
                used_oids.add(best_oid)
            else:
                self.objects[self.next_id] = c
                self.disappeared[self.next_id] = 0
                used_oids.add(self.next_id)
                self.next_id += 1
        return self.objects

# ==========================================
# RTSP READER
# ==========================================
class CameraStream:
    def __init__(self, src, name):
        self.src = src
        self.name = name
        self.cap = None
        self.q = queue.Queue(maxsize=1)
        self.running = True
        self.connected = False
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        self.cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
        if not self.cap.isOpened(): self.connected = False; return
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.connected = True
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                self.cap.release()
                time.sleep(1)
                self.cap = cv2.VideoCapture(self.src, cv2.CAP_FFMPEG)
                if self.cap.isOpened(): self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1); self.connected = True; continue
                else: self.connected = False; break
            if self.q.full():
                try: self.q.get_nowait()
                except queue.Empty: pass
            self.q.put(frame)

    def read(self, timeout=2.0):
        try: return self.q.get(timeout=timeout)
        except queue.Empty: return None

    def is_connected(self): return self.connected
    def stop(self):
        self.running = False
        if self.cap and self.cap.isOpened(): self.cap.release()

# ==========================================
# SAFETY MONITORING WEBSOCKET
# ==========================================
async def process_and_stream(cam_id: str, websocket: WebSocket):
    cam_data = active_cameras.get(cam_id)
    if not cam_data: return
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
                try: await websocket.send_text(json.dumps({"error": "Camera disconnected", "frame": "", "latency": 0, "objects": 0, "violations": 0, "new_violations": []}))
                except: pass
                await asyncio.sleep(2); continue
            if current_time - last_frame_time < frame_interval: await asyncio.sleep(0.001); continue
            frame = await loop.run_in_executor(executor, stream.read)
            if frame is None: continue
            last_frame_time = current_time
            start_time = time.time()
            results = await loop.run_in_executor(executor, model, frame)
            if hasattr(results, '__len__'): results = results[0]
            annotated_frame = await loop.run_in_executor(executor, results.plot)
            latency = int((time.time() - start_time) * 1000)
            violation_count, new_violations = 0, []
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
                            new_violations.append({"time": now.strftime("%H:%M:%S"), "camera": cam_name, "type": class_name, "conf": round(confidence, 2), "img_url": img_web_url})
                        except Exception as e: print(f"[ERROR] Saving image failed: {e}")
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 40]
            _, buffer = await loop.run_in_executor(executor, cv2.imencode, '.jpg', annotated_frame, encode_param)
            payload = {"frame": base64.b64encode(buffer).decode('utf-8'), "latency": latency, "objects": len(results.boxes), "violations": violation_count, "new_violations": new_violations}
            if websocket.client_state.name == "CONNECTED": await websocket.send_text(json.dumps(payload))
            await asyncio.sleep(0.001)
    except WebSocketDisconnect: pass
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
    if cam_id in active_cameras: return {"status": "already_running"}
    decoded_url = urllib.parse.unquote(url)
    os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp'
    stream = CameraStream(decoded_url, name)
    start_wait = time.time()
    while time.time() - start_wait < 5:
        if stream.is_connected():
            active_cameras[cam_id] = {"stream": stream, "running": True, "name": name}
            return {"status": "started"}
        time.sleep(0.1)
    stream.stop()
    return {"status": "connection_failed", "message": "Cannot connect to RTSP stream"}

# ==========================================
# STOCK MONITORING WEBSOCKET
# ==========================================
@app.websocket("/ws/stock/{cam_id}")
async def stock_websocket_endpoint(websocket: WebSocket, cam_id: str):
    await websocket.accept()
    tracker = SimpleTracker(max_dist=60, max_disappeared=10)
    stock_counts = {}
    roi = None
    stream = None
    loop = asyncio.get_event_loop()
    processing = False
    try:
        while True:
            try:
                msg = await asyncio.wait_for(websocket.receive_text(), timeout=0.01)
                data = json.loads(msg)
                if data["action"] == "start":
                    decoded_url = urllib.parse.unquote(data["url"])
                    os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = 'rtsp_transport;tcp'
                    stream = CameraStream(decoded_url, cam_id)
                    processing = True
                elif data["action"] == "set_roi":
                    roi = data["roi"]
                    tracker = SimpleTracker(max_dist=60, max_disappeared=10)
                    stock_counts = {}
                elif data["action"] == "stop": break
            except asyncio.TimeoutError: pass
            
            if processing and roi and stream and stream.is_connected():
                frame = await loop.run_in_executor(executor, stream.read)
                if frame is None: continue
                h, w = frame.shape[:2]
                x1, y1, x2, y2 = int(roi[0]*w), int(roi[1]*h), int(roi[2]*w), int(roi[3]*h)
                results = await loop.run_in_executor(executor, model, frame)
                results = results[0]
                roi_data = []
                for box in results.boxes:
                    bx1, by1, bx2, by2 = map(int, box.xyxy[0])
                    cx, cy = (bx1+bx2)//2, (by1+by2)//2
                    if x1 <= cx <= x2 and y1 <= cy <= y2:
                        roi_data.append({'box': [bx1, by1, bx2, by2], 'cls_id': int(box.cls[0])})
                roi_boxes = [rd['box'] for rd in roi_data]
                tracker.update(roi_boxes)
                stock_update = None
                for oid, centroid in tracker.objects.items():
                    if oid not in tracker.counted_ids:
                        tracker.counted_ids.add(oid)
                        best_idx, min_dist = -1, float('inf')
                        for i, rd in enumerate(roi_data):
                            bx1, by1, bx2, by2 = rd['box']
                            cx, cy = (bx1+bx2)/2.0, (by1+by2)/2.0
                            dist = math.sqrt((cx - centroid[0])**2 + (cy - centroid[1])**2)
                            if dist < min_dist: min_dist, best_idx = dist, i
                        if best_idx != -1:
                            class_name = CLASS_NAMES[roi_data[best_idx]['cls_id']]
                            if class_name not in stock_counts: stock_counts[class_name] = {"count": 0, "image": None}
                            stock_counts[class_name]["count"] += 1
                            bx1, by1, bx2, by2 = roi_data[best_idx]['box']
                            crop = frame[max(0,by1):min(h,by2), max(0,bx1):min(w,bx2)]
                            _, buffer = cv2.imencode('.jpg', crop, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                            img_b64 = base64.b64encode(buffer).decode('utf-8')
                            stock_counts[class_name]["image"] = img_b64
                            stock_update = {"item": class_name, "count": stock_counts[class_name]["count"], "image": img_b64}
                annotated_frame = await loop.run_in_executor(executor, results.plot)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                cv2.putText(annotated_frame, "COUNTING ZONE", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                _, buffer = await loop.run_in_executor(executor, cv2.imencode, '.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 50])
                payload = {"frame": base64.b64encode(buffer).decode('utf-8'), "stock_update": stock_update}
                await websocket.send_text(json.dumps(payload))
            else: await asyncio.sleep(0.01)
    except WebSocketDisconnect: pass
    finally:
        if stream: stream.stop()

# ==========================================
# PAGES ROUTES
# ==========================================
@app.get("/")
async def get_safety_page():
    return FileResponse("index.html")

@app.get("/stock")
async def get_stock_page():
    return FileResponse("stock.html")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, ws_ping_interval=10, ws_ping_timeout=5)