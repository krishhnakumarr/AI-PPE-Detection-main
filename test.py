import cv2
import urllib.parse

url = "rtsp://admin:admin%40123@10.144.58.60:554/stream1"
decoded_url = urllib.parse.unquote(url)
print(f"Testing: {decoded_url}")

cap = cv2.VideoCapture(decoded_url, cv2.CAP_FFMPEG)
print(f"Opened: {cap.isOpened()}")

if cap.isOpened():
    ret, frame = cap.read()
    print(f"Got frame: {ret}")
    cap.release()