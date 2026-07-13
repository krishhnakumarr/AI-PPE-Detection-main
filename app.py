import streamlit as st
import cv2
import tempfile
from ultralytics import YOLO
import os
import time
import pandas as pd
from datetime import datetime
import numpy as np  
from streamlit_extras.colored_header import colored_header
from streamlit_extras.metric_cards import style_metric_cards
from streamlit_extras.stylable_container import stylable_container
import threading
import queue
from PIL import Image
import glob

# Load YOLOv8 model
MODEL_PATH = "best.pt"
if not os.path.exists(MODEL_PATH):
    st.error(f"❌ Model file not found at: {os.path.abspath(MODEL_PATH)}")
    st.stop()

model = YOLO(MODEL_PATH)
CLASS_NAMES = model.names

# Configuration
LOG_FILE = "violation_logs.csv"
VIOLATION_IMAGE_FOLDER = "violation_images"
MASTER_EXCEL = "camera_master.xlsx"

# Create violation image folder
if not os.path.exists(VIOLATION_IMAGE_FOLDER):
    os.makedirs(VIOLATION_IMAGE_FOLDER)
    print(f"Created folder: {VIOLATION_IMAGE_FOLDER}")

# Set page config
st.set_page_config(
    page_title="KOMATSU AI Surveillance",
    layout="wide",
    page_icon="🏗️",
    initial_sidebar_state="expanded"
)

# Komatsu Brand Colors - NO BLACK
KOMATSU_BLUE = "#000A9E"      # Gloria Blue
KOMATSU_DARK_BLUE = "#001A6E"  # Darker blue (instead of black)
KOMATSU_MID_BLUE = "#1E3A8A"   # Mid blue
KOMATSU_LIGHT_BLUE = "#3B82F6" # Light blue
KOMATSU_SKY_BLUE = "#60A5FA"   # Sky blue
KOMATSU_NAVY = "#1E293B"       # Navy (very dark blue, not black)
KOMATSU_ACCENT = "#F59E0B"     # Amber accent
KOMATSU_ORANGE = "#F97316"     # Orange
KOMATSU_GRAY = "#64748B"       # Slate gray
KOMATSU_LIGHT_GRAY = "#F1F5F9" # Very light gray
KOMATSU_WHITE = "#FFFFFF"
KOMATSU_SUCCESS = "#10B981"    # Emerald green
KOMATSU_WARNING = "#FBBF24"    # Yellow
KOMATSU_DANGER = "#EF4444"     # Red

# Custom CSS - Komatsu Style (No Black)
st.markdown(f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
        
        /* Global */
        .main {{
            background: linear-gradient(180deg, {KOMATSU_LIGHT_GRAY} 0%, #E2E8F0 100%) !important;
            color: {KOMATSU_NAVY};
            font-family: 'Inter', 'Segoe UI', sans-serif;
        }}

        /* Komatsu Header */
        .komatsu-header {{
            background: linear-gradient(135deg, {KOMATSU_BLUE} 0%, {KOMATSU_MID_BLUE} 50%, {KOMATSU_DARK_BLUE} 100%);
            padding: 25px 35px;
            border-radius: 16px;
            margin-bottom: 30px;
            box-shadow: 0 8px 32px rgba(0, 10, 158, 0.25);
            position: relative;
            overflow: hidden;
        }}

        .komatsu-header::before {{
            content: '';
            position: absolute;
            top: -50%;
            right: -10%;
            width: 300px;
            height: 300px;
            background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
            border-radius: 50%;
        }}

        .komatsu-header::after {{
            content: '';
            position: absolute;
            bottom: -30%;
            left: 20%;
            width: 200px;
            height: 200px;
            background: radial-gradient(circle, rgba(255,255,255,0.05) 0%, transparent 70%);
            border-radius: 50%;
        }}

        .header-content {{
            position: relative;
            z-index: 1;
        }}

        .komatsu-logo-text {{
            font-family: 'Inter', sans-serif;
            font-size: 2.8rem;
            font-weight: 800;
            color: white;
            letter-spacing: 3px;
            text-transform: uppercase;
            text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
        }}

        .komatsu-logo-text span {{
            color: {KOMATSU_ACCENT};
        }}

        .header-subtitle {{
            color: rgba(255, 255, 255, 0.9);
            font-size: 1rem;
            margin-top: 8px;
            font-weight: 400;
            letter-spacing: 0.5px;
        }}

        .header-badge {{
            display: inline-block;
            background: {KOMATSU_ACCENT};
            color: white;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.75rem;
            font-weight: 600;
            margin-left: 10px;
            text-transform: uppercase;
        }}

        /* Buttons */
        .stButton>button {{
            background: linear-gradient(135deg, {KOMATSU_BLUE} 0%, {KOMATSU_LIGHT_BLUE} 100%) !important;
            color: white !important;
            border-radius: 10px !important;
            padding: 12px 28px !important;
            font-weight: 600 !important;
            border: none !important;
            transition: all 0.3s ease !important;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            font-family: 'Inter', sans-serif;
        }}

        .stButton>button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(0, 10, 158, 0.35) !important;
        }}

        .stButton>button[type="secondary"],
        .stButton>button.secondary {{
            background: {KOMATSU_WHITE} !important;
            color: {KOMATSU_BLUE} !important;
            border: 2px solid {KOMATSU_BLUE} !important;
        }}

        /* Inputs */
        .stSelectbox, .stTextInput, .stFileUploader {{
            background-color: {KOMATSU_WHITE} !important;
            border-radius: 10px !important;
            border: 2px solid #CBD5E1 !important;
        }}

        .stSelectbox:focus-within, .stTextInput:focus-within {{
            border-color: {KOMATSU_BLUE} !important;
            box-shadow: 0 0 0 3px rgba(0, 10, 158, 0.1) !important;
        }}

        /* Metric Cards */
        .css-1v3fvcr {{
            padding: 1.5rem !important;
            border-radius: 12px !important;
            background: {KOMATSU_WHITE} !important;
            box-shadow: 0 4px 16px rgba(0, 10, 158, 0.08) !important;
            border: none !important;
            border-left: 5px solid {KOMATSU_BLUE} !important;
        }}

        /* Violation Cards */
        .violation-card {{
            border-left: 5px solid {KOMATSU_DANGER};
            background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%);
            padding: 18px 22px;
            margin-bottom: 14px;
            border-radius: 12px;
            color: {KOMATSU_NAVY};
            box-shadow: 0 4px 12px rgba(239, 68, 68, 0.15);
        }}

        .violation-card strong {{
            color: {KOMATSU_DANGER};
        }}

        .success-card {{
            border-left: 5px solid {KOMATSU_SUCCESS};
            background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
            padding: 18px 22px;
            margin-bottom: 14px;
            border-radius: 12px;
            color: {KOMATSU_NAVY};
            box-shadow: 0 4px 12px rgba(16, 185, 129, 0.15);
        }}

        .info-card {{
            border-left: 5px solid {KOMATSU_LIGHT_BLUE};
            background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%);
            padding: 18px 22px;
            margin-bottom: 14px;
            border-radius: 12px;
            color: {KOMATSU_NAVY};
            box-shadow: 0 4px 12px rgba(59, 130, 246, 0.15);
        }}

        /* Sidebar - Blue Theme (No Black) */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {KOMATSU_DARK_BLUE} 0%, {KOMATSU_MID_BLUE} 100%) !important;
        }}

        section[data-testid="stSidebar"] * {{
            color: white !important;
        }}

        .sidebar-header {{
            background: rgba(255, 255, 255, 0.15);
            backdrop-filter: blur(10px);
            padding: 16px 20px;
            border-radius: 12px;
            margin-bottom: 20px;
            text-align: center;
            border: 1px solid rgba(255, 255, 255, 0.1);
        }}

        .sidebar-header h3 {{
            color: white !important;
            margin: 0 !important;
            font-size: 1rem !important;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            font-weight: 600;
        }}

        .sidebar-logo {{
            text-align: center;
            padding: 20px 0;
        }}

        .sidebar-logo-text {{
            font-family: 'Inter', sans-serif;
            font-size: 2rem;
            font-weight: 800;
            color: white;
            letter-spacing: 4px;
            text-transform: uppercase;
        }}

        .sidebar-logo-text span {{
            color: {KOMATSU_ACCENT};
        }}

        .stRadio [data-baseweb="radio"] {{
            background-color: rgba(255, 255, 255, 0.08) !important;
            border-radius: 10px !important;
            padding: 12px 16px !important;
            margin-bottom: 8px !important;
            border: 1px solid rgba(255, 255, 255, 0.05) !important;
            transition: all 0.2s ease !important;
        }}

        .stRadio [data-baseweb="radio"]:hover {{
            background-color: rgba(255, 255, 255, 0.15) !important;
        }}

        /* Headers */
        h1, h2, h3, h4 {{
            color: {KOMATSU_BLUE} !important;
            font-weight: 700 !important;
        }}

        /* Alert Boxes */
        .stInfo {{
            background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%) !important;
            border-left: 4px solid {KOMATSU_LIGHT_BLUE} !important;
            color: {KOMATSU_NAVY} !important;
            border-radius: 10px !important;
        }}

        .stWarning {{
            background: linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%) !important;
            border-left: 4px solid {KOMATSU_WARNING} !important;
            color: {KOMATSU_NAVY} !important;
            border-radius: 10px !important;
        }}

        .stError {{
            background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%) !important;
            border-left: 4px solid {KOMATSU_DANGER} !important;
            color: {KOMATSU_NAVY} !important;
            border-radius: 10px !important;
        }}

        .stSuccess {{
            background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%) !important;
            border-left: 4px solid {KOMATSU_SUCCESS} !important;
            color: {KOMATSU_NAVY} !important;
            border-radius: 10px !important;
        }}

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
            background: transparent;
        }}

        .stTabs [data-baseweb="tab"] {{
            border-radius: 10px 10px 0 0 !important;
            background-color: #CBD5E1 !important;
            color: {KOMATSU_NAVY} !important;
            padding: 14px 28px !important;
            font-weight: 600 !important;
            font-size: 0.95rem !important;
        }}

        .stTabs [aria-selected="true"] {{
            background: linear-gradient(135deg, {KOMATSU_BLUE} 0%, {KOMATSU_LIGHT_BLUE} 100%) !important;
            color: white !important;
        }}

        /* Camera Grid */
        .camera-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }}

        .camera-card {{
            background: white;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 4px 16px rgba(0, 10, 158, 0.1);
            border: 2px solid transparent;
            transition: all 0.3s ease;
        }}

        .camera-card:hover {{
            border-color: {KOMATSU_BLUE};
            box-shadow: 0 8px 24px rgba(0, 10, 158, 0.15);
        }}

        .camera-header {{
            background: linear-gradient(135deg, {KOMATSU_BLUE} 0%, {KOMATSU_MID_BLUE} 100%);
            padding: 12px 16px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }}

        .camera-name {{
            color: white;
            font-weight: 600;
            font-size: 0.95rem;
        }}

        .camera-status {{
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: {KOMATSU_SUCCESS};
            animation: pulse 2s infinite;
        }}

        @keyframes pulse {{
            0% {{ opacity: 1; }}
            50% {{ opacity: 0.5; }}
            100% {{ opacity: 1; }}
        }}

        /* Divider */
        .komatsu-divider {{
            height: 2px;
            background: linear-gradient(90deg, {KOMATSU_BLUE} 0%, {KOMATSU_SKY_BLUE} 50%, transparent 100%);
            margin: 25px 0;
            border-radius: 2px;
        }}

        /* Upload Container */
        .upload-box {{
            border: 3px dashed {KOMATSU_SKY_BLUE} !important;
            border-radius: 16px !important;
            padding: 40px !important;
            background: linear-gradient(135deg, #F8FAFF 0%, #FFFFFF 100%) !important;
            text-align: center;
            transition: all 0.3s ease;
        }}

        .upload-box:hover {{
            border-color: {KOMATSU_BLUE} !important;
            background: linear-gradient(135deg, #EFF6FF 0%, #FFFFFF 100%) !important;
        }}

        /* Footer */
        .komatsu-footer {{
            background: linear-gradient(135deg, {KOMATSU_BLUE} 0%, {KOMATSU_MID_BLUE} 50%, {KOMATSU_DARK_BLUE} 100%);
            padding: 30px;
            border-radius: 16px;
            margin-top: 40px;
            text-align: center;
            position: relative;
            overflow: hidden;
        }}

        .komatsu-footer::before {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: linear-gradient(90deg, {KOMATSU_ACCENT} 0%, {KOMATSU_ORANGE} 100%);
        }}

        /* Excel Upload Area */
        .excel-upload-area {{
            background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
            border: 2px solid {KOMATSU_SUCCESS};
            border-radius: 16px;
            padding: 25px;
            margin-bottom: 20px;
        }}

        /* Camera Table */
        .camera-table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}

        .camera-table th {{
            background: {KOMATSU_BLUE};
            color: white;
            padding: 12px 16px;
            text-align: left;
            font-weight: 600;
        }}

        .camera-table td {{
            padding: 12px 16px;
            border-bottom: 1px solid #E2E8F0;
            color: {KOMATSU_NAVY};
        }}

        .camera-table tr:hover td {{
            background: #F1F5F9;
        }}

        /* Status badges */
        .status-online {{
            display: inline-block;
            background: #D1FAE5;
            color: #065F46;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 600;
        }}

        .status-offline {{
            display: inline-block;
            background: #FEE2E2;
            color: #991B1B;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.8rem;
            font-weight: 600;
        }}

        /* Image gallery */
        .image-gallery {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 15px;
            padding: 15px 0;
        }}

        .image-item {{
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            transition: transform 0.2s ease;
        }}

        .image-item:hover {{
            transform: scale(1.02);
        }}

        .image-item img {{
            width: 100%;
            height: 150px;
            object-fit: cover;
        }}

        .image-item p {{
            padding: 8px 12px;
            margin: 0;
            font-size: 0.8rem;
            color: {KOMATSU_NAVY};
            background: white;
        }}
    </style>
""", unsafe_allow_html=True)

# Function to load cameras from Excel
def load_cameras_from_excel(excel_path):
    """Load camera configurations from Excel file"""
    cameras = []
    try:
        df = pd.read_excel(excel_path)
        # Expected columns: Camera_ID, Camera_Name, RTSP_URL, Location, Status
        required_columns = ['Camera_ID', 'Camera_Name', 'RTSP_URL']
        
        for col in required_columns:
            if col not in df.columns:
                st.error(f"❌ Missing required column: {col}")
                return []
        
        for _, row in df.iterrows():
            camera = {
                'id': str(row['Camera_ID']),
                'name': str(row['Camera_Name']),
                'rtsp_url': str(row['RTSP_URL']),
                'location': str(row.get('Location', 'N/A')),
                'status': str(row.get('Status', 'Active'))
            }
            cameras.append(camera)
        
        return cameras
    except FileNotFoundError:
        return []
    except Exception as e:
        st.error(f"❌ Error reading Excel: {e}")
        return []

# Function to create sample Excel template
def create_sample_excel():
    """Create a sample Excel template for cameras"""
    sample_data = {
        'Camera_ID': ['CAM001', 'CAM002', 'CAM003', 'CAM004'],
        'Camera_Name': ['Main Entrance', 'Workshop Area', 'Parking Lot', 'Warehouse'],
        'RTSP_URL': [
            'rtsp://admin:password@192.168.1.100:554/stream1',
            'rtsp://admin:password@192.168.1.101:554/stream1',
            'rtsp://admin:password@192.168.1.102:554/stream1',
            'rtsp://admin:password@192.168.1.103:554/stream1'
        ],
        'Location': ['Building A - Ground Floor', 'Building B - Workshop', 'Outdoor - Parking', 'Building C - Storage'],
        'Status': ['Active', 'Active', 'Active', 'Active']
    }
    df = pd.DataFrame(sample_data)
    df.to_excel('camera_master.xlsx', index=False)
    return df

# Function to save violation image
def save_violation_image(frame, camera_name, violation_type, confidence):
    """Save violation image to local folder"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_camera_name = camera_name.replace(" ", "_").replace("/", "-")
    safe_violation = violation_type.replace(" ", "_").replace("/", "-")
    
    filename = f"{timestamp}_{safe_camera_name}_{safe_violation}_{int(confidence*100)}%.jpg"
    filepath = os.path.join(VIOLATION_IMAGE_FOLDER, filename)
    
    # Save the image
    cv2.imwrite(filepath, frame)
    
    return filepath

# Violation logger with image saving
def log_violation(class_name, confidence, frame=None, camera_name="Unknown"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    image_path = "N/A"
    
    # Save violation image if frame is provided
    if frame is not None:
        image_path = save_violation_image(frame, camera_name, class_name, confidence)
    
    entry = pd.DataFrame([[
        timestamp, 
        class_name, 
        round(confidence, 2),
        camera_name,
        image_path
    ]], columns=["Timestamp", "Violation", "Confidence", "Camera", "Image_Path"])
    
    if not os.path.exists(LOG_FILE):
        entry.to_csv(LOG_FILE, index=False)
    else:
        try:
            existing = pd.read_csv(LOG_FILE)
            if not all(col in existing.columns for col in ["Timestamp", "Violation", "Confidence", "Camera", "Image_Path"]):
                entry.to_csv(LOG_FILE, index=False)
            else:
                entry.to_csv(LOG_FILE, mode='a', header=False, index=False)
        except:
            entry.to_csv(LOG_FILE, index=False)
    
    return image_path

# Frame processor with image saving
def process_frame(frame, camera_name="Unknown", save_images=True):
    results = model(frame)[0]
    annotated_frame = results.plot()
    
    violation_count = 0
    violation_images = []
    
    for box in results.boxes:
        cls_id = int(box.cls[0])
        class_name = CLASS_NAMES[cls_id]
        confidence = float(box.conf[0])
        
        if "NO" in class_name.upper():
            if save_images:
                image_path = log_violation(class_name, confidence, annotated_frame, camera_name)
                violation_images.append(image_path)
            else:
                log_violation(class_name, confidence, None, camera_name)
            violation_count += 1
    
    return annotated_frame, results, violation_count, violation_images

# Video stream handler for single camera
def display_video(video_source, camera_name="Camera"):
    cap = cv2.VideoCapture(video_source)
    
    if not cap.isOpened():
        st.error(f"❌ Cannot open camera: {camera_name}")
        return
    
    st_frame = st.empty()
    stop_button = st.button(f"🛑 Stop {camera_name}", key=f"stop_{camera_name}")
    
    fail_count = 0
    metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
    
    while cap.isOpened():
        if stop_button:
            break

        ret, frame = cap.read()
        if not ret:
            fail_count += 1
            if fail_count > 10:
                st.warning(f"⚠️ Stream lost for {camera_name}")
                break
            continue
        fail_count = 0

        start_time = time.time()
        annotated_frame, results, violation_count, violation_images = process_frame(frame, camera_name)
        processing_time = time.time() - start_time
        
        with metrics_col1:
            st.metric("⏱️ Time", f"{processing_time*1000:.1f} ms")
        with metrics_col2:
            st.metric("🔍 Objects", len(results.boxes))
        with metrics_col3:
            st.metric("⚠️ Violations", violation_count, delta_color="inverse" if violation_count > 0 else "off")
        
        style_metric_cards(
            background_color=KOMATSU_WHITE,
            border_left_color=KOMATSU_DANGER if violation_count > 0 else KOMATSU_SUCCESS,
            box_shadow="0 4px 16px rgba(0, 10, 158, 0.08)"
        )
        
        st_frame.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), 
                      channels="RGB", use_container_width=True)
        time.sleep(0.03)

    cap.release()

# Multi-camera display
def display_multi_camera(cameras, max_cameras=4):
    """Display multiple camera feeds in a grid"""
    
    # Create columns for camera grid
    cols = st.columns(min(len(cameras), max_cameras))
    
    stop_buttons = {}
    frame_containers = {}
    metrics_containers = {}
    
    for i, camera in enumerate(cameras[:max_cameras]):
        col_idx = i % max_cameras
        with cols[col_idx]:
            # Camera header
            st.markdown(f"""
            <div style="background: linear-gradient(135deg, {KOMATSU_BLUE} 0%, {KOMATSU_MID_BLUE} 100%); 
                        padding: 12px 16px; border-radius: 10px 10px 0 0; 
                        display: flex; justify-content: space-between; align-items: center;">
                <span style="color: white; font-weight: 600;">📹 {camera['name']}</span>
                <span style="width: 10px; height: 10px; background: {KOMATSU_SUCCESS}; border-radius: 50%;"></span>
            </div>
            """, unsafe_allow_html=True)
            
            frame_containers[camera['id']] = st.empty()
            stop_buttons[camera['id']] = st.button(
                f"🛑 Stop", 
                key=f"stop_{camera['id']}",
                use_container_width=True
            )
    
    # Initialize video captures
    caps = {}
    for camera in cameras[:max_cameras]:
        cap = cv2.VideoCapture(camera['rtsp_url'])
        if cap.isOpened():
            caps[camera['id']] = cap
        else:
            st.warning(f"⚠️ Cannot connect to {camera['name']}")
    
    # Stream loop
    fail_counts = {cam_id: 0 for cam_id in caps.keys()}
    
    while any(cap.isOpened() for cap in caps.values()):
        all_stopped = True
        
        for camera in cameras[:max_cameras]:
            cam_id = camera['id']
            
            if cam_id not in caps or not caps[cam_id].isOpened():
                continue
            
            if stop_buttons.get(cam_id, False):
                caps[cam_id].release()
                frame_containers[cam_id].warning(f"⏹️ {camera['name']} stopped")
                continue
            
            all_stopped = False
            ret, frame = caps[cam_id].read()
            
            if not ret:
                fail_counts[cam_id] += 1
                if fail_counts[cam_id] > 15:
                    frame_containers[cam_id].error(f"❌ {camera['name']} - Connection lost")
                    caps[cam_id].release()
                continue
            fail_counts[cam_id] = 0
            
            # Process frame
            annotated_frame, results, violation_count, _ = process_frame(frame, camera['name'])
            
            # Display
            with frame_containers[cam_id].container():
                st.image(
                    cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                    channels="RGB",
                    use_container_width=True
                )
                # Mini metrics
                m1, m2, m3 = st.columns(3)
                m1.metric("Obj", len(results.boxes))
                m2.metric("Viol.", violation_count)
                m3.metric("Status", "🟢" if violation_count == 0 else "🔴")
        
        if all_stopped:
            break
        
        time.sleep(0.05)
    
    # Release all captures
    for cap in caps.values():
        if cap.isOpened():
            cap.release()

# Image processor
def process_image(image_path, camera_name="Upload"):
    frame = cv2.imread(image_path)
    start_time = time.time()
    annotated_frame, results, violation_count, violation_images = process_frame(frame, camera_name)
    processing_time = time.time() - start_time
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("⏱️ Processing Time", f"{processing_time*1000:.1f} ms")
    with col2:
        st.metric("⚠️ Violations", violation_count)
    
    style_metric_cards(
        background_color=KOMATSU_WHITE,
        border_left_color=KOMATSU_SUCCESS if violation_count == 0 else KOMATSU_DANGER,
        box_shadow="0 4px 16px rgba(0, 10, 158, 0.08)"
    )
    
    return annotated_frame, violation_images

# Get saved violation images
def get_violation_images():
    """Get list of saved violation images"""
    images = []
    for ext in ['*.jpg', '*.jpeg', '*.png']:
        images.extend(glob.glob(os.path.join(VIOLATION_IMAGE_FOLDER, ext)))
    images.sort(reverse=True)  # Newest first
    return images[:20]  # Return latest 20

# ==================== MAIN UI ====================

# Main Header
st.markdown(f"""
    <div class="komatsu-header">
        <div class="header-content">
            <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 15px;">
                <div>
                    <div class="komatsu-logo-text">
                        KOMATSU<span>.</span>
                    </div>
                    <p class="header-subtitle">
                        🏗️ AI CCTV Surveillance System <span class="header-badge">Live</span>
                    </p>
                </div>
                <div style="text-align: right; color: rgba(255,255,255,0.8); font-size: 0.85rem;">
                    <p style="margin: 0;">📊 Real-time PPE Compliance Monitoring</p>
                    <p style="margin: 5px 0 0 0;">🤖 Powered by YOLOv8 Neural Network</p>
                </div>
            </div>
        </div>
    </div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    # Logo
    st.markdown(f"""
    <div class="sidebar-logo">
        <div class="sidebar-logo-text">
            KOMATSU<span>.</span>
        </div>
        <p style="color: rgba(255,255,255,0.6); margin: 5px 0 0 0; font-size: 0.8rem; letter-spacing: 2px;">
            INTELLIGENT SOLUTIONS
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="komatsu-divider"></div>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="sidebar-header">
        <h3>⚙️ Configuration</h3>
    </div>
    """, unsafe_allow_html=True)
    
    source_type = st.radio(
        "Select Input Source",
        ['Multi-Camera (Excel)', 'Single RTSP Camera', 'Browser Webcam', 'Upload Video', 'Upload Image', 'OpenCV Webcam'],
        index=0,
        help="Choose the source for surveillance feed"
    )
    
    st.markdown('<div class="komatsu-divider"></div>', unsafe_allow_html=True)
    
    # System Status
    st.markdown("""
    <div class="sidebar-header">
        <h3>📊 System Status</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Count saved images
    saved_images_count = len(glob.glob(os.path.join(VIOLATION_IMAGE_FOLDER, '*.*')))
    
    s1, s2 = st.columns(2)
    s1.metric("Model", "YOLOv8")
    s2.metric("Images", saved_images_count)
    
    s3, s4 = st.columns(2)
    s3.metric("Folder", "Active")
    s4.metric("Status", "🟢")
    
    st.markdown('<div class="komatsu-divider"></div>', unsafe_allow_html=True)
    
    # About
    st.markdown("""
    <div class="sidebar-header">
        <h3>ℹ️ Features</h3>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    ✅ Multi-Camera Support  
    📁 Excel Camera List  
    💾 Auto-Save Violations  
    📊 Real-time Analytics  
    📋 Violation Logging  
    🖼️ Image Gallery
    """)

# Main Content
tab1, tab2, tab3 = st.tabs(["📹 Live Monitoring", "📋 Violation Logs", "🖼️ Violation Images"])

with tab1:
    # Multi-Camera from Excel
    if source_type == 'Multi-Camera (Excel)':
        st.markdown("""
        <div class="excel-upload-area">
            <h3 style="margin: 0 0 10px 0; color: #065F46;">📁 Camera Master Excel Configuration</h3>
            <p style="margin: 0; color: #047857;">
                Upload your camera master Excel file or download the template to get started.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        col_upload, col_template = st.columns(2)
        
        with col_upload:
            excel_file = st.file_uploader(
                "Upload Camera Master Excel",
                type=["xlsx", "xls"],
                help="Excel with columns: Camera_ID, Camera_Name, RTSP_URL, Location, Status"
            )
        
        with col_template:
            st.markdown("""
            <div style="background: white; padding: 20px; border-radius: 12px; text-align: center; border: 2px dashed #CBD5E1;">
                <p style="margin: 0 0 15px 0; color: #64748B;">Required Excel Format:</p>
                <table style="width: 100%; border-collapse: collapse; font-size: 0.85rem;">
                    <tr style="background: #000A9E; color: white;">
                        <th style="padding: 8px; border: 1px solid #CBD5E1;">Camera_ID</th>
                        <th style="padding: 8px; border: 1px solid #CBD5E1;">Camera_Name</th>
                        <th style="padding: 8px; border: 1px solid #CBD5E1;">RTSP_URL</th>
                    </tr>
                    <tr>
                        <td style="padding: 8px; border: 1px solid #CBD5E1;">CAM001</td>
                        <td style="padding: 8px; border: 1px solid #CBD5E1;">Main Gate</td>
                        <td style="padding: 8px; border: 1px solid #CBD5E1; font-size: 0.75rem;">rtsp://...</td>
                    </tr>
                </table>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("📥 Download Template"):
                sample_df = create_sample_excel()
                st.success("✅ Template saved as 'camera_master.xlsx'")
        
        # Load and display cameras
        cameras = []
        
        if excel_file:
            # Save uploaded file
            temp_excel = os.path.join(tempfile.gettempdir(), excel_file.name)
            with open(temp_excel, 'wb') as f:
                f.write(excel_file.read())
            cameras = load_cameras_from_excel(temp_excel)
        elif os.path.exists(MASTER_EXCEL):
            cameras = load_cameras_from_excel(MASTER_EXCEL)
        
        if cameras:
            st.markdown(f"""
            <div class="info-card">
                <strong>📡 {len(cameras)} Camera(s) Loaded</strong><br>
                Ready to start multi-camera surveillance
            </div>
            """, unsafe_allow_html=True)
            
            # Display camera table
            st.markdown("### 📋 Registered Cameras")
            
            camera_df = pd.DataFrame(cameras)
            st.dataframe(
                camera_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "id": st.column_config.TextColumn("🆔 ID"),
                    "name": st.column_config.TextColumn("📹 Name"),
                    "rtsp_url": st.column_config.TextColumn("🔗 RTSP URL"),
                    "location": st.column_config.TextColumn("📍 Location"),
                    "status": st.column_config.TextColumn("📊 Status")
                }
            )
            
            st.markdown('<div class="komatsu-divider"></div>', unsafe_allow_html=True)
            
            # Start button
            col_start, col_count = st.columns([1, 2])
            with col_start:
                start_btn = st.button("🚀 Start All Cameras", type="primary", use_container_width=True)
            with col_count:
                max_cam = st.slider("Max Cameras to Display", 1, min(len(cameras), 6), min(len(cameras), 4))
            
            if start_btn:
                display_multi_camera(cameras, max_cam)
        else:
            st.markdown("""
            <div style="text-align: center; padding: 50px; background: white; border-radius: 16px; margin-top: 20px;">
                <p style="font-size: 4rem; margin-bottom: 15px;">📹</p>
                <h3 style="color: #000A9E; margin-bottom: 10px;">No Cameras Configured</h3>
                <p style="color: #64748B;">
                    Upload your camera master Excel file or download the template to add cameras.
                </p>
            </div>
            """, unsafe_allow_html=True)
    
    # Single RTSP Camera
    elif source_type == 'Single RTSP Camera':
        with stylable_container(
            key="rtsp_container",
            css_styles=f"""
                {{
                    border: 3px dashed {KOMATSU_SKY_BLUE} !important;
                    border-radius: 16px !important;
                    padding: 30px !important;
                    background: linear-gradient(135deg, #F8FAFF 0%, #FFFFFF 100%) !important;
                }}
            """
        ):
            col1, col2 = st.columns(2)
            with col1:
                rtsp_url = st.text_input(
                    "📡 RTSP Stream URL",
                    placeholder="rtsp://username:password@192.168.1.100:554/stream1",
                    help="Enter the RTSP URL of your IP camera"
                )
            with col2:
                camera_name = st.text_input(
                    "📝 Camera Name",
                    placeholder="Main Entrance",
                    value="Camera 1"
                )
            
            if rtsp_url:
                if st.button("🚀 Start RTSP Stream", type="primary", use_container_width=True):
                    display_video(rtsp_url, camera_name)
    
    # Browser Webcam
    elif source_type == 'Browser Webcam':
        st.info("📷 Captures single photos for PPE detection")
        
        captured_image = st.camera_input("📸 Take a photo for PPE detection")
        
        if captured_image:
            file_bytes = np.asarray(bytearray(captured_image.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            annotated_frame, results, violation_count, violation_images = process_frame(frame, "Browser Webcam")
            
            col1, col2 = st.columns(2)
            with col1:
                st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                        caption="KOMATSU AI Detection Results",
                        use_container_width=True)
            with col2:
                st.markdown("### 📊 Results")
                st.metric("Objects", len(results.boxes))
                st.metric("Violations", violation_count)
                
                if violation_images:
                    st.markdown("**💾 Images Saved:**")
                    for img_path in violation_images:
                        st.success(f"✅ {os.path.basename(img_path)}")
                elif violation_count == 0:
                    st.markdown("""
                    <div class="success-card">
                        <strong>✅ COMPLIANT</strong><br>
                        No violations detected
                    </div>
                    """, unsafe_allow_html=True)
    
    # Upload Video
    elif source_type == 'Upload Video':
        with stylable_container(
            key="upload_container",
            css_styles=f"""
                {{
                    border: 3px dashed {KOMATSU_SKY_BLUE} !important;
                    border-radius: 16px !important;
                    padding: 30px !important;
                    background: linear-gradient(135deg, #F8FAFF 0%, #FFFFFF 100%) !important;
                }}
            """
        ):
            uploaded_file = st.file_uploader("📁 Upload a video file", type=["mp4", "avi", "mov"])
            if uploaded_file:
                temp_video_path = os.path.join(tempfile.gettempdir(), uploaded_file.name)
                with open(temp_video_path, 'wb') as f:
                    f.write(uploaded_file.read())
                st.markdown("""
                <div class="success-card">
                    <strong>✅ Video uploaded</strong><br>
                    Violation images will be saved automatically
                </div>
                """, unsafe_allow_html=True)
                display_video(temp_video_path, "Uploaded Video")
    
    # Upload Image
    elif source_type == 'Upload Image':
        with stylable_container(
            key="image_container",
            css_styles=f"""
                {{
                    border: 3px dashed {KOMATSU_SKY_BLUE} !important;
                    border-radius: 16px !important;
                    padding: 30px !important;
                    background: linear-gradient(135deg, #F8FAFF 0%, #FFFFFF 100%) !important;
                }}
            """
        ):
            uploaded_image = st.file_uploader("🖼️ Upload an image file", type=["jpg", "jpeg", "png"])
            if uploaded_image:
                temp_image_path = os.path.join(tempfile.gettempdir(), uploaded_image.name)
                with open(temp_image_path, 'wb') as f:
                    f.write(uploaded_image.read())
                
                annotated_image, violation_images = process_image(temp_image_path, "Uploaded Image")
                st.image(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB), 
                        caption="KOMATSU AI - Detection Results", 
                        use_container_width=True)
                
                if violation_images:
                    st.markdown("### 💾 Saved Violation Images")
                    for img_path in violation_images:
                        st.success(f"✅ {os.path.basename(img_path)}")
    
    # OpenCV Webcam
    elif source_type == 'OpenCV Webcam':
        st.warning("""
        🌐 **Local Only Feature**
        
        Webcam access requires local execution.
        - Use 'Browser Webcam' for cloud
        - Or run this app locally
        """)
        if st.button("🎥 Start Webcam"):
            display_video(0, "Local Webcam")

with tab2:
    st.markdown("### 📋 Violation Logs")
    
    if os.path.exists(LOG_FILE):
        try:
            df_logs = pd.read_csv(LOG_FILE)
            if not df_logs.empty:
                # Ensure all columns exist
                required_cols = ["Timestamp", "Violation", "Confidence", "Camera", "Image_Path"]
                for col in required_cols:
                    if col not in df_logs.columns:
                        df_logs[col] = "N/A"
                
                st.dataframe(
                    df_logs.tail(20).sort_values("Timestamp", ascending=False),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Timestamp": st.column_config.TextColumn("📅 Time"),
                        "Violation": st.column_config.TextColumn("⚠️ Type"),
                        "Confidence": st.column_config.ProgressColumn("📊 Conf.", format="%.0f%%", min_value=0, max_value=100),
                        "Camera": st.column_config.TextColumn("📹 Camera"),
                        "Image_Path": st.column_config.TextColumn("🖼️ Image")
                    }
                )
                
                # Actions
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.download_button(
                        "📥 Download Logs", 
                        data=df_logs.to_csv(index=False), 
                        file_name="komatsu_violation_logs.csv", 
                        mime="text/csv"
                    )
                with col2:
                    if st.button("🗑️ Clear Logs", type="secondary"):
                        os.remove(LOG_FILE)
                        st.success("✅ Logs cleared")
                        st.rerun()
                with col3:
                    st.metric("Total", len(df_logs))
                
                st.markdown('<div class="komatsu-divider"></div>', unsafe_allow_html=True)
                
                # Statistics
                st.markdown("### 📊 Analytics")
                col_stat1, col_stat2 = st.columns(2)
                with col_stat1:
                    st.markdown("**By Violation Type:**")
                    st.bar_chart(df_logs["Violation"].value_counts(), color=KOMATSU_BLUE)
                with col_stat2:
                    st.markdown("**By Camera:**")
                    st.bar_chart(df_logs["Camera"].value_counts(), color=KOMATSU_ACCENT)
            else:
                st.info("ℹ️ No violations logged yet")
        except Exception as e:
            st.error(f"Error: {e}")
            pd.DataFrame(columns=required_cols).to_csv(LOG_FILE, index=False)
    else:
        st.info("ℹ️ No violations logged yet")

with tab3:
    st.markdown("### 🖼️ Saved Violation Images")
    
    # Info about folder
    st.markdown(f"""
    <div class="info-card">
        <strong>📁 Violation Images Folder</strong><br>
        Path: <code>{os.path.abspath(VIOLATION_IMAGE_FOLDER)}</code><br>
        Total Images: <strong>{len(glob.glob(os.path.join(VIOLATION_IMAGE_FOLDER, '*.*')))}</strong>
    </div>
    """, unsafe_allow_html=True)
    
    # Clear images button
    col_clear1, col_clear2 = st.columns([1, 4])
    with col_clear1:
        if st.button("🗑️ Clear All Images", type="secondary"):
            for f in glob.glob(os.path.join(VIOLATION_IMAGE_FOLDER, '*.*')):
                os.remove(f)
            st.success("✅ All images cleared")
            st.rerun()
    
    # Display images
    images = get_violation_images()
    
    if images:
        cols = st.columns(4)
        for i, img_path in enumerate(images[:16]):
            with cols[i % 4]:
                try:
                    img = Image.open(img_path)
                    st.image(img, caption=os.path.basename(img_path), use_container_width=True)
                except:
                    st.warning(f"Cannot load: {os.path.basename(img_path)}")
    else:
        st.markdown("""
        <div style="text-align: center; padding: 60px; background: white; border-radius: 16px;">
            <p style="font-size: 4rem; margin-bottom: 15px;">🖼️</p>
            <h3 style="color: #000A9E; margin-bottom: 10px;">No Images Saved Yet</h3>
            <p style="color: #64748B;">
                Violation images will be automatically saved when violations are detected
            </p>
        </div>
        """, unsafe_allow_html=True)

# Footer
st.markdown(f"""
    <div class="komatsu-footer">
        <div style="margin-bottom: 15px;">
            <span style="font-family: 'Inter', sans-serif; font-size: 1.8rem; font-weight: 800; color: white; letter-spacing: 3px;">
                KOMATSU<span style="color: {KOMATSU_ACCENT};">.</span>
            </span>
        </div>
        <p style="color: rgba(255,255,255,0.85); margin: 0 0 8px 0; font-size: 0.95rem;">
            👨‍💻 Developed by Group ID: G00171 | Intel AI for Manufacturing
        </p>
        <p style="margin: 0;">
            <a href="https://github.com/darshan1654/AI-PPE-Detection" target="_blank" style="color: rgba(255,255,255,0.7); text-decoration: none;">
                <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" fill="currentColor" viewBox="0 0 16 16" style="vertical-align: middle; margin-right: 5px;">
                    <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.012 8.012 0 0 0 16 8c0-4.42-3.58-8-8-8z"/>
                </svg>
                View on GitHub
            </a>
        </p>
        <p style="color: rgba(255,255,255,0.5); margin: 15px 0 0 0; font-size: 0.8rem;">
            © 2024 KOMATSU Ltd. All Rights Reserved. | AI-Powered Safety Solutions
        </p>
    </div>
""", unsafe_allow_html=True)