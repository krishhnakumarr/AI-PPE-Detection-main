import streamlit as st
import cv2
from ultralytics import YOLO
import os
import time
import pandas as pd
from datetime import datetime
import numpy as np  
from streamlit_extras.colored_header import colored_header

# Load YOLOv8 model
MODEL_PATH = "best.pt"
if not os.path.exists(MODEL_PATH):
    st.error(f"❌ Model file not found at: {os.path.abspath(MODEL_PATH)}")
    st.stop()

model = YOLO(MODEL_PATH)
CLASS_NAMES = model.names
LOG_FILE = "violation_logs.csv"

# Set page config
st.set_page_config(
    page_title="AI CCTV Command Center",
    layout="wide",
    page_icon="🔍",
    initial_sidebar_state="expanded"
)

# Professional Dark Theme CSS
st.markdown("""
<style>
    /* Main Layout */
    .main {
        background-color: #0f172a !important;
        color: #e2e8f0;
        font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
    }
    
    /* Hide default Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    
    /* Header */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 100%;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%) !important;
        border-right: 1px solid #334155 !important;
    }
    section[data-testid="stSidebar"] * {
        color: #e2e8f0 !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #1e293b;
        padding: 8px;
        border-radius: 12px;
        margin-bottom: 20px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 12px 24px;
        background-color: transparent;
        color: #94a3b8;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ef4444 !important;
        color: white !important;
    }
    
    /* Camera Feed Container */
    .camera-feed {
        position: relative;
        background: #000;
        border-radius: 12px;
        overflow: hidden;
        border: 2px solid #334155;
        transition: all 0.3s ease;
        aspect-ratio: 16/9;
    }
    .camera-feed:hover {
        border-color: #3b82f6;
        box-shadow: 0 0 20px rgba(59, 130, 246, 0.2);
    }
    .camera-feed img {
        width: 100%;
        height: 100%;
        object-fit: cover;
    }
    
    /* Camera Header Bar */
    .cam-header {
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        background: linear-gradient(180deg, rgba(0,0,0,0.8) 0%, transparent 100%);
        padding: 12px 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        z-index: 10;
    }
    .cam-name {
        font-size: 0.85rem;
        font-weight: 700;
        color: #fff;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .cam-badge {
        font-size: 0.65rem;
        padding: 2px 8px;
        border-radius: 20px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .badge-live {
        background: #ef4444;
        color: white;
        animation: pulse 2s infinite;
    }
    .badge-offline {
        background: #64748b;
        color: white;
    }
    
    /* Camera Footer Bar */
    .cam-footer {
        position: absolute;
        bottom: 0;
        left: 0;
        right: 0;
        background: linear-gradient(0deg, rgba(0,0,0,0.8) 0%, transparent 100%);
        padding: 20px 16px 12px;
        display: flex;
        justify-content: space-around;
        z-index: 10;
    }
    .cam-stat {
        text-align: center;
    }
    .cam-stat-value {
        font-size: 1.1rem;
        font-weight: 800;
        color: #fff;
    }
    .cam-stat-label {
        font-size: 0.6rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .stat-danger { color: #ef4444 !important; }
    .stat-warning { color: #f59e0b !important; }
    .stat-success { color: #22c55e !important; }
    
    /* Animations */
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.5; }
    }
    
    /* Custom Buttons */
    .stButton > button {
        border-radius: 8px !important;
        font-weight: 600 !important;
        border: none !important;
        transition: all 0.2s ease !important;
    }
    .btn-primary {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%) !important;
        color: white !important;
        box-shadow: 0 4px 12px rgba(239, 68, 68, 0.4) !important;
    }
    .btn-primary:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(239, 68, 68, 0.5) !important;
    }
    .btn-secondary {
        background: #334155 !important;
        color: #e2e8f0 !important;
    }
    .btn-danger {
        background: #991b1b !important;
        color: white !important;
    }
    
    /* Input Fields */
    .stTextInput > div > div > input {
        background-color: #1e293b !important;
        color: #e2e8f0 !important;
        border: 1px solid #475569 !important;
        border-radius: 8px !important;
        padding: 10px 14px !important;
    }
    .stTextInput > div > div > input::placeholder {
        color: #64748b !important;
    }
    .stTextInput > label {
        color: #94a3b8 !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
    }
    
    /* Radio Buttons */
    .stRadio > div {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 10px !important;
        padding: 12px !important;
    }
    .stRadio > label {
        color: #94a3b8 !important;
        font-weight: 600 !important;
    }
    
    /* Data Table */
    .stDataFrame {
        background: #1e293b !important;
        border-radius: 10px !important;
        border: 1px solid #334155 !important;
    }
    .stDataFrame th {
        background-color: #0f172a !important;
        color: #94a3b8 !important;
    }
    .stDataFrame td {
        color: #e2e8f0 !important;
        border-color: #334155 !important;
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        background-color: transparent !important;
        color: #e2e8f0 !important;
    }
    [data-testid="stMetricLabel"] {
        color: #64748b !important;
    }
    
    /* Alerts */
    .stAlert {
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
    }
    
    /* Camera List Item */
    .cam-list-item {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 14px 16px;
        margin-bottom: 10px;
        display: flex;
        align-items: center;
        justify-content: space-between;
        transition: all 0.2s ease;
    }
    .cam-list-item:hover {
        border-color: #3b82f6;
        background: #253349;
    }
    
    /* Section Headers */
    .section-title {
        font-size: 0.8rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #64748b;
        margin-bottom: 12px;
        padding-bottom: 8px;
        border-bottom: 1px solid #334155;
    }
    
    /* Status Dot */
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 6px;
    }
    .dot-green { background: #22c55e; box-shadow: 0 0 6px #22c55e; }
    .dot-red { background: #ef4444; box-shadow: 0 0 6px #ef4444; }
    .dot-yellow { background: #f59e0b; box-shadow: 0 0 6px #f59e0b; }
    
    /* Logo area */
    .logo-area {
        text-align: center;
        padding: 20px;
        border-bottom: 1px solid #334155;
        margin-bottom: 20px;
    }
    .logo-text {
        font-size: 1.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #ef4444, #f59e0b);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        letter-spacing: -0.5px;
    }
    .logo-sub {
        font-size: 0.7rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'cameras' not in st.session_state:
    st.session_state.cameras = []
if 'camera_running' not in st.session_state:
    st.session_state.camera_running = False
if 'violation_feed' not in st.session_state:
    st.session_state.violation_feed = []

# ===================== HEADER =====================
st.markdown("""
<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px;">
    <div>
        <h1 style="margin: 0; font-size: 1.8rem; font-weight: 800; color: #fff;">
            🔍 AI Command Center
        </h1>
        <p style="margin: 4px 0 0 0; color: #64748b; font-size: 0.85rem;">
            Real-time PPE Compliance & Safety Monitoring
        </p>
    </div>
    <div style="display: flex; gap: 12px; align-items: center;">
        <div style="background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 8px 16px; text-align: center;">
            <div style="font-size: 0.65rem; color: #64748b; text-transform: uppercase;">Status</div>
            <div style="font-size: 0.9rem; font-weight: 700; color: #22c55e;">
                <span class="status-dot dot-green"></span>Online
            </div>
        </div>
        <div style="background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 8px 16px; text-align: center;">
            <div style="font-size: 0.65rem; color: #64748b; text-transform: uppercase;">Time</div>
            <div style="font-size: 0.9rem; font-weight: 700; color: #e2e8f0;" id="clock">
                """ + datetime.now().strftime("%H:%M:%S") + """
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ===================== SIDEBAR =====================
with st.sidebar:
    # Logo
    st.markdown("""
    <div class="logo-area">
        <div class="logo-text">SECURITY AI</div>
        <div class="logo-sub">Surveillance System</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Source Selection
    st.markdown('<div class="section-title">Input Source</div>', unsafe_allow_html=True)
    source_type = st.radio(
        " ",
        ['📸 Browser Webcam', '📡 RTSP Cameras'],
        index=1,
        label_visibility="collapsed"
    )
    
    st.markdown('<div class="section-title">System Info</div>', unsafe_allow_html=True)
    info_col1, info_col2 = st.columns(2)
    with info_col1:
        st.markdown("""
        <div style="background: #0f172a; border-radius: 8px; padding: 10px; text-align: center;">
            <div style="font-size: 1.2rem; font-weight: 800; color: #3b82f6;">v8</div>
            <div style="font-size: 0.65rem; color: #64748b;">MODEL</div>
        </div>
        """, unsafe_allow_html=True)
    with info_col2:
        st.markdown("""
        <div style="background: #0f172a; border-radius: 8px; padding: 10px; text-align: center;">
            <div style="font-size: 1.2rem; font-weight: 800; color: #22c55e;">""" + str(len(st.session_state.cameras)) + """</div>
            <div style="font-size: 0.65rem; color: #64748b;">CAMERAS</div>
        </div>
        """, unsafe_allow_html=True)

# ===================== FUNCTIONS =====================
def log_violation(class_name, confidence, camera_name="Unknown"):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = pd.DataFrame([[timestamp, camera_name, class_name, round(confidence, 2)]], 
                        columns=["Timestamp", "Camera", "Violation", "Confidence"])
    
    # Add to live feed
    st.session_state.violation_feed.insert(0, {
        'time': datetime.now().strftime("%H:%M:%S"),
        'camera': camera_name,
        'type': class_name,
        'conf': round(confidence, 2)
    })
    if len(st.session_state.violation_feed) > 50:
        st.session_state.violation_feed = st.session_state.violation_feed[:50]
    
    if not os.path.exists(LOG_FILE):
        entry.to_csv(LOG_FILE, index=False)
    else:
        try:
            existing = pd.read_csv(LOG_FILE)
            if not all(col in existing.columns for col in ["Timestamp", "Camera", "Violation", "Confidence"]):
                entry.to_csv(LOG_FILE, index=False)
            else:
                entry.to_csv(LOG_FILE, mode='a', header=False, index=False)
        except:
            entry.to_csv(LOG_FILE, index=False)

def process_frame(frame, camera_name="Unknown"):
    results = model(frame)[0]
    annotated_frame = results.plot()
    
    violation_count = 0
    for box in results.boxes:
        cls_id = int(box.cls[0])
        class_name = CLASS_NAMES[cls_id]
        confidence = float(box.conf[0])
        if "NO" in class_name.upper():
            log_violation(class_name, confidence, camera_name)
            violation_count += 1
    
    return annotated_frame, results, violation_count

def test_camera_connection(rtsp_url, timeout=3):
    methods = [
        {"name": "Default", "env": None, "api": cv2.CAP_ANY},
        {"name": "FFmpeg TCP", "env": "rtsp_transport;tcp", "api": cv2.CAP_FFMPEG},
        {"name": "FFmpeg UDP", "env": "rtsp_transport;udp", "api": cv2.CAP_FFMPEG},
    ]
    
    for method in methods:
        try:
            if method["env"]:
                os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS'] = method["env"]
            else:
                if 'OPENCV_FFMPEG_CAPTURE_OPTIONS' in os.environ:
                    del os.environ['OPENCV_FFMPEG_CAPTURE_OPTIONS']
            
            cap = cv2.VideoCapture(rtsp_url, method["api"])
            
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                start_time = time.time()
                
                while (time.time() - start_time) < timeout:
                    ret, frame = cap.read()
                    if ret:
                        return True, method['name'], cap
                    time.sleep(0.05)
                
                cap.release()
        except:
            continue
    
    return False, "Failed", None

def display_cameras():
    if not st.session_state.cameras:
        return
    
    st.session_state.camera_running = True
    
    # Silent connect
    caps = []
    for camera in st.session_state.cameras:
        success, method, cap = test_camera_connection(camera['url'], timeout=3)
        if success:
            caps.append({'name': camera['name'], 'url': camera['url'], 'cap': cap})
    
    if not caps:
        st.error("❌ Could not connect to any cameras")
        st.session_state.camera_running = False
        return
    
    # Layout
    num = len(caps)
    if num == 1:
        cols = st.columns(1)
    elif num == 2:
        cols = st.columns(2)
    elif num <= 4:
        cols = st.columns(2)
    else:
        cols = st.columns(3)
    
    placeholders = []
    for idx, cam in enumerate(caps):
        col = cols[idx % len(cols)]
        with col:
            placeholders.append(st.empty())
    
    # Stop button
    stop_col1, stop_col2, stop_col3 = st.columns([1, 1, 4])
    with stop_col1:
        stop_btn = st.button("⏹️ STOP ALL", type="primary")
    
    frame_count = 0
    while st.session_state.camera_running:
        if stop_btn:
            st.session_state.camera_running = False
            break
        
        for idx, cam in enumerate(caps):
            if not st.session_state.camera_running:
                break
            
            ret, frame = cam['cap'].read()
            
            if not ret:
                success, _, new_cap = test_camera_connection(cam['url'], timeout=2)
                if success:
                    caps[idx]['cap'] = new_cap
                    ret, frame = caps[idx]['cap'].read()
                else:
                    placeholders[idx].markdown(f"""
                    <div class="camera-feed" style="display: flex; align-items: center; justify-content: center; aspect-ratio: 16/9;">
                        <div style="text-align: center; color: #64748b;">
                            <div style="font-size: 2rem;">📡</div>
                            <div style="font-size: 0.85rem; font-weight: 600;">{cam['name']}</div>
                            <div style="font-size: 0.7rem;">Connection Lost</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    continue
            
            if ret:
                try:
                    start_time = time.time()
                    annotated_frame, results, violation_count = process_frame(frame, cam['name'])
                    proc_time = int((time.time() - start_time) * 1000)
                    
                    _, img_buffer = cv2.imencode('.jpg', annotated_frame)
                    img_base64 = img_buffer.tobytes()
                    
                    vio_color = "#ef4444" if violation_count > 0 else "#22c55e"
                    
                    placeholders[idx].markdown(f"""
                    <div class="camera-feed">
                        <div class="cam-header">
                            <span class="cam-name">
                                <span class="status-dot dot-green"></span>
                                {cam['name']}
                            </span>
                            <span class="cam-badge badge-live">LIVE</span>
                        </div>
                        <img src="data:image/jpeg;base64,{img_base64}" alt="Camera Feed">
                        <div class="cam-footer">
                            <div class="cam-stat">
                                <div class="cam-stat-value stat-warning">{proc_time}ms</div>
                                <div class="cam-stat-label">Latency</div>
                            </div>
                            <div class="cam-stat">
                                <div class="cam-stat-value">{len(results.boxes)}</div>
                                <div class="cam-stat-label">Objects</div>
                            </div>
                            <div class="cam-stat">
                                <div class="cam-stat-value {'' if violation_count == 0 else 'stat-danger'}">{violation_count}</div>
                                <div class="cam-stat-label">Violations</div>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                except:
                    pass
        
        frame_count += 1
        time.sleep(0.01)
    
    for cam in caps:
        try: cam['cap'].release()
        except: pass

# ===================== MAIN CONTENT =====================
tab1, tab2 = st.tabs(["📺 Live Grid", "📋 Logs & Analytics"])

with tab1:
    if source_type == '📸 Browser Webcam':
        st.markdown('<div class="section-title">Browser Capture</div>', unsafe_allow_html=True)
        captured = st.camera_input("Capture Image", label_visibility="collapsed")
        if captured:
            bytes_data = np.asarray(bytearray(captured.read()), dtype=np.uint8)
            frame = cv2.imdecode(bytes_data, cv2.IMREAD_COLOR)
            annotated, results, vio = process_frame(frame, "Browser")
            
            _, buffer = cv2.imencode('.jpg', annotated)
            
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"""
                <div class="camera-feed">
                    <div class="cam-header">
                        <span class="cam-name">📸 Browser Capture</span>
                        <span class="cam-badge" style="background:#334155; color:#94a3b8;">SINGLE</span>
                    </div>
                    <img src="data:image/jpeg;base64,{buffer.tobytes()}" alt="Captured">
                    <div class="cam-footer">
                        <div class="cam-stat">
                            <div class="cam-stat-value">{len(results.boxes)}</div>
                            <div class="cam-stat-label">Objects</div>
                        </div>
                        <div class="cam-stat">
                            <div class="cam-stat-value {'stat-danger' if vio > 0 else ''}">{vio}</div>
                            <div class="cam-stat-label">Violations</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

    elif source_type == '📡 RTSP Cameras':
        # Add Camera Section
        with st.expander("➕ Add New Camera", expanded=(len(st.session_state.cameras) == 0)):
            add_col1, add_col2 = st.columns([1, 2])
            with add_col1:
                cam_name = st.text_input("Name", placeholder="e.g., Gate 01", key="cam_name_input")
            with add_col2:
                cam_url = st.text_input("RTSP URL", placeholder="rtsp://user:pass@192.168.1.100:554/stream", key="cam_url_input")
            
            btn1, btn2, btn3 = st.columns([1, 1, 4])
            with btn1:
                if st.button("🔍 TEST", use_container_width=True):
                    if cam_url:
                        with st.spinner("Testing..."):
                            ok, method, cap = test_camera_connection(cam_url)
                            if cap: cap.release()
                            if ok:
                                st.success(f"✅ Connected via {method}")
                            else:
                                st.error("❌ Connection failed")
                    else:
                        st.warning("Enter URL first")
            
            with btn2:
                if st.button("➕ ADD", type="primary", use_container_width=True):
                    if cam_name and cam_url:
                        if cam_url not in [c['url'] for c in st.session_state.cameras]:
                            st.session_state.cameras.append({'name': cam_name, 'url': cam_url})
                            st.rerun()
                        else:
                            st.error("Already exists")
                    else:
                        st.warning("Fill both fields")
        
        # Camera List
        if st.session_state.cameras:
            st.markdown('<div class="section-title">Configured Cameras</div>', unsafe_allow_html=True)
            
            list_cols = st.columns([2, 3, 1, 1])
            with list_cols[0]:
                st.markdown("**<span style='color:#64748b'>NAME</span>**", unsafe_allow_html=True)
            with list_cols[1]:
                st.markdown("**<span style='color:#64748b'>URL</span>**", unsafe_allow_html=True)
            with list_cols[2]:
                st.markdown("**<span style='color:#64748b'>TEST</span>**", unsafe_allow_html=True)
            with list_cols[3]:
                st.markdown("**<span style='color:#64748b'>DEL</span>**", unsafe_allow_html=True)
            
            for i, cam in enumerate(st.session_state.cameras):
                c1, c2, c3, c4 = st.columns([2, 3, 1, 1])
                with c1:
                    st.markdown(f"<span class='status-dot dot-green'></span> **{cam['name']}**", unsafe_allow_html=True)
                with c2:
                    st.code(cam['url'][:45] + "..." if len(cam['url']) > 45 else cam['url'], language=None)
                with c3:
                    if st.button("🔍", key=f"test_{i}", use_container_width=True):
                        ok, method, cap = test_camera_connection(cam['url'])
                        if cap: cap.release()
                        if ok:
                            st.toast(f"✅ {cam['name']} OK", icon="✅")
                        else:
                            st.toast(f"❌ {cam['name']} Failed", icon="❌")
                with c4:
                    if st.button("🗑️", key=f"del_{i}", use_container_width=True):
                        st.session_state.cameras.pop(i)
                        st.rerun()
            
            st.markdown("---")
            
            # Start Button
            start_c1, start_c2 = st.columns([1, 4])
            with start_c1:
                if st.button("🚀 START MONITORING", type="primary", use_container_width=True):
                    display_cameras()
        else:
            st.markdown("""
            <div style="text-align: center; padding: 60px 20px; color: #64748b;">
                <div style="font-size: 4rem; margin-bottom: 16px;">📡</div>
                <div style="font-size: 1.2rem; font-weight: 600; color: #94a3b8; margin-bottom: 8px;">No Cameras Added</div>
                <div style="font-size: 0.85rem;">Add RTSP cameras above to start monitoring</div>
            </div>
            """, unsafe_allow_html=True)

with tab2:
    log_col1, log_col2 = st.columns([3, 2])
    
    with log_col1:
        st.markdown('<div class="section-title">Violation History</div>', unsafe_allow_html=True)
        if os.path.exists(LOG_FILE):
            try:
                df = pd.read_csv(LOG_FILE)
                if "Camera" not in df.columns:
                    df["Camera"] = "Unknown"
                if not df.empty:
                    st.dataframe(
                        df.tail(50).sort_values("Timestamp", ascending=False),
                        use_container_width=True,
                        hide_index=True,
                        height=500
                    )
                    st.download_button("📥 Download CSV", data=df.to_csv(index=False),
                                      file_name="violations.csv", mime="text/csv")
                else:
                    st.info("No violations recorded yet")
            except:
                st.info("No violations recorded yet")
        else:
            st.info("No violations recorded yet")
    
    with log_col2:
        st.markdown('<div class="section-title">Analytics</div>', unsafe_allow_html=True)
        if os.path.exists(LOG_FILE):
            try:
                df = pd.read_csv(LOG_FILE)
                if "Camera" not in df.columns:
                    df["Camera"] = "Unknown"
                if not df.empty:
                    st.markdown("**By Type:**")
                    st.bar_chart(df["Violation"].value_counts())
                    st.markdown("**By Camera:**")
                    st.bar_chart(df["Camera"].value_counts())
            except:
                pass
        
        st.markdown('<div class="section-title">Actions</div>', unsafe_allow_html=True)
        if st.button("🗑️ Clear All Logs", type="secondary"):
            if os.path.exists(LOG_FILE):
                os.remove(LOG_FILE)
            st.session_state.violation_feed = []
            st.rerun()

# Footer
st.markdown("""
<div style="text-align: center; padding: 20px; color: #475569; font-size: 0.75rem; border-top: 1px solid #1e293b; margin-top: 30px;">
    AI CCTV Command Center • Group G00171 • Intel AI for Manufacturing
</div>
""", unsafe_allow_html=True)