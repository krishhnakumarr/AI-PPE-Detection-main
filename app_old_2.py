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

# Load YOLOv8 model
MODEL_PATH = "best.pt"
if not os.path.exists(MODEL_PATH):
    st.error(f"❌ Model file not found at: {os.path.abspath(MODEL_PATH)}")
    st.stop()

model = YOLO(MODEL_PATH)
CLASS_NAMES = model.names

LOG_FILE = "violation_logs.csv"

# Set page config with Komatsu branding
st.set_page_config(
    page_title="KOMATSU AI Surveillance",
    layout="wide",
    page_icon="🏗️",
    initial_sidebar_state="expanded"
)

# Komatsu Brand Colors
KOMATSU_BLUE = "#000A9E"  # Gloria Blue (20R 10G 154B)
KOMATSU_DARK = "#3D5AFE"  # Black gray (27R 35G 42B)
KOMATSU_LIGHT_BLUE = "#3D5AFE"
KOMATSU_ACCENT = "#FF6D00"
KOMATSU_GRAY = "#4A5568"
KOMATSU_LIGHT_GRAY = "#F7FAFC"
KOMATSU_WHITE = "#FFFFFF"
KOMATSU_SUCCESS = "#00C853"
KOMATSU_WARNING = "#FFD600"
KOMATSU_DANGER = "#FF1744"

# Custom CSS for Komatsu Branding
st.markdown(f"""
    <style>
        /* Global background and font settings */
        .main {{
            background-color: {KOMATSU_LIGHT_GRAY} !important;
            color: {KOMATSU_BLUE};
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }}

        /* Header Container */
        .komatsu-header {{
            background: linear-gradient(135deg, {KOMATSU_BLUE} 0%, {KOMATSU_BLUE} 100%);
            padding: 20px 30px;
            border-radius: 12px;
            margin-bottom: 25px;
            box-shadow: 0 4px 15px rgba(0, 10, 158, 0.3);
        }}

        .komatsu-header h1 {{
            color: white !important;
            font-size: 2rem !important;
            font-weight: 700 !important;
            margin: 0 !important;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}

        .komatsu-header p {{
            color: rgba(255, 255, 255, 0.85) !important;
            margin: 8px 0 0 0 !important;
            font-size: 0.95rem;
        }}

        /* Komatsu Logo Container */
        .komatsu-logo-container {{
            display: flex;
            align-items: center;
            gap: 20px;
            margin-bottom: 15px;
        }}

        .komatsu-logo {{
            height: 60px;
            filter: brightness(0) invert(1);
        }}

        /* Buttons */
        .stButton>button {{
            background: linear-gradient(135deg, {KOMATSU_BLUE} 0%, {KOMATSU_LIGHT_BLUE} 100%) !important;
            color: white !important;
            border-radius: 8px !important;
            padding: 12px 24px !important;
            font-weight: 600 !important;
            border: none !important;
            transition: all 0.3s ease !important;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}

        .stButton>button:hover {{
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(0, 10, 158, 0.4) !important;
        }}

        .stButton>button:active {{
            transform: translateY(0);
        }}

        /* Secondary button */
        .stButton>button[type="secondary"] {{
            background: {KOMATSU_WHITE} !important;
            color: {KOMATSU_BLUE} !important;
            border: 2px solid {KOMATSU_BLUE} !important;
        }}

        /* Input widgets */
        .stSelectbox, .stTextInput, .stRadio>div, .stFileUploader {{
            background-color: {KOMATSU_BLUE} !important;
            color: {KOMATSU_DARK} !important;
            border-radius: 8px !important;
            border: 1px solid #e2e8f0 !important;
        }}

        .stSelectbox label, .stTextInput label, .stFileUploader label {{
            color: {KOMATSU_BLUE} !important;
            font-weight: 600 !important;
        }}

        /* Dataframe */
        .stDataFrame {{
            border-radius: 8px !important;
            border: 1px solid #e2e8f0 !important;
        }}

        /* Metric cards container */
        .css-1v3fvcr {{
            padding: 1.2rem !important;
            border-radius: 10px !important;
            background-color: {KOMATSU_WHITE} !important;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08) !important;
            border-left: 4px solid {KOMATSU_BLUE} !important;
        }}

        .css-1y4p8pa {{
            padding-top: 2rem;
            padding-bottom: 2rem;
        }}

        /* Violation cards - Komatsu style */
        .violation-card {{
            border-left: 5px solid {KOMATSU_DANGER};
            background: linear-gradient(135deg, #fff5f5 0%, #ffebee 100%);
            padding: 16px 20px;
            margin-bottom: 14px;
            border-radius: 8px;
            color: {KOMATSU_DARK};
            box-shadow: 0 2px 8px rgba(255, 23, 68, 0.15);
        }}

        .violation-card strong {{
            color: {KOMATSU_DANGER};
        }}

        /* Success card */
        .success-card {{
            border-left: 5px solid {KOMATSU_SUCCESS};
            background: linear-gradient(135deg, #f0fff4 0%, #e8f5e9 100%);
            padding: 16px 20px;
            margin-bottom: 14px;
            border-radius: 8px;
            color: {KOMATSU_DARK};
        }}

        /* Sidebar styling - Komatsu Dark Theme */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {KOMATSU_DARK} 0%, #2d3748 100%) !important;
        }}

        section[data-testid="stSidebar"] * {{
            color: white !important;
        }}

        section[data-testid="stSidebar"] .stRadio label {{
            color: white !important;
        }}

        section[data-testid="stSidebar"] .stMetric label {{
            color: rgba(255, 255, 255, 0.8) !important;
        }}

        section[data-testid="stSidebar"] .stMetric [data-testid="stMetricValue"] {{
            color: white !important;
        }}

        /* Sidebar header */
        .sidebar-header {{
            background: {KOMATSU_BLUE};
            padding: 15px 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            text-align: center;
        }}

        .sidebar-header h3 {{
            color: white !important;
            margin: 0 !important;
            font-size: 1.1rem !important;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}

        /* Headers */
        h1, h2, h3, h4 {{
            color: {KOMATSU_BLUE} !important;
            font-weight: 700 !important;
        }}

        /* Info boxes */
        .stInfo {{
            background-color: #e3f2fd !important;
            border-left: 4px solid {KOMATSU_BLUE} !important;
            color: {KOMATSU_DARK} !important;
        }}

        .stWarning {{
            background-color: #fff8e1 !important;
            border-left: 4px solid {KOMATSU_WARNING} !important;
            color: {KOMATSU_DARK} !important;
        }}

        .stError {{
            background-color: #ffebee !important;
            border-left: 4px solid {KOMATSU_DANGER} !important;
            color: {KOMATSU_DARK} !important;
        }}

        .stSuccess {{
            background-color: #e8f5e9 !important;
            border-left: 4px solid {KOMATSU_SUCCESS} !important;
            color: {KOMATSU_DARK} !important;
        }}

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
        }}

        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px 8px 0 0 !important;
            background-color: #e2e8f0 !important;
            color: {KOMATSU_GRAY} !important;
            padding: 12px 24px !important;
            font-weight: 600 !important;
        }}

        .stTabs [aria-selected="true"] {{
            background-color: {KOMATSU_BLUE} !important;
            color: white !important;
        }}

        /* Upload container */
        .upload-container {{
            border: 2px dashed {KOMATSU_BLUE} !important;
            border-radius: 12px !important;
            padding: 30px !important;
            background: linear-gradient(135deg, #f8f9ff 0%, #ffffff 100%) !important;
            text-align: center;
        }}

        /* Footer */
        .komatsu-footer {{
            background: linear-gradient(135deg, {KOMATSU_BLUE} 0%, {KOMATSU_DARK} 100%);
            padding: 20px;
            border-radius: 12px;
            margin-top: 30px;
            text-align: center;
        }}

        .komatsu-footer a {{
            color: white !important;
            text-decoration: none;
        }}

        .komatsu-footer a:hover {{
            text-decoration: underline;
        }}

        /* Komatsu Logo SVG in sidebar */
        .komatsu-sidebar-logo {{
            filter: brightness(0) invert(1);
            width: 150px;
            margin: 10px auto 20px auto;
            display: block;
        }}

        /* Status indicator */
        .status-active {{
            color: {KOMATSU_SUCCESS};
        }}

        .status-inactive {{
            color: {KOMATSU_DANGER};
        }}

        /* Divider */
        .komatsu-divider {{
            height: 2px;
            background: linear-gradient(90deg, {KOMATSU_BLUE} 0%, transparent 100%);
            margin: 20px 0;
        }}

        /* Radio button custom */
        .stRadio [data-baseweb="radio"] {{
            background-color: rgba(255, 255, 255, 0.1) !important;
            border-radius: 8px !important;
            padding: 10px 15px !important;
            margin-bottom: 8px !important;
        }}

        .stRadio [data-baseweb="radio"]:hover {{
            background-color: rgba(255, 255, 255, 0.2) !important;
        }}

        /* Camera input */
        [data-testid="stCameraInput"] {{
            border: 2px solid {KOMATSU_BLUE} !important;
            border-radius: 12px !important;
            overflow: hidden;
        }}
    </style>
""", unsafe_allow_html=True)

# Komatsu Logo SVG (Inline)
KOMATSU_LOGO_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 80" class="komatsu-logo">
    <rect width="300" height="80" fill="none"/>
    <text x="10" y="55" font-family="Arial, Helvetica, sans-serif" font-size="48" font-weight="bold" fill="white">KOMATSU</text>
</svg>
"""

KOMATSU_LOGO_DARK_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 80" class="komatsu-sidebar-logo">
    <rect width="300" height="80" fill="none"/>
    <text x="10" y="55" font-family="Arial, Helvetica, sans-serif" font-size="48" font-weight="bold" fill="white">KOMATSU</text>
</svg>
"""

# Main Header with Komatsu Branding
#st.markdown(f"""
#    <div class="komatsu-header">
#        <div class="komatsu-logo-container">
#            {KOMATSU_LOGO_SVG}
#        </div>
#        <h1>🏗️ AI CCTV Surveillance System</h1>
#        <p>Intelligent PPE Compliance Monitoring • Real-time Violation Detection • Powered by YOLOv8</p>
#    </div>
#""", unsafe_allow_html=True)

# Sidebar with Komatsu Dark Theme
with st.sidebar:
    # Komatsu Logo
    st.markdown(KOMATSU_LOGO_DARK_SVG, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="sidebar-header">
        <h3>⚙️ Configuration</h3>
    </div>
    """, unsafe_allow_html=True)
    
    # Source options
    source_type = st.radio(
        "Select Input Source",
        ['Browser Webcam (Photo)', 'Upload Video', 'Upload Image', 'RTSP IP Camera', 'OpenCV Webcam (Local Only)'],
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
    
    status_col1, status_col2 = st.columns(2)
    with status_col1:
        st.metric("Model", "YOLOv8", "Active")
    with status_col2:
        st.metric("FPS", "30", "Live")
    
    st.markdown('<div class="komatsu-divider"></div>', unsafe_allow_html=True)
    
    # About Section
    st.markdown("""
    <div class="sidebar-header">
        <h3>ℹ️ About</h3>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    **Detection Capabilities:**
    - ✅ PPE Compliance
    - ⚠️ Safety Violations
    - 🚫 Unauthorized Access
    - 📊 Real-time Analytics
    """)
    
    # Komatsu branding note
    st.markdown("""
    <div style="background: rgba(255,255,255,0.1); padding: 15px; border-radius: 10px; margin-top: 20px; text-align: center;">
        <p style="font-size: 0.75rem; color: rgba(255,255,255,0.6); margin: 0;">
            Powered by KOMATSU AI<br>
            Intelligent Solutions
        </p>
    </div>
    """, unsafe_allow_html=True)

# Violation logger
def log_violation(class_name, confidence):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = pd.DataFrame([[timestamp, class_name, round(confidence, 2)]], 
                        columns=["Timestamp", "Violation", "Confidence"])
    
    if not os.path.exists(LOG_FILE):
        entry.to_csv(LOG_FILE, index=False)
    else:
        try:
            existing = pd.read_csv(LOG_FILE)
            if not all(col in existing.columns for col in ["Timestamp", "Violation", "Confidence"]):
                entry.to_csv(LOG_FILE, index=False)
            else:
                entry.to_csv(LOG_FILE, mode='a', header=False, index=False)
        except:
            entry.to_csv(LOG_FILE, index=False)
    
    with st.container():
        st.markdown(f"""
        <div class="violation-card">
            <strong>⚠️ VIOLATION ALERT</strong><br>
            <span style="font-size: 0.9em;">
            Type: <strong>{class_name}</strong><br>
            Confidence: {round(confidence, 2)}%<br>
            Time: {timestamp}
            </span>
        </div>
        """, unsafe_allow_html=True)

# Frame processor
def process_frame(frame):
    results = model(frame)[0]
    annotated_frame = results.plot()
    
    violation_count = 0
    for box in results.boxes:
        cls_id = int(box.cls[0])
        class_name = CLASS_NAMES[cls_id]
        confidence = float(box.conf[0])
        if "NO" in class_name.upper():
            log_violation(class_name, confidence)
            violation_count += 1
    
    return annotated_frame, results, violation_count

# Video stream handler
def display_video(video_source):
    cap = cv2.VideoCapture(video_source)
    st_frame = st.empty()
    
    # Stop button with custom styling
    stop_col1, stop_col2, stop_col3 = st.columns([1, 1, 1])
    with stop_col2:
        stop_button = st.button("🛑 Stop Stream", type="secondary")
    
    fail_count = 0
    
    # Metrics row
    metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
    
    while cap.isOpened():
        if stop_button:
            break

        ret, frame = cap.read()
        if not ret:
            fail_count += 1
            if fail_count > 10:
                st.warning("⚠️ Stream lost or ended.")
                break
            continue
        fail_count = 0

        start_time = time.time()
        annotated_frame, results, violation_count = process_frame(frame)
        processing_time = time.time() - start_time
        
        # Update metrics with Komatsu styling
        with metrics_col1:
            st.metric("⏱️ Processing Time", f"{processing_time*1000:.1f} ms")
        with metrics_col2:
            st.metric("🔍 Objects Detected", len(results.boxes))
        with metrics_col3:
            if violation_count > 0:
                st.metric("⚠️ Violations", violation_count, delta=-violation_count)
            else:
                st.metric("✅ Status", "Compliant")
        
        style_metric_cards(
            background_color=KOMATSU_WHITE,
            border_left_color=KOMATSU_BLUE,
            box_shadow="0 4px 12px rgba(0, 10, 158, 0.15)"
        )
        
        st_frame.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), 
                      channels="RGB", use_container_width=True)
        time.sleep(0.03)

    cap.release()

# Image processor
def process_image(image_path):
    frame = cv2.imread(image_path)
    start_time = time.time()
    annotated_frame, results, violation_count = process_frame(frame)
    processing_time = time.time() - start_time
    
    col1, col2 = st.columns(2)
    with col1:
        st.metric("⏱️ Processing Time", f"{processing_time*1000:.1f} ms")
    with col2:
        if violation_count > 0:
            st.metric("⚠️ Violations", violation_count, delta=-violation_count)
        else:
            st.metric("✅ Status", "Compliant")
    
    style_metric_cards(
        background_color=KOMATSU_WHITE,
        border_left_color=KOMATSU_SUCCESS if violation_count == 0 else KOMATSU_DANGER,
        box_shadow="0 4px 12px rgba(0, 0, 0, 0.1)"
    )
    
    return annotated_frame

# Main content area with tabs
tab1, tab2 = st.tabs(["📹 Live Monitoring", "📋 Violation Logs"])

with tab1:
    # Browser Webcam Option
    if source_type == 'Browser Webcam (Photo)':
        st.info("📷 Captures single photos for PPE detection (browser permission required)")
        
        captured_image = st.camera_input("📸 Take a photo for PPE detection", label_visibility="visible")
        
        if captured_image:
            file_bytes = np.asarray(bytearray(captured_image.read()), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            annotated_frame, results, violation_count = process_frame(frame)
            
            col1, col2 = st.columns(2)
            with col1:
                st.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB),
                        caption="Processed Image - KOMATSU AI Detection",
                        use_container_width=True)
            with col2:
                st.markdown("### 📊 Detection Results")
                st.metric("Total Objects", len(results.boxes))
                if violation_count > 0:
                    st.metric("Violations Found", violation_count)
                    st.markdown(f"""
                    <div class="violation-card">
                        <strong>⚠️ ACTION REQUIRED</strong><br>
                        {violation_count} PPE violation(s) detected.<br>
                        Please ensure compliance.
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.metric("Compliance", "100%")
                    st.markdown("""
                    <div class="success-card">
                        <strong>✅ ALL CLEAR</strong><br>
                        No PPE violations detected.
                    </div>
                    """, unsafe_allow_html=True)

    elif source_type == 'Upload Video':
        with stylable_container(
            key="upload_container",
            css_styles=f"""
                {{
                    border: 2px dashed {KOMATSU_BLUE} !important;
                    border-radius: 12px !important;
                    padding: 30px !important;
                    background: linear-gradient(135deg, #f8f9ff 0%, #ffffff 100%) !important;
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
                    <strong>✅ Video uploaded successfully</strong><br>
                    Processing started...
                </div>
                """, unsafe_allow_html=True)
                display_video(temp_video_path)

    elif source_type == 'OpenCV Webcam (Local Only)':
        if os.environ.get('IS_STREAMLIT_CLOUD'):
            st.error("🚫 OpenCV webcam only works when running locally!")
            st.info("💡 Tip: Use 'Browser Webcam' for photo capture in the cloud")
        else:
            st.warning("""
            🌐 **Webcam Access Notice**
            
            Webcam access is disabled in cloud deployments. 
            Try these alternatives:
            - 📁 Upload a video file
            - 📡 Use RTSP stream
            - 💻 Run locally for webcam access
            """)
            if st.button("🎥 Start Webcam"):
                display_video(0)

    elif source_type == 'Upload Image':
        with stylable_container(
            key="image_container",
            css_styles=f"""
                {{
                    border: 2px dashed {KOMATSU_BLUE} !important;
                    border-radius: 12px !important;
                    padding: 30px !important;
                    background: linear-gradient(135deg, #f8f9ff 0%, #ffffff 100%) !important;
                }}
            """
        ):
            uploaded_image = st.file_uploader("🖼️ Upload an image file", type=["jpg", "jpeg", "png"])
            if uploaded_image:
                temp_image_path = os.path.join(tempfile.gettempdir(), uploaded_image.name)
                with open(temp_image_path, 'wb') as f:
                    f.write(uploaded_image.read())
                st.markdown("""
                <div class="success-card">
                    <strong>✅ Image uploaded successfully</strong><br>
                    Processing...
                </div>
                """, unsafe_allow_html=True)
                annotated_image = process_image(temp_image_path)
                st.image(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB), 
                        caption="KOMATSU AI - PPE Detection Results", 
                        use_container_width=True)

    elif source_type == 'RTSP IP Camera':
        with stylable_container(
            key="rtsp_container",
            css_styles=f"""
                {{
                    border: 2px dashed {KOMATSU_BLUE} !important;
                    border-radius: 12px !important;
                    padding: 30px !important;
                    background: linear-gradient(135deg, #f8f9ff 0%, #ffffff 100%) !important;
                }}
            """
        ):
            rtsp_url = st.text_input(
                "📡 Enter RTSP Stream URL",
                placeholder="rtsp://username:password@192.168.1.100:554/stream1",
                help="Enter the RTSP URL of your IP camera"
            )
            if rtsp_url:
                if st.button("🚀 Start RTSP Stream", type="primary"):
                    try:
                        display_video(rtsp_url)
                    except Exception as e:
                        st.error(f"❌ Unable to open RTSP stream: {e}")

with tab2:
    # Violation log viewer
    st.markdown("### 📄 Recent Violation Logs")
    
    if os.path.exists(LOG_FILE):
        try:
            df_logs = pd.read_csv(LOG_FILE)
            if not df_logs.empty:
                if all(col in df_logs.columns for col in ["Timestamp", "Violation", "Confidence"]):
                    # Style the dataframe
                    st.dataframe(
                        df_logs.tail(10).sort_values("Timestamp", ascending=False),
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Timestamp": st.column_config.TextColumn("📅 Timestamp"),
                            "Violation": st.column_config.TextColumn("⚠️ Violation Type"),
                            "Confidence": st.column_config.ProgressColumn(
                                "📊 Confidence",
                                help="Detection confidence percentage",
                                format="%.0f%%",
                                min_value=0,
                                max_value=100
                            )
                        }
                    )
                    
                    # Action buttons
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.download_button(
                            "📥 Download Full Log", 
                            data=df_logs.to_csv(index=False), 
                            file_name="komatsu_violation_logs.csv", 
                            mime="text/csv"
                        )
                    with col2:
                        if st.button("🗑️ Clear Logs", type="secondary"):
                            if os.path.exists(LOG_FILE):
                                os.remove(LOG_FILE)
                                st.success("Logs cleared successfully!")
                                st.rerun()
                    with col3:
                        total_violations = len(df_logs)
                        st.metric("Total Violations", total_violations)
                    
                    st.markdown('<div class="komatsu-divider"></div>', unsafe_allow_html=True)
                    
                    # Violation statistics
                    st.markdown("### 📊 Violation Analytics")
                    violations_by_type = df_logs["Violation"].value_counts()
                    st.bar_chart(violations_by_type, color=KOMATSU_BLUE)
                else:
                    st.warning("Log file format is incorrect - recreating it")
                    os.remove(LOG_FILE)
                    pd.DataFrame(columns=["Timestamp", "Violation", "Confidence"]).to_csv(LOG_FILE, index=False)
        except Exception as e:
            st.error(f"Error reading log file: {str(e)}")
            pd.DataFrame(columns=["Timestamp", "Violation", "Confidence"]).to_csv(LOG_FILE, index=False)
    else:
        st.markdown("""
        <div style="text-align: center; padding: 40px; background: white; border-radius: 12px;">
            <p style="font-size: 3rem; margin-bottom: 10px;">📋</p>
            <h3 style="color: #1B232A;">No Violations Logged Yet</h3>
            <p style="color: #4A5568;">Start monitoring to detect and log PPE violations.</p>
        </div>
        """, unsafe_allow_html=True)

# Komatsu Footer
st.markdown(f"""
    <div class="komatsu-footer">
        <div style="display: flex; align-items: center; justify-content: center; gap: 15px; margin-bottom: 15px;">
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 50" height="40">
                <text x="5" y="38" font-family="Arial, Helvetica, sans-serif" font-size="36" font-weight="bold" fill="white">KOMATSU</text>
            </svg>
                © 2026 KOMATSU Ltd. All Rights Reserved.
        </div>
        
        
        
        
    </div>
""", unsafe_allow_html=True)