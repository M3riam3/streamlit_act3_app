import streamlit as st
from streamlit_webrtc import webrtc_streamer
from ultralytics import YOLO
import av
import time

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

st.title("🎥 Live Object Detection System")
st.write("Simple real-time object detection using YOLOv8 + WebRTC")

st.sidebar.header("⚙️ Settings")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.5)


prev_time = 0


def video_frame_callback(frame):
    global prev_time

    img = frame.to_ndarray(format="bgr24")

  
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time

  
    results = model.predict(img, conf=conf_threshold, verbose=False)
    result = results[0]

    object_count = 0

    if result.boxes is not None:
        object_count = len(result.boxes)

    
    annotated_frame = result.plot()

    
    import cv2
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.2f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )

    cv2.putText(
        annotated_frame,
        f"Objects: {object_count}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2,
    )

    return av.VideoFrame.from_ndarray(annotated_frame, format="bgr24")



webrtc_streamer(
    key="simple-object-detection",
    video_frame_callback=video_frame_callback,
    async_processing=True,
    rtc_configuration={
        "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
    },
    media_stream_constraints={"video": True, "audio": False},
)