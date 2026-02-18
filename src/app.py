import streamlit as st
import tempfile
import os
import torch
import cv2
import yaml
import numpy as np
import plotly.graph_objects as go
from src.model import VideoRiskModel
import torchvision.transforms as T

# Page Config
st.set_page_config(
    page_title="RoadGuard | Video Risk AI",
    page_icon="🚗",
    layout="wide"
)

# Title and Description
st.title("🚗 RoadGuard: AI Video Risk Assessment")
st.markdown("""
This application analyzes dashcam footage using a 3D ResNet model to predict accident risk over time.
Upload a video clip to see the frame-wise risk timeline.
""")

# Sidebar Config
st.sidebar.header("Configuration")
config_path = st.sidebar.text_input("Config Path", "configs/default.yaml")
checkpoint_path = st.sidebar.text_input("Checkpoint Path", "checkpoints/latest_checkpoint.pth")
device = "cuda" if torch.cuda.is_available() else "cpu"

@st.cache_resource
def load_model(config_path, checkpoint_path):
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        model = VideoRiskModel(
            pretrained=False,
            num_classes=config['model']['num_classes'],
            dropout=config['model']['dropout']
        )
        
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['state_dict'])
            model.to(device)
            model.eval()
            return model, config
        else:
            return None, None
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

model, config = load_model(config_path, checkpoint_path)

if model is None:
    st.warning("Please check your configuration paths.")
else:
    st.sidebar.success("Model Loaded Successfully!")

# Helper functions
def process_video(video_path, model, config):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) # Corrected syntax
    
    clip_len = config['data']['clip_len']
    frame_interval = config['data']['frame_interval']
    img_size = config['data']['img_size']
    buffer_size = clip_len * frame_interval
    
    transform = T.Compose([
        T.ConvertImageDtype(torch.float32),
        T.Resize((img_size, img_size)),
        T.Normalize(mean=[0.43216, 0.394666, 0.37645], std=[0.22803, 0.22145, 0.216989])
    ])
    
    frames = []
    risks = []
    frame_buffer = []

    progress_bar = st.progress(0)
    status_text = st.empty()
    
    idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        # Store original frame for display if needed (memory intensive for long videos)
        # We'll just store risks and assume playback via file
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1)
        
        frame_buffer.append(frame_tensor)
        if len(frame_buffer) > buffer_size:
            frame_buffer.pop(0)
            
        current_risk = 0.0
        if len(frame_buffer) == buffer_size:
            indices = list(range(0, buffer_size, frame_interval))
            clip = torch.stack([frame_buffer[i] for i in indices])
            clip = transform(clip)
            clip = clip.permute(1, 0, 2, 3).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(clip)
                current_risk = torch.sigmoid(output).item()
        
        risks.append(current_risk)
        idx += 1
        if idx % 10 == 0:
            progress_bar.progress(min(idx / total_frames, 1.0))
            status_text.text(f"Processing frame {idx}/{total_frames}")

    cap.release()
    return risks, fps

# Main Interface
uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    # Save temp file
    tfile = tempfile.NamedTemporaryFile(delete=False) 
    tfile.write(uploaded_file.read())
    video_path = tfile.name
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("Input Video")
        st.video(video_path)
    
    if st.button("Analyze Risk"):
        with st.spinner("Analyzing video..."):
            risks, fps = process_video(video_path, model, config)
            
            # Create Timeline Plot
            time_axis = [i / fps for i in range(len(risks))]
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=time_axis, y=risks, mode='lines', name='Risk Score', fill='tozeroy', line=dict(color='red')))
            fig.update_layout(
                title="Risk Timeline",
                xaxis_title="Time (seconds)",
                yaxis_title="Risk Probability (0-1)",
                yaxis_range=[0, 1],
                template="plotly_dark"
            )
            
            with col2:
                st.subheader("Risk Analysis")
                st.plotly_chart(fig, use_container_width=True)
                
                avg_risk = sum(risks) / len(risks)
                max_risk = max(risks)
                
                st.metric("Average Risk", f"{avg_risk:.2%}")
                st.metric("Max Risk", f"{max_risk:.2%}")
                
                if max_risk > 0.8:
                    st.error("⚠️ CRITICAL RISK DETECTED")
                elif max_risk > 0.5:
                    st.warning("⚠️ High Risk Detected")
                else:
                    st.success("✅ Safe Driving")

