import streamlit as st
import torch
import torch.nn as nn
import cv2
import numpy as np
from torchvision import models, transforms
from PIL import Image
import plotly.graph_objects as go
import plotly.express as px
import tempfile
import os

# =========================
#  MODEL DEFINITION
# =========================

class ResNeXtLSTM(nn.Module):
    def __init__(self, num_classes=2, hidden_dim=512):  # Changed default to 512
        super().__init__()
        resnext = models.resnext50_32x4d(weights=None)
        self.backbone = nn.Sequential(*list(resnext.children())[:-2])
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        self.lstm = nn.LSTM(
            input_size=2048,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, return_features=False):
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        
        feat_map = self.backbone(x)
        x = self.avgpool(feat_map)
        x = x.view(b, t, -1)
        
        lstm_out, _ = self.lstm(x)
        
        if return_features:
            # Return frame-level features for visualization
            frame_logits = []
            for i in range(t):
                frame_feat = lstm_out[:, i, :]
                frame_logit = self.fc(self.dropout(frame_feat))
                frame_logits.append(frame_logit)
            return torch.stack(frame_logits, dim=1)  # [B, T, num_classes]
        
        video_feat = lstm_out.mean(dim=1)
        logits = self.fc(self.dropout(video_feat))
        return logits


# =========================
#  VIDEO PROCESSING
# =========================

def read_video_frames(video_path, num_frames=10, img_size=112):
    """Extract frames uniformly from video"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        return None, None
    
    # Get uniform frame indices
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    frames = []
    frame_indices = []
    current_idx = 0
    
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
            frame_indices.append(idx)
    
    cap.release()
    return frames, frame_indices


def preprocess_frames(frames, img_size=112):
    """Preprocess frames for model input"""
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    
    processed = []
    for frame in frames:
        frame_t = transform(frame)
        processed.append(frame_t)
    
    return torch.stack(processed, dim=0).unsqueeze(0)  # [1, T, C, H, W]


def predict_video(model, video_path, device, num_frames=10):
    """Predict if video is fake or real"""
    frames, frame_indices = read_video_frames(video_path, num_frames)
    
    if frames is None:
        return None, None, None, None
    
    frames_tensor = preprocess_frames(frames).to(device)
    
    with torch.no_grad():
        # Get overall prediction
        logits = model(frames_tensor)
        probs = torch.softmax(logits, dim=1)
        
        # Get frame-level predictions
        frame_logits = model(frames_tensor, return_features=True)
        frame_probs = torch.softmax(frame_logits, dim=2)
    
    overall_prob = probs[0].cpu().numpy()
    frame_probs_np = frame_probs[0].cpu().numpy()  # [T, num_classes]
    
    return overall_prob, frame_probs_np, frames, frame_indices


# =========================
#  VISUALIZATION FUNCTIONS
# =========================

def create_confidence_gauge(confidence, is_fake):
    """Create a gauge chart for confidence"""
    color = "red" if is_fake else "green"
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = confidence * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "FAKE" if is_fake else "REAL", 'font': {'size': 24}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': 'lightgray'},
                {'range': [50, 100], 'color': 'gray'}],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': 50}}))
    
    fig.update_layout(height=300)
    return fig


def create_temporal_graph(frame_probs, frame_indices):
    """Create temporal confidence graph"""
    fake_confidences = frame_probs[:, 0] * 100  # Fake class probabilities
    real_confidences = frame_probs[:, 1] * 100  # Real class probabilities
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=frame_indices,
        y=fake_confidences,
        mode='lines+markers',
        name='Fake Confidence',
        line=dict(color='red', width=3),
        marker=dict(size=8)
    ))
    
    fig.add_trace(go.Scatter(
        x=frame_indices,
        y=real_confidences,
        mode='lines+markers',
        name='Real Confidence',
        line=dict(color='green', width=3),
        marker=dict(size=8)
    ))
    
    fig.add_hline(y=50, line_dash="dash", line_color="gray", 
                  annotation_text="Threshold", annotation_position="right")
    
    fig.update_layout(
        title="Frame-by-Frame Analysis",
        xaxis_title="Frame Number",
        yaxis_title="Confidence (%)",
        height=400,
        hovermode='x unified'
    )
    
    return fig


def highlight_suspicious_frames(frames, frame_probs, threshold=0.6):
    """Identify most suspicious frames"""
    fake_probs = frame_probs[:, 0]
    suspicious_indices = np.where(fake_probs > threshold)[0]
    
    if len(suspicious_indices) == 0:
        # If no frames above threshold, get top 3 most suspicious
        suspicious_indices = np.argsort(fake_probs)[-3:]
    
    return suspicious_indices


# =========================
#  STREAMLIT APP
# =========================

def main():
    st.set_page_config(
        page_title="Deepfake Detection System",
        page_icon="🎭",
        layout="wide"
    )
    
    # Header
    st.title("🎭 Deepfake Detection System")
    st.markdown("### ResNeXt + LSTM Deep Learning Model")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        model_path = st.text_input(
            "Model Checkpoint Path",
            value="checkpoints/best_celebdf_v2.pt"
        )
        
        hidden_dim = st.slider(
            "Model Hidden Dimension",
            min_value=256,
            max_value=2048,
            value=512,
            step=256,
            help="Must match your trained model! Check training logs."
        )
        
        num_frames = st.slider(
            "Number of Frames to Analyze",
            min_value=5,
            max_value=20,
            value=10,
            help="More frames = more accurate but slower"
        )
        
        confidence_threshold = st.slider(
            "Fake Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Videos above this threshold are classified as fake"
        )
        
        st.markdown("---")
        st.header("📊 Model Info")
        st.markdown("""
        **Architecture**: ResNeXt-50 + LSTM
        - **Backbone**: ResNeXt-50 (32x4d)
        - **Temporal**: LSTM (adjustable hidden units)
        - **Dataset**: CelebDF (600 videos)
        - **Input**: Variable frames per video
        
        ⚠️ **Important**: Set hidden_dim to match your trained model!
        """)
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🎬 Single Video", "📁 Batch Processing", "📈 Model Performance"])
    
    with tab1:
        st.header("Upload a Video for Analysis")
        
        uploaded_file = st.file_uploader(
            "Choose a video file",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Upload a video to check if it's deepfake or real"
        )
        
        if uploaded_file is not None:
            # Save uploaded file temporarily
            with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                tmp_file.write(uploaded_file.read())
                video_path = tmp_file.name
            
            # Display video
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.video(video_path)
            
            with col2:
                overall_prob = None  # Initialize variable
                frame_probs = None
                frames = None
                frame_indices = None
                
                with st.spinner("🔍 Analyzing video..."):
                    # Load model
                    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
                    
                    try:
                        model = ResNeXtLSTM(num_classes=2, hidden_dim=hidden_dim).to(device)
                        
                        if os.path.exists(model_path):
                            checkpoint = torch.load(model_path, map_location=device)
                            if 'model_state_dict' in checkpoint:
                                model.load_state_dict(checkpoint['model_state_dict'])
                            else:
                                model.load_state_dict(checkpoint)
                            model.eval()
                            
                            # Predict
                            overall_prob, frame_probs, frames, frame_indices = predict_video(
                                model, video_path, device, num_frames
                            )
                            
                            if overall_prob is not None:
                                fake_prob = overall_prob[0]
                                real_prob = overall_prob[1]
                                is_fake = fake_prob > confidence_threshold
                                
                                # Display result
                                st.plotly_chart(
                                    create_confidence_gauge(
                                        fake_prob if is_fake else real_prob,
                                        is_fake
                                    ),
                                    use_container_width=True
                                )
                                
                                # Result message
                                if is_fake:
                                    st.error(f"⚠️ **DEEPFAKE DETECTED** - {fake_prob*100:.1f}% confidence")
                                else:
                                    st.success(f"✅ **REAL VIDEO** - {real_prob*100:.1f}% confidence")
                            else:
                                st.error("Failed to process video")
                        else:
                            st.error(f"Model checkpoint not found at: {model_path}")
                    
                    except Exception as e:
                        st.error(f"Error loading model: {str(e)}")
            
            # Detailed analysis
            if uploaded_file is not None and overall_prob is not None:
                st.markdown("---")
                st.header("📊 Detailed Analysis")
                
                # Temporal graph
                st.plotly_chart(
                    create_temporal_graph(frame_probs, frame_indices),
                    use_container_width=True
                )
                
                # Suspicious frames
                st.subheader("🔍 Most Suspicious Frames")
                suspicious_indices = highlight_suspicious_frames(frames, frame_probs)
                
                cols = st.columns(min(len(suspicious_indices), 3))
                for i, idx in enumerate(suspicious_indices[:3]):
                    with cols[i]:
                        st.image(
                            frames[idx],
                            caption=f"Frame {frame_indices[idx]} - Fake: {frame_probs[idx, 0]*100:.1f}%",
                            use_container_width=True
                        )
            
            # Cleanup
            try:
                os.unlink(video_path)
            except:
                pass
    
    with tab2:
        st.header("Batch Video Processing")
        st.info("Upload multiple videos to analyze them all at once")
        
        uploaded_files = st.file_uploader(
            "Choose multiple video files",
            type=['mp4', 'avi', 'mov', 'mkv'],
            accept_multiple_files=True
        )
        
        if uploaded_files and st.button("🚀 Analyze All Videos"):
            results = []
            
            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
            model = ResNeXtLSTM(num_classes=2, hidden_dim=hidden_dim).to(device)
            
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=device)
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                else:
                    model.load_state_dict(checkpoint)
                model.eval()
                
                progress_bar = st.progress(0)
                
                for i, uploaded_file in enumerate(uploaded_files):
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
                        tmp_file.write(uploaded_file.read())
                        video_path = tmp_file.name
                    
                    overall_prob, _, _, _ = predict_video(model, video_path, device, num_frames)
                    
                    if overall_prob is not None:
                        fake_prob = overall_prob[0]
                        is_fake = fake_prob > confidence_threshold
                        
                        results.append({
                            'Filename': uploaded_file.name,
                            'Prediction': 'FAKE' if is_fake else 'REAL',
                            'Fake Confidence': f"{fake_prob*100:.2f}%",
                            'Real Confidence': f"{overall_prob[1]*100:.2f}%"
                        })
                    
                    os.unlink(video_path)
                    progress_bar.progress((i + 1) / len(uploaded_files))
                
                # Display results table
                st.success(f"✅ Analyzed {len(results)} videos")
                st.dataframe(results, use_container_width=True)
                
    with tab3:
        st.header("📈 Model Performance")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Training Metrics")
            
            # Check if training curves exist
            if os.path.exists("results/loss_curve_v2.png"):
                st.image("results/loss_curve_v2.png", caption="Training and Validation Loss")
            else:
                st.info("Training loss curve not available")
            
            if os.path.exists("results/accuracy_curve_v2.png"):
                st.image("results/accuracy_curve_v2.png", caption="Training and Validation Accuracy")
            else:
                st.info("Training accuracy curve not available")
        
        with col2:
            st.subheader("Confusion Matrix")
            
            if os.path.exists("results/confusion_matrix_v2.png"):
                st.image("results/confusion_matrix_v2.png", caption="Model Confusion Matrix")
            else:
                st.info("Confusion matrix not available")
            
            st.markdown("---")
            st.subheader("Dataset Information")
            st.markdown("""
            - **Training Videos**: 600 (300 real, 300 fake)
            - **Validation Videos**: 160 (80 real, 80 fake)
            - **Source**: CelebDF Dataset
            - **Video Quality**: High-quality deepfakes
            """)


if __name__ == "__main__":
    main()