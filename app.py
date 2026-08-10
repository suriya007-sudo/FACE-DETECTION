import os
import time
import subprocess
import threading
import json
import streamlit as st
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from src.predict import predict_emotion, predict_emotion
from src.data_loader import EMOTION_MAP

# Page configuration
st.set_page_config(
    page_title="Audiospectra - Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling (Dark Glassmorphism)
st.markdown("""
<style>
    /* Main body adjustments */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    
    /* Headers styling */
    h1, h2, h3 {
        font-family: 'Outfit', 'Inter', sans-serif !important;
        font-weight: 700;
        letter-spacing: -0.025em;
    }
    
    .main-title {
        background: linear-gradient(90deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
        text-align: center;
    }
    
    .subtitle {
        color: #94a3b8;
        font-size: 1.2rem;
        margin-bottom: 2.5rem;
        text-align: center;
    }
    
    /* Card Container */
    .glass-card {
        background: rgba(30, 41, 59, 0.45);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 20px;
    }
    
    /* Emotion tag colors */
    .emotion-badge {
        font-size: 1.8rem;
        font-weight: 800;
        padding: 10px 24px;
        border-radius: 50px;
        display: inline-block;
        margin-top: 10px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        text-shadow: 0 4px 10px rgba(0,0,0,0.3);
    }
    
    .emotion-angry { background: linear-gradient(135deg, #ef4444 0%, #b91c1c 100%); color: white; }
    .emotion-happy { background: linear-gradient(135deg, #eab308 0%, #ca8a04 100%); color: #1e293b; }
    .emotion-sad { background: linear-gradient(135deg, #3b82f6 0%, #1d4ed8 100%); color: white; }
    .emotion-fearful { background: linear-gradient(135deg, #8b5cf6 0%, #6d28d9 100%); color: white; }
    .emotion-calm { background: linear-gradient(135deg, #0ea5e9 0%, #0369a1 100%); color: white; }
    .emotion-neutral { background: linear-gradient(135deg, #64748b 0%, #475569 100%); color: white; }
    .emotion-disgust { background: linear-gradient(135deg, #10b981 0%, #047857 100%); color: white; }
    .emotion-surprised { background: linear-gradient(135deg, #ec4899 0%, #be185d 100%); color: white; }
</style>
""", unsafe_allow_html=True)

# Helper function to check if models exist
def get_model_status():
    cnn_exists = os.path.exists("models/best_model_cnn.pth")
    lstm_exists = os.path.exists("models/best_model_lstm.pth")
    return cnn_exists, lstm_exists

def run_training_in_background(model_type, epochs):
    """Launches the training script in a subprocess."""
    cmd = ["python", "src/train.py", "--model", model_type, "--epochs", str(epochs)]
    process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    
    st.session_state.training_logs = ""
    st.session_state.training_running = True
    
    while True:
        output = process.stdout.readline()
        if output == '' and process.poll() is not None:
            break
        if output:
            st.session_state.training_logs += output
            
    st.session_state.training_running = False

# Session State initializations
if 'training_running' not in st.session_state:
    st.session_state.training_running = False
if 'training_logs' not in st.session_state:
    st.session_state.training_logs = ""

# Sidebar controls
st.sidebar.markdown("<h2 style='text-align: center;'>⚙️ Control Center</h2>", unsafe_allow_html=True)

model_type = st.sidebar.selectbox(
    "Choose Active Deep Learning Model",
    options=["CNN (Recommended)", "LSTM"],
    index=0
)
model_key = "cnn" if "CNN" in model_type else "lstm"

cnn_ok, lstm_ok = get_model_status()
current_ok = cnn_ok if model_key == "cnn" else lstm_ok

# Display Model Status
st.sidebar.markdown("### 📊 Model Status")
if current_ok:
    st.sidebar.success(f"✅ {model_key.upper()} checkpoint is loaded and ready.")
else:
    st.sidebar.warning(f"⚠️ {model_key.upper()} checkpoint not found! Please train the model.")

st.sidebar.markdown("---")

# Training Panel
st.sidebar.markdown("### 🏋️ Training Console")
train_epochs = st.sidebar.slider("Epochs", min_value=5, max_value=50, value=20, step=5)

if st.sidebar.button("Train Selected Model", disabled=st.session_state.training_running):
    # Run training
    t = threading.Thread(target=run_training_in_background, args=(model_key, train_epochs))
    t.start()
    st.rerun()

if st.session_state.training_running:
    st.sidebar.info("⏳ Training is in progress... Check logs below.")
    st.sidebar.code(st.session_state.training_logs[-400:], language="text")
    time.sleep(1)
    st.rerun()
elif st.session_state.training_logs:
    st.sidebar.success("🎉 Training complete!")
    if st.sidebar.button("Clear logs"):
        st.session_state.training_logs = ""
        st.rerun()

# Title headers
st.markdown("<h1 class='main-title'>🎙️ Audiospectra</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>State-of-the-Art Speech Emotion Recognition System utilizing Deep Neural Networks</p>", unsafe_allow_html=True)

# Main App Tabs
tab_rec, tab_perf, tab_dataset = st.tabs(["🎯 Real-time Classifier", "📈 Performance Insights", "📚 Dataset Overview"])

# ----------------- REAL-TIME RECOGNITION TAB -----------------
with tab_rec:
    col1, col2 = st.columns([1, 1], gap="large")
    
    with col1:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<h3>🔊 Audio Input Selection</h3>", unsafe_allow_html=True)
        
        # Choice of upload or use sample
        input_mode = st.radio("Select Audio Source", ["Upload Audio File (.wav)", "Use Demo Sample (RAVDESS)"])
        
        uploaded_file = None
        sample_file_path = None
        
        if input_mode == "Upload Audio File (.wav)":
            uploaded_file = st.file_uploader("Upload a WAV recording of a spoken sentence", type=["wav"])
        else:
            demo_choices = {
                "Angry Sentence (Male Actor)": "data/ravdess_speech/Actor_01/03-01-05-01-01-01-01.wav",
                "Happy Sentence (Female Actor)": "data/ravdess_speech/Actor_02/03-01-03-02-01-01-02.wav",
                "Sad Sentence (Male Actor)": "data/ravdess_speech/Actor_03/03-01-04-01-01-01-03.wav",
                "Surprised Sentence (Female Actor)": "data/ravdess_speech/Actor_04/03-01-08-02-02-01-04.wav"
            }
            demo_select = st.selectbox("Choose a Demo Sample", list(demo_choices.keys()))
            sample_file_path = demo_choices[demo_select]
            
            # Verify demo sample exists, otherwise show download warning
            if not os.path.exists(sample_file_path):
                st.info("💡 Demo files will be available after downloading/extracting the RAVDESS dataset. "
                        "You can trigger this by clicking 'Train Selected Model' in the sidebar or running the preprocessing pipeline.")
        
        audio_path_to_predict = None
        
        if uploaded_file is not None:
            # Save uploaded file temporarily in scratch
            os.makedirs("scratch", exist_ok=True)
            temp_path = os.path.join("scratch", "temp_upload.wav")
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            audio_path_to_predict = temp_path
            st.audio(uploaded_file, format='audio/wav')
        elif sample_file_path and os.path.exists(sample_file_path):
            audio_path_to_predict = sample_file_path
            with open(sample_file_path, "rb") as f:
                st.audio(f.read(), format='audio/wav')
                
        # Inference Action
        if audio_path_to_predict:
            if not current_ok:
                st.error(f"❌ Cannot run inference. Please train the {model_key.upper()} model first to create the checkpoint.")
            else:
                predict_button = st.button("🔍 Recognize Emotion", type="primary")
                
                if predict_button:
                    with st.spinner("Extracting audio features & running inference..."):
                        try:
                            pred_emotion, conf, probs = predict_emotion(
                                audio_path=audio_path_to_predict,
                                model_type=model_key
                            )
                            
                            st.session_state.prediction = {
                                "emotion": pred_emotion,
                                "confidence": conf,
                                "probabilities": probs,
                                "audio_path": audio_path_to_predict
                            }
                        except Exception as e:
                            st.error(f"Prediction Error: {e}")
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Audio Signal Visualizations
        if audio_path_to_predict:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<h3>📊 Audio Waveform & Mel Spectrogram</h3>", unsafe_allow_html=True)
            
            # Load and plot signal details
            try:
                y, sr = librosa.load(audio_path_to_predict, sr=22050)
                
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
                fig.patch.set_facecolor('#0f172a')
                
                # Waveform
                librosa.display.waveshow(y, sr=sr, ax=ax1, color='#818cf8')
                ax1.set_title("Waveform (Time Domain)", color='white', fontsize=12)
                ax1.set_ylabel("Amplitude", color='white')
                ax1.tick_params(colors='white')
                ax1.set_facecolor('#1e293b')
                ax1.grid(color='#334155', alpha=0.5)
                
                # Mel Spectrogram
                S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
                S_dB = librosa.power_to_db(S, ref=np.max)
                img = librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', ax=ax2, cmap='magma')
                ax2.set_title("Mel Spectrogram (Frequency Domain)", color='white', fontsize=12)
                ax2.set_ylabel("Hz", color='white')
                ax2.tick_params(colors='white')
                ax2.set_facecolor('#1e293b')
                ax2.grid(color='#334155', alpha=0.5)
                
                plt.tight_layout()
                st.pyplot(fig)
            except Exception as e:
                st.error(f"Visualization Error: {e}")
                
            st.markdown("</div>", unsafe_allow_html=True)
            
    with col2:
        st.markdown("<div class='glass-card' style='height: 100%;'>", unsafe_allow_html=True)
        st.markdown("<h3>🔮 Classification Results</h3>", unsafe_allow_html=True)
        
        if 'prediction' in st.session_state and st.session_state.prediction["audio_path"] == audio_path_to_predict:
            pred = st.session_state.prediction
            emotion = pred["emotion"]
            confidence = pred["confidence"]
            probs = pred["probabilities"]
            
            # Show predicted emotion card
            badge_class = f"emotion-{emotion.lower()}"
            st.markdown(f"""
            <div style='text-align: center; padding: 20px 0;'>
                <p style='color: #94a3b8; font-size: 1.1rem; margin-bottom: 5px;'>PREDICTED EMOTION</p>
                <div class='emotion-badge {badge_class}'>{emotion}</div>
                <h2 style='margin-top: 15px; font-weight: 800;'>{confidence*100:.2f}% Confidence</h2>
            </div>
            """, unsafe_allow_html=True)
            
            # Plot interactive distribution using Plotly
            st.markdown("<h4>Probability Distribution</h4>", unsafe_allow_html=True)
            
            # Sort emotions for cleaner representation
            sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=False)
            emotions_list = [x[0].upper() for x in sorted_probs]
            values_list = [x[1] * 100 for x in sorted_probs]
            
            # Choose color mapping matching our design
            colors_map = {
                "NEUTRAL": "#64748b", "CALM": "#0ea5e9", "HAPPY": "#eab308", "SAD": "#3b82f6",
                "ANGRY": "#ef4444", "FEARFUL": "#8b5cf6", "DISGUST": "#10b981", "SURPRISED": "#ec4899"
            }
            colors_list = [colors_map.get(e, "#6366f1") for e in emotions_list]
            
            fig = go.Figure(go.Bar(
                x=values_list,
                y=emotions_list,
                orientation='h',
                marker=dict(color=colors_list, line=dict(color='rgba(255,255,255,0.1)', width=1)),
                hovertemplate='%{y}: %{x:.2f}%<extra></extra>'
            ))
            
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(
                    title="Confidence Percentage (%)",
                    color="#94a3b8",
                    gridcolor="rgba(255,255,255,0.05)",
                    range=[0, 100]
                ),
                yaxis=dict(color="#94a3b8"),
                margin=dict(l=20, r=20, t=10, b=10),
                height=350
            )
            
            st.plotly_chart(fig, use_container_width=True)
            
        else:
            st.info("👈 Upload or choose an audio sample, then click 'Recognize Emotion' to run predictions.")
            
        st.markdown("</div>", unsafe_allow_html=True)


# ----------------- PERFORMANCE INSIGHTS TAB -----------------
with tab_perf:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<h3>📈 Model Training History & Evaluation Metrics</h3>", unsafe_allow_html=True)
    
    col_sel_model = st.selectbox("Show metrics for:", ["CNN Model", "LSTM Model"])
    sel_key = "cnn" if "CNN" in col_sel_model else "lstm"
    
    curves_file = f"models/training_curves_{sel_key}.png"
    cm_file = f"models/confusion_matrix_{sel_key}.png"
    report_file = f"models/classification_report_{sel_key}.txt"
    
    if os.path.exists(curves_file) and os.path.exists(cm_file):
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.image(curves_file, caption=f"{col_sel_model} Learning Curves (Loss & Accuracy)", use_container_width=True)
        with col_img2:
            st.image(cm_file, caption=f"{col_sel_model} Confusion Matrix (Validation Split)", use_container_width=True)
            
        if os.path.exists(report_file):
            st.markdown("<h4>📋 Classification Performance Metrics</h4>", unsafe_allow_html=True)
            with open(report_file, 'r') as f:
                report_content = f.read()
            st.text_area("Precision, Recall, and F1-Score metrics", report_content, height=280)
    else:
        st.warning(f"⚠️ Performance graphs for {col_sel_model} are not available yet. Please train the model to output these metrics.")
    st.markdown("</div>", unsafe_allow_html=True)


# ----------------- DATASET OVERVIEW TAB -----------------
with tab_dataset:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<h3>📚 About the RAVDESS Dataset</h3>", unsafe_allow_html=True)
    st.markdown("""
    The **Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS)** is a validated, multimodal database containing vocal recordings of North American English speakers.
    
    #### Key Dataset Details:
    *   **Actors:** 24 professional actors (12 male, 12 female).
    *   **Vocal Modality:** Speech and Song recordings.
    *   **Trial Count:** 60 trials per actor for speech recordings.
    *   **Audio Format:** 16-bit, 48 kHz uncompressed WAV format.
    
    #### Emotions Evaluated:
    Our Speech Emotion Recognition system recognizes **8 distinct emotions** from the database:
    1.  **Neutral** (calm, baseline expression)
    2.  **Calm** (mild, peaceful speaking tone)
    3.  **Happy** (energetic, positive speaking tone)
    4.  **Sad** (lowered pitch, slower speech patterns)
    5.  **Angry** (loud, high energy, sharp acoustic transients)
    6.  **Fearful** (fast tempo, higher vocal pitch variations)
    7.  **Disgust** (low energy, distinct spectral contours)
    8.  **Surprised** (rapid pitch rise, high energy release)
    
    #### Speaker Independence:
    To ensure real-world capability, our preprocessing splits actors as:
    *   **Training Set:** Actors `01` through `20` (unseen by testing validation).
    *   **Test Set:** Actors `21` through `24` (used exclusively for validation).
    
    This ensures that the model learns to identify **acoustic emotional cues** rather than simply memorizing the specific voices of individual actors (speaker leakage prevention).
    """)
    st.markdown("</div>", unsafe_allow_html=True)
