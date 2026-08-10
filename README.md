# Speech Emotion Recognition (SER) System

A modular Speech Emotion Recognition (SER) pipeline utilizing deep neural networks to classify vocal recordings into 8 distinct emotional categories: *neutral, calm, happy, sad, angry, fearful, disgust, and surprised*.

The system is trained on the validated **RAVDESS** dataset and features a premium local Streamlit-based web dashboard.

---

## Folder Structure

```text
d:/suriya/
├── data/                      # Raw and preprocessed dataset folders
│   ├── Audio_Speech_Actors_01-24.zip
│   ├── ravdess_speech/        # Extracted WAV audio actors files
│   └── processed_features.npz # Cached features (MFCC) for fast training
├── models/                    # Model training checkpoints and metrics
│   ├── best_model_cnn.pth
│   ├── best_model_lstm.pth
│   ├── confusion_matrix_cnn/lstm.png
│   └── training_curves_cnn/lstm.png
├── src/
│   ├── data_loader.py         # Dataset download, extraction, and MFCC processing
│   ├── models.py              # PyTorch model definitions (SERCNN and SERLSTM)
│   ├── train.py               # Model training and validation script
│   └── predict.py             # Inference runner for individual WAV files
├── app.py                     # Streamlit web application
├── requirements.txt           # Python dependency file
└── README.md                  # Project documentation
```

---

## Setup & Running Instructions

### 1. Installation
Install the project dependencies (ensure PyTorch and Librosa are ready):
```bash
pip install -r requirements.txt
```

### 2. Launch the Streamlit Web Application
You can run the web dashboard instantly. The application will check for existing checkpoints and download/train them on demand if missing.
```bash
streamlit run app.py
```

Once launched, open the local URL (typically `http://localhost:8501`) in your browser to:
*   Upload your own `.wav` voice recording or choose a demo audio sample.
*   Visualize the speech waveform and Mel Spectrogram in real-time.
*   Get interactive classification distributions across all 8 emotional categories.
*   Analyze performance curves and confusion matrices.

### 3. Model Training (CLI)
You can train either model from the command-line interface. The pipeline automatically splits training speaker-independently (Actors 1-20 for training, 21-24 for test) to prevent voice leakage:

*   **Train CNN Model:**
    ```bash
    python -m src.train --model cnn --epochs 15
    ```
*   **Train LSTM Model:**
    ```bash
    python -m src.train --model lstm --epochs 15
    ```

### 4. Direct Inference (CLI)
Run prediction on an arbitrary WAV file:
```bash
python -m src.predict --audio path/to/recording.wav --model cnn
```

---

## Technical Details

### Feature Extraction
*   **Audio Loading:** Loaded at a standardized sample rate of `22,050 Hz` (mono).
*   **Sample Length:** Fixed at `3.0 seconds` (padded or truncated raw signals).
*   **MFCCs:** 40 coefficients extracted using `librosa.feature.mfcc` and standardized (zero-mean, unit-variance). Output tensor dimensions: `(40, 130)`.

### Models
1.  **SERCNN (Convolutional Neural Network):** Implemented in PyTorch. Processes the `(40, 130)` matrix as a single-channel spectrogram image. Features 4 2D Conv layers, Batch Normalization, Max Pooling, Dropout (0.25 - 0.4), and Dense classification layers.
2.  **SERLSTM (Recurrent Neural Network):** Processes the temporal sequence of frames: shape `(130, 40)`. Built with a bidirectional 2-layer LSTM and a dense classifier head.
