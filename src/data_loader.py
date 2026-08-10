import os
import zipfile
import urllib.request
import numpy as np
import librosa
from tqdm import tqdm

# Emotion mapping for RAVDESS
EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# Hyperparameters for feature extraction
SAMPLE_RATE = 22050
DURATION = 3.0  # seconds
N_MFCC = 40
MAX_FRAMES = 130  # expected frames for 3 seconds of audio at sr=22050, hop_length=512

def download_progress(block_num, block_size, total_size):
    """Callback function to show progress of download."""
    downloaded = block_num * block_size
    percent = min(100, (downloaded / total_size) * 100) if total_size > 0 else 0
    print(f"\rDownloading: {percent:.2f}% ({downloaded / (1024 * 1024):.2f} MB / {total_size / (1024 * 1024):.2f} MB)", end="")

def download_and_extract_dataset(data_dir="data"):
    """Downloads RAVDESS Speech zip and extracts it."""
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "Audio_Speech_Actors_01-24.zip")
    extract_dir = os.path.join(data_dir, "ravdess_speech")
    
    url = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip"
    
    # Download zip if not exists
    if not os.path.exists(zip_path):
        print(f"Downloading RAVDESS dataset from {url}...")
        try:
            urllib.request.urlretrieve(url, zip_path, download_progress)
            print("\nDownload complete!")
        except Exception as e:
            print(f"\nError downloading dataset: {e}")
            raise e
    else:
        print("RAVDESS zip file already exists.")
        
    # Extract zip if extract directory does not exist
    if not os.path.exists(extract_dir):
        print(f"Extracting {zip_path} to {extract_dir}...")
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
            print("Extraction complete!")
        except Exception as e:
            print(f"Error extracting dataset: {e}")
            raise e
    else:
        print("Dataset already extracted.")
        
    return extract_dir

def extract_features_from_file(file_path):
    """Loads a wav file, pads/truncates it, and extracts normalized MFCCs."""
    try:
        # Load audio (mono)
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE, duration=DURATION)
        
        # Determine fixed length in samples
        target_length = int(SAMPLE_RATE * DURATION)
        
        # Pad or truncate raw audio sequence to ensure consistency
        if len(y) < target_length:
            y = np.pad(y, (0, target_length - len(y)), mode='constant')
        else:
            y = y[:target_length]
            
        # Extract MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        
        # Pad/truncate frames in time dimension to MAX_FRAMES
        if mfccs.shape[1] < MAX_FRAMES:
            mfccs = np.pad(mfccs, ((0, 0), (0, MAX_FRAMES - mfccs.shape[1])), mode='constant')
        else:
            mfccs = mfccs[:, :MAX_FRAMES]
            
        # Standardize MFCCs (mean subtraction and variance scaling)
        mean = np.mean(mfccs, axis=1, keepdims=True)
        std = np.std(mfccs, axis=1, keepdims=True) + 1e-6
        mfccs_normalized = (mfccs - mean) / std
        
        return mfccs_normalized
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def preprocess_and_cache_dataset(data_dir="data", force_rebuild=False):
    """Processes dataset, splits by actor to avoid speaker leakage, and caches features."""
    cache_path = os.path.join(data_dir, "processed_features.npz")
    
    if os.path.exists(cache_path) and not force_rebuild:
        print(f"Loading cached features from {cache_path}...")
        data = np.load(cache_path)
        return data['X_train'], data['X_test'], data['y_train'], data['y_test'], list(EMOTION_MAP.values())
        
    # Download and extract first
    extract_dir = download_and_extract_dataset(data_dir)
    
    print("Beginning feature extraction. This may take 1-2 minutes...")
    X_train = []
    y_train = []
    X_test = []
    y_test = []
    
    # Iterate through all files in the directory recursively
    files_processed = 0
    for root, _, files in os.walk(extract_dir):
        for file in files:
            if file.endswith(".wav"):
                # Filename coding format: 03-01-06-01-02-01-12.wav
                parts = file.split("-")
                if len(parts) < 7:
                    continue
                    
                emotion_code = parts[2]
                actor_code = parts[6].split(".")[0]
                
                emotion_name = EMOTION_MAP.get(emotion_code)
                if not emotion_name:
                    continue
                
                # Class mapping index (0 to 7)
                emotion_idx = list(EMOTION_MAP.keys()).index(emotion_code)
                
                file_path = os.path.join(root, file)
                features = extract_features_from_file(file_path)
                
                if features is not None:
                    actor_num = int(actor_code)
                    # Speaker-independent train-test split:
                    # Train on actors 1-20, test on actors 21-24
                    if actor_num <= 20:
                        X_train.append(features)
                        y_train.append(emotion_idx)
                    else:
                        X_test.append(features)
                        y_test.append(emotion_idx)
                    
                    files_processed += 1
                    if files_processed % 100 == 0:
                        print(f"Processed {files_processed} files...")

    X_train = np.array(X_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.int64)
    X_test = np.array(X_test, dtype=np.float32)
    y_test = np.array(y_test, dtype=np.int64)
    
    print(f"Feature extraction complete! Total files processed: {files_processed}")
    print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")
    
    # Save cache
    np.savez_compressed(cache_path, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
    print(f"Cached processed dataset to {cache_path}")
    
    return X_train, X_test, y_train, y_test, list(EMOTION_MAP.values())

if __name__ == "__main__":
    # Test dataset downloader and loader
    X_tr, X_te, y_tr, y_te, classes = preprocess_and_cache_dataset()
    print("Preprocess run successful!")
