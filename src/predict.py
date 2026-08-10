import os
import argparse
import torch
import numpy as np
from src.data_loader import extract_features_from_file, EMOTION_MAP
from src.models import SERCNN, SERLSTM

# Set execution device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_trained_model(model_type="cnn", checkpoint_dir="models"):
    """Loads model with best checkpoints from training."""
    classes = list(EMOTION_MAP.values())
    num_classes = len(classes)
    
    if model_type.lower() == "cnn":
        model = SERCNN(num_classes=num_classes)
        checkpoint_name = "best_model_cnn.pth"
    else:
        model = SERLSTM(num_classes=num_classes)
        checkpoint_name = "best_model_lstm.pth"
        
    checkpoint_path = os.path.join(checkpoint_dir, checkpoint_name)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint file '{checkpoint_path}' not found! "
            f"Please run model training first: python src/train.py --model {model_type}"
        )
        
    # Load model weights
    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    
    return model, classes

def predict_emotion(audio_path, model_type="cnn", checkpoint_dir="models"):
    """Extracts features from an audio file and predicts its emotion."""
    # 1. Extract features
    features = extract_features_from_file(audio_path)
    if features is None:
        raise ValueError(f"Could not extract features from audio file: {audio_path}")
        
    # 2. Add batch dimension and convert to tensor: shape (1, 40, 130)
    features_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)
    
    # 3. Load model
    model, classes = load_trained_model(model_type, checkpoint_dir)
    
    # 4. Predict
    with torch.no_grad():
        logits = model(features_tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        
    # Get highest probability index
    pred_idx = np.argmax(probabilities)
    predicted_emotion = classes[pred_idx]
    confidence = probabilities[pred_idx]
    
    # Combine into sorted dictionary
    prob_dict = {classes[i]: float(probabilities[i]) for i in range(len(classes))}
    
    return predicted_emotion, confidence, prob_dict

def main():
    parser = argparse.ArgumentParser(description="Predict speech emotion from a WAV file")
    parser.add_argument("--audio", type=str, required=True, help="Path to input audio file (.wav)")
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "lstm"], help="Model type to use")
    parser.add_argument("--checkpoint_dir", type=str, default="models", help="Directory where models are saved")
    args = parser.parse_args()
    
    if not os.path.exists(args.audio):
        print(f"Error: Audio file '{args.audio}' does not exist.")
        return
        
    try:
        predicted_emotion, confidence, prob_dict = predict_emotion(
            audio_path=args.audio,
            model_type=args.model,
            checkpoint_dir=args.checkpoint_dir
        )
        
        print("\n" + "="*40)
        print("SPEECH EMOTION RECOGNITION RESULTS")
        print("="*40)
        print(f"File: {os.path.basename(args.audio)}")
        print(f"Model Type: {args.model.upper()}")
        print(f"Predicted Emotion: {predicted_emotion.upper()} ({confidence*100:.2f}% confidence)")
        print("\nEmotion Probability Distribution:")
        for emotion, prob in sorted(prob_dict.items(), key=lambda x: x[1], reverse=True):
            bar = "#" * int(prob * 30)
            print(f"  {emotion:<12}: {prob*100:>5.2f}% {bar}")
        print("="*40)
        
    except Exception as e:
        print(f"Error during prediction: {e}")

if __name__ == "__main__":
    main()
