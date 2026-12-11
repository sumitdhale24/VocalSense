"""
VocalSense - Predict the emotion in a single .wav file using the saved model.

Usage:
    python -m src.predict_file path/to/clip.wav
"""

import os
import sys
import argparse
import joblib
import numpy as np

from . import config
from . import feature_extraction


def load_trained_model(models_dir: str = config.MODELS_DIR):
    with open(os.path.join(models_dir, "best_model_name.txt")) as f:
        best_name = f.read().strip()

    scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
    label_encoder = joblib.load(os.path.join(models_dir, "label_encoder.pkl"))

    if best_name == "CNN":
        from tensorflow.keras.models import load_model
        model = load_model(os.path.join(models_dir, "best_model_cnn.keras"))
    else:
        model = joblib.load(os.path.join(models_dir, "best_model.pkl"))

    return model, scaler, label_encoder, best_name


def predict_emotion(file_path: str, models_dir: str = config.MODELS_DIR):
    model, scaler, label_encoder, model_name = load_trained_model(models_dir)

    if model_name == "CNN":
        seq = feature_extraction.extract_mfcc_sequence(file_path)
        probs = model.predict(seq[np.newaxis, ...], verbose=0)[0]
    else:
        feat = feature_extraction.extract_feature_vector(file_path)
        feat_scaled = scaler.transform(feat[np.newaxis, ...])
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(feat_scaled)[0]
        else:
            pred_idx = model.predict(feat_scaled)[0]
            probs = np.zeros(len(label_encoder.classes_))
            probs[pred_idx] = 1.0

    top_idx = int(np.argmax(probs))
    emotion = label_encoder.classes_[top_idx]
    confidence = float(probs[top_idx])

    ranked = sorted(zip(label_encoder.classes_, probs), key=lambda t: t[1], reverse=True)
    return emotion, confidence, ranked, model_name


def main():
    parser = argparse.ArgumentParser(description="Predict emotion from a .wav file.")
    parser.add_argument("audio_path", help="Path to a .wav file")
    parser.add_argument("--models_dir", default=config.MODELS_DIR)
    args = parser.parse_args()

    if not os.path.exists(args.audio_path):
        print(f"File not found: {args.audio_path}")
        sys.exit(1)

    emotion, confidence, ranked, model_name = predict_emotion(args.audio_path, args.models_dir)

    display = config.EMOTION_DISPLAY.get(emotion, {"emoji": ""})
    print(f"\nModel used: {model_name}")
    print(f"Predicted emotion: {display['emoji']}  {emotion.upper()}  ({confidence * 100:.1f}% confidence)")
    print("\nFull breakdown:")
    for label, prob in ranked:
        bar = "#" * int(prob * 30)
        print(f"  {label:<10} {prob * 100:5.1f}% {bar}")


if __name__ == "__main__":
    main()
