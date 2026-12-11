"""
VocalSense - Predict emotion from a .wav file using the Wav2Vec2-based model.

Usage:
    python -m src.predict_file_wav2vec path\\to\\clip.wav
"""

import os
import sys
import argparse
import joblib
import numpy as np

from . import config
from . import wav2vec_features as w2v


def load_trained_wav2vec_model(models_dir=None):
    models_dir = models_dir or os.path.join(config.BASE_DIR, "models_wav2vec")
    scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
    label_encoder = joblib.load(os.path.join(models_dir, "label_encoder.pkl"))
    model = joblib.load(os.path.join(models_dir, "best_model.pkl"))
    with open(os.path.join(models_dir, "wav2vec_model_name.txt")) as f:
        wav2vec_model_name = f.read().strip()
    processor, w2v_model, torch = w2v.load_wav2vec_model(wav2vec_model_name)
    return model, scaler, label_encoder, processor, w2v_model, torch


def predict_emotion(file_path: str, models_dir: str = None):
    model, scaler, label_encoder, processor, w2v_model, torch = load_trained_wav2vec_model(models_dir)

    emb = w2v.extract_wav2vec_embedding(file_path, processor, w2v_model, torch)
    emb_scaled = scaler.transform(emb[np.newaxis, ...])

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(emb_scaled)[0]
    else:
        pred_idx = model.predict(emb_scaled)[0]
        probs = np.zeros(len(label_encoder.classes_))
        probs[pred_idx] = 1.0

    top_idx = int(np.argmax(probs))
    emotion = label_encoder.classes_[top_idx]
    confidence = float(probs[top_idx])
    ranked = sorted(zip(label_encoder.classes_, probs), key=lambda t: t[1], reverse=True)
    return emotion, confidence, ranked


def main():
    parser = argparse.ArgumentParser(description="Predict emotion from a .wav file using Wav2Vec2.")
    parser.add_argument("audio_path")
    parser.add_argument("--models_dir", default=os.path.join(config.BASE_DIR, "models_wav2vec"))
    args = parser.parse_args()

    if not os.path.exists(args.audio_path):
        print(f"File not found: {args.audio_path}")
        sys.exit(1)

    emotion, confidence, ranked = predict_emotion(args.audio_path, args.models_dir)
    display = config.EMOTION_DISPLAY.get(emotion, {"emoji": ""})
    print(f"\nPredicted emotion: {display['emoji']}  {emotion.upper()}  ({confidence * 100:.1f}% confidence)")
    print("\nFull breakdown:")
    for label, prob in ranked:
        bar = "#" * int(prob * 30)
        print(f"  {label:<10} {prob * 100:5.1f}% {bar}")


if __name__ == "__main__":
    main()
