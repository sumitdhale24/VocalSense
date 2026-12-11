"""
VocalSense - Real-time emotion recognition using the Wav2Vec2-based model.

Same terminal-based live loop as src/realtime_predict.py, but classifies
using Wav2Vec2 embeddings instead of hand-crafted MFCC features.

Usage:
    python -m src.realtime_predict_wav2vec
"""

import os
import sys
import argparse
import time
import threading
import numpy as np

from . import config
from .predict_file_wav2vec import load_trained_wav2vec_model
from . import wav2vec_features as w2v

_AUDIO_LOCK = threading.Lock()


def rms_energy(signal: np.ndarray) -> float:
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))


def record_chunk(sd, chunk_seconds: float, sr: int, device=None) -> np.ndarray:
    with _AUDIO_LOCK:
        recording = sd.rec(int(chunk_seconds * sr), samplerate=sr, channels=1,
                            dtype="float32", device=device)
        sd.wait()
    signal = recording.flatten()
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    signal = np.clip(signal, -1.0, 1.0)
    return signal


def classify_chunk(signal, sr, model, scaler, label_encoder, processor, w2v_model, torch):
    emb = w2v.extract_wav2vec_embedding_from_signal(signal, sr, processor, w2v_model, torch)
    emb_scaled = scaler.transform(emb[np.newaxis, ...])
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(emb_scaled)[0]
    else:
        pred_idx = model.predict(emb_scaled)[0]
        probs = np.zeros(len(label_encoder.classes_))
        probs[pred_idx] = 1.0
    top_idx = int(np.argmax(probs))
    return label_encoder.classes_[top_idx], float(probs[top_idx])


def print_live(emotion, confidence):
    display = config.EMOTION_DISPLAY.get(emotion, {"emoji": "?"})
    bar = "#" * int(confidence * 30)
    line = f"\r{display['emoji']}  {emotion.upper():<10} {confidence * 100:5.1f}% {bar:<30}"
    sys.stdout.write(line)
    sys.stdout.flush()


def run(chunk_seconds: float, models_dir: str, device=None):
    try:
        import sounddevice as sd
    except ImportError:
        print("This script needs `sounddevice`. Install it with: pip install sounddevice")
        sys.exit(1)

    print("[realtime_predict_wav2vec] Loading trained model...")
    model, scaler, label_encoder, processor, w2v_model, torch = load_trained_wav2vec_model(models_dir)
    print("[realtime_predict_wav2vec] Listening... (Ctrl+C to stop)\n")

    sr = config.SAMPLE_RATE
    try:
        while True:
            signal = record_chunk(sd, chunk_seconds, sr, device=device)

            if rms_energy(signal) < config.SILENCE_RMS_THRESHOLD:
                sys.stdout.write("\r" + " " * 60 + "\r")
                sys.stdout.write("...listening (silence)")
                sys.stdout.flush()
                time.sleep(0.1)
                continue

            emotion, confidence = classify_chunk(
                signal, sr, model, scaler, label_encoder, processor, w2v_model, torch)
            print_live(emotion, confidence)

    except KeyboardInterrupt:
        print("\n\n[realtime_predict_wav2vec] Stopped.")


def main():
    parser = argparse.ArgumentParser(description="Real-time microphone emotion recognition (Wav2Vec2).")
    parser.add_argument("--chunk_seconds", type=float, default=config.LISTEN_CHUNK_SECONDS)
    parser.add_argument("--models_dir", default=os.path.join(config.BASE_DIR, "models_wav2vec"))
    parser.add_argument("--device", type=int, default=None)
    args = parser.parse_args()

    if not os.path.exists(os.path.join(args.models_dir, "best_model_name.txt")):
        print("No trained Wav2Vec2 model found. Run training first:\n"
              "  python -m src.train_wav2vec --data_dir data/ravdess data/custom ...")
        sys.exit(1)

    run(args.chunk_seconds, args.models_dir, args.device)


if __name__ == "__main__":
    main()
