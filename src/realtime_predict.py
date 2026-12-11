"""
VocalSense - Real-time emotion recognition from a live microphone.

Implements the "Real-Time Display" step from the methodology slide: the
system continuously listens, extracts MFCC-based features from each short
chunk of speech, classifies it with the trained model, and prints the
predicted emotion live in the terminal.

Requires a working microphone and the `sounddevice` package
(pip install sounddevice).

Usage:
    python -m src.realtime_predict
    python -m src.realtime_predict --chunk_seconds 2 --device 1
"""

import os
import sys
import argparse
import time
import threading
import numpy as np

from . import config
from .predict_file import load_trained_model
from . import feature_extraction

# Serializes access to the microphone so overlapping calls (e.g. clicking
# Start twice in the GUI) can't corrupt the recording buffer.
_AUDIO_LOCK = threading.Lock()


def rms_energy(signal: np.ndarray) -> float:
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))


def record_chunk(sd, chunk_seconds: float, sr: int, device=None) -> np.ndarray:
    """Thread-safe microphone recording. Always returns a finite, clean signal."""
    with _AUDIO_LOCK:
        recording = sd.rec(int(chunk_seconds * sr), samplerate=sr, channels=1,
                            dtype="float32", device=device)
        sd.wait()
    signal = recording.flatten()
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    # Clip to the valid audio range in case of any device glitch
    signal = np.clip(signal, -1.0, 1.0)
    return signal


def classify_chunk(signal: np.ndarray, sr: int, model, scaler, label_encoder, model_name: str):
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    if model_name == "CNN":
        mfcc = feature_extraction.extract_mfcc_sequence_from_signal(signal, sr)
        probs = model.predict(mfcc[np.newaxis, ...].astype(np.float32), verbose=0)[0]
    else:
        feat = feature_extraction.extract_feature_vector_from_signal(signal, sr)
        feat_scaled = scaler.transform(feat[np.newaxis, ...])
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(feat_scaled)[0]
        else:
            pred_idx = model.predict(feat_scaled)[0]
            probs = np.zeros(len(label_encoder.classes_))
            probs[pred_idx] = 1.0

    top_idx = int(np.argmax(probs))
    return label_encoder.classes_[top_idx], float(probs[top_idx])


def print_live(emotion: str, confidence: float):
    display = config.EMOTION_DISPLAY.get(emotion, {"emoji": "?"})
    bar = "#" * int(confidence * 30)
    # \r + fixed width keeps this on one line, refreshing in place
    line = f"\r{display['emoji']}  {emotion.upper():<10} {confidence * 100:5.1f}% {bar:<30}"
    sys.stdout.write(line)
    sys.stdout.flush()


def run(chunk_seconds: float, models_dir: str, device=None):
    try:
        import sounddevice as sd
    except ImportError:
        print("This script needs `sounddevice`. Install it with: pip install sounddevice")
        sys.exit(1)

    print("[realtime_predict] Loading trained model...")
    model, scaler, label_encoder, model_name = load_trained_model(models_dir)
    print(f"[realtime_predict] Using model: {model_name}")
    print("[realtime_predict] Listening... (Ctrl+C to stop)\n")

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

            emotion, confidence = classify_chunk(signal, sr, model, scaler, label_encoder, model_name)
            print_live(emotion, confidence)

    except KeyboardInterrupt:
        print("\n\n[realtime_predict] Stopped.")


def main():
    parser = argparse.ArgumentParser(description="Real-time microphone emotion recognition.")
    parser.add_argument("--chunk_seconds", type=float, default=config.LISTEN_CHUNK_SECONDS,
                         help="Seconds of audio analyzed per prediction")
    parser.add_argument("--models_dir", default=config.MODELS_DIR)
    parser.add_argument("--device", type=int, default=None, help="Input device index (see `python -m sounddevice`)")
    args = parser.parse_args()

    if not os.path.exists(os.path.join(args.models_dir, "best_model_name.txt")):
        print("No trained model found. Run training first, e.g.:\n"
              "  python -m src.train --data_dir data/ravdess\n"
              "  python -m src.train --demo   (to try the pipeline without a dataset)")
        sys.exit(1)

    run(args.chunk_seconds, args.models_dir, args.device)


if __name__ == "__main__":
    main()
