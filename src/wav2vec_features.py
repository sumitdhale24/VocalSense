"""
VocalSense - Wav2Vec2-based feature extraction

Wav2Vec2 is a self-supervised speech model pretrained on thousands of hours
of real-world audio, across many speakers, accents, and recording
conditions. Using its learned representations as features - instead of
hand-crafted MFCCs - is one of the most effective ways to make a speech
emotion recognizer generalize across different microphones and accents,
which directly targets "works on the dataset, unreliable on my laptop mic".

This module treats Wav2Vec2 as a FROZEN feature extractor (its own weights
are never updated) and feeds its embeddings into a lightweight classifier
(SVM / Random Forest / MLP), trained in src/train_wav2vec.py. This keeps
things fast enough to run on a normal laptop CPU - fully fine-tuning the
transformer itself would need a GPU and far more time, which usually isn't
practical under a project deadline.

Requires: pip install torch transformers
"""

import numpy as np
import librosa

WAV2VEC_SAMPLE_RATE = 16000  # Wav2Vec2 models expect 16kHz mono audio

_model_cache = {}


def load_wav2vec_model(model_name: str = "facebook/wav2vec2-base"):
    """Load (and cache in-process) a pretrained Wav2Vec2 processor + model.

    The very first call downloads the model from Hugging Face (a few hundred
    MB) and caches it locally under ~/.cache/huggingface - later calls and
    later script runs reuse that cache and are fast to load.
    """
    if model_name in _model_cache:
        return _model_cache[model_name]

    try:
        import torch
        from transformers import Wav2Vec2Processor, Wav2Vec2Model
    except ImportError as e:
        raise ImportError(
            "Wav2Vec2 support needs PyTorch and Transformers.\n"
            "Install with: pip install torch transformers\n"
            f"(Original error: {e})"
        )

    print(f"[wav2vec_features] Loading '{model_name}' "
          f"(first run downloads it - can take a few minutes)...")
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2Model.from_pretrained(model_name)
    model.eval()  # inference mode: disables dropout etc.

    _model_cache[model_name] = (processor, model, torch)
    print("[wav2vec_features] Model ready.")
    return processor, model, torch


def _embed(signal: np.ndarray, processor, model, torch) -> np.ndarray:
    """Run one waveform through Wav2Vec2 and mean-pool its hidden states into
    a single fixed-length embedding vector (768-dim for the base model)."""
    inputs = processor(signal, sampling_rate=WAV2VEC_SAMPLE_RATE, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    return np.atleast_1d(embedding).astype(np.float32)


def extract_wav2vec_embedding(file_path: str, processor, model, torch,
                               duration: float = 3.0) -> np.ndarray:
    """Extract a Wav2Vec2 embedding from an audio file on disk."""
    signal, _ = librosa.load(file_path, sr=WAV2VEC_SAMPLE_RATE, duration=duration)
    trimmed, _ = librosa.effects.trim(signal, top_db=25)
    if len(trimmed) > 0:
        signal = trimmed
    if len(signal) < int(WAV2VEC_SAMPLE_RATE * 0.2):
        signal = np.pad(signal, (0, int(WAV2VEC_SAMPLE_RATE * 0.5) - len(signal)))
    return _embed(signal, processor, model, torch)


def extract_wav2vec_embedding_from_signal(signal: np.ndarray, sr: int,
                                           processor, model, torch) -> np.ndarray:
    """Extract a Wav2Vec2 embedding from an in-memory waveform (live microphone)."""
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    signal = np.clip(signal, -1.0, 1.0)
    if sr != WAV2VEC_SAMPLE_RATE:
        signal = librosa.resample(signal, orig_sr=sr, target_sr=WAV2VEC_SAMPLE_RATE)
    trimmed, _ = librosa.effects.trim(signal, top_db=25)
    if len(trimmed) > 0:
        signal = trimmed
    if len(signal) < int(WAV2VEC_SAMPLE_RATE * 0.2):
        signal = np.pad(signal, (0, int(WAV2VEC_SAMPLE_RATE * 0.5) - len(signal)))
    return _embed(signal, processor, model, torch)
