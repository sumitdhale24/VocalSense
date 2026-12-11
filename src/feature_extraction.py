"""
VocalSense - Feature extraction

Turns a raw speech waveform into the numerical representations used by the
classifiers, matching the methodology slide:

  Speech Input -> Audio Preprocessing -> Signal Framing -> Feature Extraction

Two representations are produced:
  * extract_feature_vector() -> a single fixed-length vector (MFCC mean/std +
    chroma + log-mel + spectral contrast + ZCR + RMS energy) for SVM / Random
    Forest / Decision Tree / MLP.
  * extract_mfcc_sequence() -> a time x n_mfcc MFCC sequence, padded/truncated
    to a fixed length, for the CNN.

IMPORTANT: both the file-based path (training) and the in-memory path (live
microphone) route through the same _preprocess_signal() and
_compute_feature_vector() functions below. Keeping this shared is what
prevents "trained on X, predicted on slightly-different X" bugs - if you
change the feature recipe, both paths update automatically.
"""

import numpy as np
import librosa

from . import config

TARGET_RMS = 0.05  # loudness every clip is normalized to before feature extraction


def normalize_loudness(signal: np.ndarray, target_rms: float = TARGET_RMS) -> np.ndarray:
    """Rescale a signal so its RMS (perceived loudness) matches target_rms.

    Without this, a clip recorded louder/quieter than training data (e.g. a
    different microphone, different mic gain, different distance from the
    mic) shifts the whole feature vector - the model was never shown that
    part of the space, so it falls back on whichever class the shift happens
    to land closest to. This is corrected for every clip, at both training
    and inference time, so absolute recording volume stops mattering.
    """
    current_rms = float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))
    if current_rms < 1e-6:  # effectively silent - leave as-is, avoid divide-by-zero
        return signal
    return (signal * (target_rms / current_rms)).astype(np.float32)


def _preprocess_signal(signal: np.ndarray, sr: int, trim: bool = True) -> np.ndarray:
    """Shared cleanup applied identically whether the signal came from a file
    or a live microphone: sanitize -> trim silence -> pre-emphasis ->
    normalize loudness -> pad/truncate to a fixed length.
    """
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    signal = np.clip(signal, -1.0, 1.0)

    if trim:
        trimmed, _ = librosa.effects.trim(signal, top_db=25)
        if len(trimmed) > 0:
            signal = trimmed

    # Pre-emphasis: boosts high frequencies relative to low ones. This is a
    # standard speech-processing step that reduces sensitivity to which
    # microphone recorded the clip (studio mic, phone recorder, laptop mic
    # all have different low-frequency responses) - directly relevant when
    # training data comes from several different recording setups but the
    # live demo uses yet another one.
    signal = librosa.effects.preemphasis(signal, coef=0.97)

    signal = normalize_loudness(signal)

    target_len = int(sr * config.CLIP_DURATION)
    if len(signal) < target_len:
        signal = np.pad(signal, (0, target_len - len(signal)))
    else:
        signal = signal[:target_len]
    return signal


def load_audio(file_path: str, duration: float = None, offset: float = None) -> np.ndarray:
    """Load a file from disk and run it through the shared preprocessing."""
    duration = duration if duration is not None else config.CLIP_DURATION
    offset = offset if offset is not None else config.CLIP_OFFSET

    signal, sr = librosa.load(file_path, sr=config.SAMPLE_RATE, duration=duration, offset=offset)
    return _preprocess_signal(signal, sr)


def _compute_feature_vector(signal: np.ndarray, sr: int) -> np.ndarray:
    """The actual acoustic feature recipe, run on an already-preprocessed signal.

    Combines MFCC (mean + std), Chroma STFT, log-scaled Mel-spectrogram,
    Spectral Contrast, Zero-Crossing Rate, and RMS energy.
    """
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=config.N_MFCC,
                                 n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)
    mfcc_feat = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])

    stft = np.abs(librosa.stft(signal, n_fft=config.N_FFT, hop_length=config.HOP_LENGTH))
    chroma = librosa.feature.chroma_stft(S=stft, sr=sr).mean(axis=1)

    # Log-scaled mel spectrogram (dB), NOT raw power - raw power is extremely
    # sensitive to recording loudness, which was causing predictions to
    # collapse toward whichever training emotion happens to be loudest.
    mel_power = librosa.feature.melspectrogram(y=signal, sr=sr, n_fft=config.N_FFT,
                                                hop_length=config.HOP_LENGTH)
    mel_db = librosa.power_to_db(mel_power + 1e-10).mean(axis=1)

    contrast = librosa.feature.spectral_contrast(S=stft, sr=sr).mean(axis=1)

    zcr = librosa.feature.zero_crossing_rate(signal).mean()
    rms = librosa.feature.rms(y=signal).mean()

    feature_vector = np.concatenate([
        mfcc_feat,   # 80
        chroma,      # 12
        mel_db,      # 128
        contrast,    # 7
        [zcr, rms],  # 2
    ])
    return feature_vector.astype(np.float32)


def extract_feature_vector(file_path: str) -> np.ndarray:
    """Extract the fixed-length acoustic feature vector for classical ML models
    from a .wav file on disk."""
    signal = load_audio(file_path)
    return _compute_feature_vector(signal, config.SAMPLE_RATE)


def extract_feature_vector_from_signal(signal: np.ndarray, sr: int = None) -> np.ndarray:
    """Same feature set as extract_feature_vector(), but for an in-memory
    waveform (used by the real-time microphone pipeline, which never touches disk).
    """
    sr = sr or config.SAMPLE_RATE
    signal = _preprocess_signal(signal, sr)
    return _compute_feature_vector(signal, sr)


def extract_mfcc_sequence(file_path: str) -> np.ndarray:
    """Extract a (MAX_FRAMES x N_MFCC) MFCC sequence for the CNN model."""
    signal = load_audio(file_path)
    mfcc = librosa.feature.mfcc(y=signal, sr=config.SAMPLE_RATE, n_mfcc=config.N_MFCC,
                                 n_fft=config.N_FFT, hop_length=config.HOP_LENGTH)
    mfcc = mfcc.T  # -> (time, n_mfcc)

    if mfcc.shape[0] < config.MAX_FRAMES:
        pad_width = config.MAX_FRAMES - mfcc.shape[0]
        mfcc = np.pad(mfcc, ((0, pad_width), (0, 0)))
    else:
        mfcc = mfcc[:config.MAX_FRAMES, :]
    return mfcc.astype(np.float32)


def extract_mfcc_sequence_from_signal(signal: np.ndarray, sr: int = None) -> np.ndarray:
    """Same as extract_mfcc_sequence(), but for an in-memory live-mic waveform."""
    sr = sr or config.SAMPLE_RATE
    signal = _preprocess_signal(signal, sr)
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=config.N_MFCC,
                                 n_fft=config.N_FFT, hop_length=config.HOP_LENGTH).T
    if mfcc.shape[0] < config.MAX_FRAMES:
        mfcc = np.pad(mfcc, ((0, config.MAX_FRAMES - mfcc.shape[0]), (0, 0)))
    else:
        mfcc = mfcc[:config.MAX_FRAMES, :]
    return mfcc.astype(np.float32)
