"""
VocalSense - Central configuration
Real-Time Human Emotion Recognition using Machine Learning

All paths, constants, and hyperparameters used across the project live here
so every script (training, evaluation, real-time inference) stays in sync.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAVDESS_DIR = os.path.join(DATA_DIR, "ravdess")          # place Actor_01..Actor_24 folders here
FEATURES_CACHE = os.path.join(DATA_DIR, "features_cache.npz")
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")           # confusion matrices, plots, reports

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# RAVDESS label mapping
# Filename convention: Modality-Vocal-Emotion-Intensity-Statement-Repetition-Actor.wav
# e.g. 03-01-06-01-02-01-12.wav -> emotion code "06" = fearful
# ---------------------------------------------------------------------------
EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

# Maps the many folder/label spellings other datasets use onto VocalSense's
# 8 canonical emotion names. Lowercased before lookup. Used by the
# folder-per-emotion loader (custom recordings, IESC, multilingual Indian
# dataset, TESS, CREMA-D, etc.) so any of these spellings are recognized
# regardless of dataset.
EMOTION_ALIASES = {
    "neutral": "neutral",
    "calm": "calm",
    "happy": "happy", "happiness": "happy", "joy": "happy",
    "sad": "sad", "sadness": "sad",
    "angry": "angry", "anger": "angry",
    "fear": "fearful", "fearful": "fearful", "afraid": "fearful", "fearfulness": "fearful",
    "disgust": "disgust", "disgusted": "disgust",
    "surprise": "surprised", "surprised": "surprised", "surprise ": "surprised",
}

# Emotions used for the live demo display (emoji + color), kept in a fixed order
EMOTION_DISPLAY = {
    "neutral":   {"emoji": "😐", "color": "#9E9E9E"},
    "calm":      {"emoji": "🙂", "color": "#4FC3F7"},
    "happy":     {"emoji": "😄", "color": "#FFC107"},
    "sad":       {"emoji": "😢", "color": "#5C6BC0"},
    "angry":     {"emoji": "😠", "color": "#E53935"},
    "fearful":   {"emoji": "😨", "color": "#8E24AA"},
    "disgust":   {"emoji": "🤢", "color": "#558B2F"},
    "surprised": {"emoji": "😲", "color": "#FB8C00"},
}

ALL_EMOTIONS = list(EMOTION_MAP.values())

# ---------------------------------------------------------------------------
# Audio / feature-extraction parameters
# ---------------------------------------------------------------------------
SAMPLE_RATE = 22050
CLIP_DURATION = 3.0        # seconds of audio analyzed per sample/prediction
CLIP_OFFSET = 0.0          # no fixed skip - silence trimming (top_db) handles this per-clip,
                           # regardless of whether the source is RAVDESS, IESC, or your own recordings
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512

# Fixed number of time frames MFCC sequences are padded/truncated to (for the CNN)
MAX_FRAMES = 130

# ---------------------------------------------------------------------------
# Training parameters
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2

# ---------------------------------------------------------------------------
# Real-time inference parameters
# ---------------------------------------------------------------------------
# Deliberately equal to CLIP_DURATION: recording a shorter live chunk and
# padding it out to match training length would give every live prediction
# artificial silence padding that most training clips never had - a
# systematic train/live mismatch. Keeping these equal removes that gap.
LISTEN_CHUNK_SECONDS = CLIP_DURATION
SILENCE_RMS_THRESHOLD = 0.01  # chunks quieter than this are treated as silence
