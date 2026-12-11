"""
VocalSense - Dataset loader

Supports two dataset layouts, auto-detected per folder, and can combine
several dataset folders into one training set:

1. RAVDESS-style: Actor_01/ ... Actor_24/, each full of .wav files whose
   name encodes the emotion, e.g.:
       03-01-06-01-02-01-12.wav
       Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor

2. Custom / folder-per-emotion (used for your own recordings, and also how
   TESS/CREMA-D/SAVEE are commonly organized once downloaded):
       <dataset_dir>/happy/actor1_01.wav
       <dataset_dir>/sad/actor1_01.wav
       ...
   Any subfolder whose name matches one of config.ALL_EMOTIONS is read as
   that emotion's label, regardless of what's inside the filename.

Every source ends up in the same DataFrame shape (path, emotion, actor,
source, ...) so train.py can treat one dataset or several merged datasets
identically.
"""

import os
import glob
import pandas as pd

from . import config


def _looks_like_ravdess(dataset_path: str) -> bool:
    """RAVDESS-style: has Actor_* subfolders (or wav files directly using
    the 7-part dash-separated naming convention)."""
    entries = os.listdir(dataset_path)
    if any(name.lower().startswith("actor") for name in entries
           if os.path.isdir(os.path.join(dataset_path, name))):
        return True
    # Also handle a flat folder of RAVDESS-named files with no Actor_ subfolders
    wavs = glob.glob(os.path.join(dataset_path, "*.wav"))
    return any(len(os.path.basename(w).replace(".wav", "").split("-")) == 7 for w in wavs[:5])


def _build_ravdess_style(dataset_path: str, source_name: str) -> pd.DataFrame:
    wav_files = glob.glob(os.path.join(dataset_path, "**", "*.wav"), recursive=True)
    rows = []
    skipped = 0
    for path in wav_files:
        filename = os.path.basename(path)
        parts = filename.replace(".wav", "").split("-")
        if len(parts) != 7:
            skipped += 1
            continue
        _, _, emotion_code, intensity_code, statement, repetition, actor = parts
        emotion = config.EMOTION_MAP.get(emotion_code)
        if emotion is None:
            skipped += 1
            continue
        rows.append({
            "path": path,
            "emotion": emotion,
            "actor": f"{source_name}_{actor}",
            "intensity": "normal" if intensity_code == "01" else "strong",
            "source": source_name,
        })
    if skipped:
        print(f"[data_loader] ({source_name}) Skipped {skipped} file(s) with unrecognized naming.")
    return pd.DataFrame(rows)


def _build_folder_per_emotion(dataset_path: str, source_name: str) -> pd.DataFrame:
    """Walks the dataset recursively looking for any folder whose name is an
    emotion (matched via config.EMOTION_ALIASES, case-insensitive) and treats
    every .wav file directly inside it as belonging to that emotion.

    This handles any folder depth before the emotion folder, so it covers:
        data/custom/happy/actor1_01.wav                      (flat)
        IESC/Speaker-1/Happy/xyz.wav                          (speaker/emotion)
        Indian Speech Emotion Dataset/English/Happy/xyz.wav   (language/emotion)
    The folder just above the emotion folder (Speaker-1, English, ...) is
    used as the actor/group label, unless the filename itself has a clearer
    "name_01.wav" style prefix.
    """
    rows = []
    dataset_root_name = os.path.basename(os.path.normpath(dataset_path))

    for root, _dirs, files in os.walk(dataset_path):
        wav_files = [f for f in files if f.lower().endswith(".wav")]
        if not wav_files:
            continue

        folder_name = os.path.basename(root)
        emotion = config.EMOTION_ALIASES.get(folder_name.strip().lower())
        if emotion is None:
            continue  # this folder isn't emotion-named; its files (if any) are skipped

        parent_name = os.path.basename(os.path.dirname(root))
        group = parent_name if parent_name and parent_name != dataset_root_name else dataset_root_name

        for fname in wav_files:
            path = os.path.join(root, fname)
            base = os.path.splitext(fname)[0]
            actor = base.split("_")[0] if "_" in base else group
            rows.append({
                "path": path,
                "emotion": emotion,
                "actor": f"{source_name}_{actor}",
                "intensity": "normal",
                "source": source_name,
            })
    return pd.DataFrame(rows)


def build_dataframe(dataset_path: str = None, source_name: str = None) -> pd.DataFrame:
    """Scan a single dataset directory (auto-detecting its layout) and
    return a DataFrame with columns: path, emotion, actor, intensity, source.
    """
    dataset_path = dataset_path or config.RAVDESS_DIR
    source_name = source_name or os.path.basename(os.path.normpath(dataset_path))

    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(
            f"Dataset folder not found at '{dataset_path}'.\n"
            f"Download RAVDESS (Audio_Speech_Actors_01-24.zip) from "
            f"https://zenodo.org/record/1188976 and extract the Actor_* "
            f"folders into: {dataset_path}\n"
            f"(Or run with --demo to try the pipeline on synthetic data.)"
        )

    if _looks_like_ravdess(dataset_path):
        df = _build_ravdess_style(dataset_path, source_name)
    else:
        df = _build_folder_per_emotion(dataset_path, source_name)

    if df.empty:
        raise FileNotFoundError(
            f"No usable .wav files found under '{dataset_path}'. "
            f"Expected either Actor_* folders (RAVDESS-style) or emotion-named "
            f"subfolders like happy/, sad/, angry/ (custom-style)."
        )

    print(f"[data_loader] ({source_name}) Indexed {len(df)} clips across "
          f"{df['emotion'].nunique()} emotions from {df['actor'].nunique()} actor(s).")
    return df


def build_combined_dataframe(dataset_paths, source_names=None) -> pd.DataFrame:
    """Load and concatenate several dataset folders (e.g. RAVDESS + your own
    recordings + TESS) into one combined training set.

    dataset_paths: list of folder paths
    source_names: optional list of friendly names, same length as dataset_paths
    """
    if source_names is None:
        source_names = [None] * len(dataset_paths)

    frames = [build_dataframe(path, name) for path, name in zip(dataset_paths, source_names)]
    combined = pd.concat(frames, ignore_index=True)

    print(f"\n[data_loader] Combined dataset: {len(combined)} clips total, "
          f"{combined['emotion'].nunique()} emotions, from sources: "
          f"{', '.join(combined['source'].unique())}")
    print(combined.groupby(["source", "emotion"]).size().unstack(fill_value=0))
    return combined


if __name__ == "__main__":
    df = build_dataframe()
    print(df.head())
    print("\nClass distribution:")
    print(df["emotion"].value_counts())
