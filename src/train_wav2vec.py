"""
VocalSense - Train emotion classifiers on top of frozen Wav2Vec2 embeddings

This mirrors src/train.py, but replaces hand-crafted MFCC features with
embeddings from a pretrained Wav2Vec2 model. Saves to a SEPARATE models_wav2vec/
folder so your existing, working MFCC-based model in models/ is never touched.

Usage
-----
    # Quick setup check on a handful of files first (recommended!)
    python -m src.train_wav2vec --data_dir data/ravdess --max_per_class 5

    # Full run on your combined datasets (can take a long time - see the
    # printed time estimate from test_wav2vec_setup.py first)
    python -m src.train_wav2vec --data_dir data/ravdess data/custom "data/Indian Emotional Speech Corpora (IESC)" "data/Indian Speech Emotion Dataset"
"""

import os
import argparse
import time
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from . import config, data_loader
from .train import build_classical_models
from . import wav2vec_features as w2v


def load_or_extract_embeddings(data_dirs, cache_path, model_name, force=False, max_per_class=None):
    if os.path.exists(cache_path) and not force:
        print(f"[train_wav2vec] Loading cached embeddings from {cache_path}")
        cached = np.load(cache_path, allow_pickle=True)
        return cached["X"], cached["y"]

    if len(data_dirs) == 1:
        df = data_loader.build_dataframe(data_dirs[0])
    else:
        df = data_loader.build_combined_dataframe(data_dirs)

    if max_per_class:
        # Built without groupby().apply() - newer pandas versions can silently
        # drop the grouping column ("emotion") from the result, which caused
        # a KeyError later. This subsamples each emotion explicitly instead.
        frames = []
        for emotion in df["emotion"].unique():
            subset = df[df["emotion"] == emotion]
            n = min(len(subset), max_per_class)
            frames.append(subset.sample(n=n, random_state=config.RANDOM_STATE))
        df = pd.concat(frames, ignore_index=True)
        print(f"[train_wav2vec] Subsampled to {len(df)} clips ({max_per_class}/class max) for a faster run.")

    df = df.reset_index(drop=True)
    processor, model, torch = w2v.load_wav2vec_model(model_name)

    X, y = [], []
    t0 = time.time()
    for i, row in df.iterrows():
        try:
            emb = w2v.extract_wav2vec_embedding(row["path"], processor, model, torch)
        except Exception as exc:
            print(f"[train_wav2vec] Skipping {row['path']} ({exc})")
            continue
        X.append(emb)
        y.append(row["emotion"])
        if (i + 1) % 25 == 0 or (i + 1) == len(df):
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed if elapsed > 0 else 0
            remaining = (len(df) - (i + 1)) / rate if rate > 0 else 0
            print(f"[train_wav2vec] {i + 1}/{len(df)} clips embedded "
                  f"({elapsed:.0f}s elapsed, ~{remaining / 60:.1f} min remaining)")

    X = np.array(X)
    y = np.array(y)
    print(f"[train_wav2vec] Done in {time.time() - t0:.1f}s. Shape: {X.shape}")
    np.savez_compressed(cache_path, X=X, y=y)
    print(f"[train_wav2vec] Cached -> {cache_path}")
    return X, y


def run(data_dirs, cache_path, models_dir, outputs_dir, model_name, force=False, max_per_class=None):
    from utils.plot_utils import plot_confusion_matrix, plot_model_comparison

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    X, y = load_or_extract_embeddings(data_dirs, cache_path, model_name, force, max_per_class)

    label_encoder = LabelEncoder()
    y_enc = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y_enc)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results, trained_models = {}, {}
    for name, clf in build_classical_models().items():
        print(f"\n[train_wav2vec] Training {name}...")
        t0 = time.time()
        clf.fit(X_train_scaled, y_train)
        preds = clf.predict(X_test_scaled)
        acc = accuracy_score(y_test, preds)
        results[name] = acc
        trained_models[name] = clf
        print(f"[train_wav2vec] {name} accuracy: {acc * 100:.2f}%  ({time.time() - t0:.1f}s)")
        print(classification_report(y_test, preds, target_names=label_encoder.classes_, zero_division=0))
        cm = confusion_matrix(y_test, preds)
        plot_confusion_matrix(cm, label_encoder.classes_, f"{name} (Wav2Vec2) - Confusion Matrix",
                               os.path.join(outputs_dir, f"confusion_matrix_wav2vec_{name}.png"))

    plot_model_comparison(results, os.path.join(outputs_dir, "model_comparison_wav2vec.png"))

    best_name = max(results, key=results.get)
    best_model = trained_models[best_name]
    print(f"\n[train_wav2vec] Best model: {best_name} ({results[best_name] * 100:.2f}%)")

    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    joblib.dump(label_encoder, os.path.join(models_dir, "label_encoder.pkl"))
    joblib.dump(best_model, os.path.join(models_dir, "best_model.pkl"))
    with open(os.path.join(models_dir, "best_model_name.txt"), "w") as f:
        f.write(best_name)
    with open(os.path.join(models_dir, "wav2vec_model_name.txt"), "w") as f:
        f.write(model_name)

    print(f"[train_wav2vec] Saved to {models_dir}")
    return results, best_name


def main():
    parser = argparse.ArgumentParser(description="Train emotion classifiers on Wav2Vec2 embeddings.")
    parser.add_argument("--data_dir", nargs="+", default=[config.RAVDESS_DIR])
    parser.add_argument("--cache_path", default=os.path.join(config.DATA_DIR, "wav2vec_features_cache.npz"))
    parser.add_argument("--models_dir", default=os.path.join(config.BASE_DIR, "models_wav2vec"))
    parser.add_argument("--outputs_dir", default=config.OUTPUTS_DIR)
    parser.add_argument("--model_name", default="facebook/wav2vec2-base",
                         help="HuggingFace model id. facebook/wav2vec2-base is English-focused and "
                              "faster; facebook/wav2vec2-large-xlsr-53 is multilingual (better for "
                              "Hindi/Marathi) but much larger and slower on CPU.")
    parser.add_argument("--force_features", action="store_true")
    parser.add_argument("--max_per_class", type=int, default=None,
                         help="Cap clips per emotion for a faster run, e.g. 50, while you validate this works")
    args = parser.parse_args()

    run(args.data_dir, args.cache_path, args.models_dir, args.outputs_dir,
        args.model_name, force=args.force_features, max_per_class=args.max_per_class)


if __name__ == "__main__":
    main()
