"""
VocalSense - Model training and comparison

Trains all classifiers from the project's Algorithms slide - SVM, Random
Forest, Decision Tree, MLP, and (if TensorFlow is available) a 1D-CNN - on
MFCC-based acoustic features, compares their accuracy, and saves the best
model plus the StandardScaler and LabelEncoder needed to reuse it later.

Usage
-----
    # Real training on RAVDESS (place dataset in data/ravdess first)
    python -m src.train --data_dir data/ravdess

    # Combine RAVDESS with your own recordings (or any other dataset folder)
    python -m src.train --data_dir data/ravdess data/custom

    # Quick pipeline check without any dataset / librosa, using synthetic
    # features - useful to confirm your environment works end-to-end
    python -m src.train --demo
"""

import os
import argparse
import time
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from . import config

try:
    from . import data_loader, feature_extraction
    _AUDIO_LIBS_OK = True
except ImportError as e:
    _AUDIO_LIBS_OK = False
    _IMPORT_ERROR = e


# ---------------------------------------------------------------------------
# Feature preparation
# ---------------------------------------------------------------------------

def load_or_extract_features(data_dirs, cache_path: str, force: bool = False):
    """Extract a feature vector per audio clip (with on-disk caching).
    data_dirs may be a single path (str) or a list of paths to combine.
    """
    if isinstance(data_dirs, str):
        data_dirs = [data_dirs]

    if os.path.exists(cache_path) and not force:
        print(f"[train] Loading cached features from {cache_path}")
        cached = np.load(cache_path, allow_pickle=True)
        return cached["X"], cached["y"]

    if not _AUDIO_LIBS_OK:
        raise ImportError(
            "librosa is required to extract features from audio. "
            f"Import failed with: {_IMPORT_ERROR}\n"
            "Install it with: pip install librosa soundfile"
        )

    if len(data_dirs) == 1:
        df = data_loader.build_dataframe(data_dirs[0])
    else:
        df = data_loader.build_combined_dataframe(data_dirs)

    X, y = [], []
    t0 = time.time()
    for i, row in df.iterrows():
        try:
            feat = feature_extraction.extract_feature_vector(row["path"])
        except Exception as exc:
            print(f"[train] Skipping {row['path']} ({exc})")
            continue
        X.append(feat)
        y.append(row["emotion"])
        if (i + 1) % 50 == 0:
            print(f"[train] Extracted features for {i + 1}/{len(df)} clips...")

    X = np.array(X)
    y = np.array(y)
    print(f"[train] Feature extraction finished in {time.time() - t0:.1f}s. Shape: {X.shape}")

    np.savez_compressed(cache_path, X=X, y=y)
    print(f"[train] Cached features -> {cache_path}")
    return X, y


def generate_demo_features(n_per_class: int = 60, n_features: int = 230, seed: int = 42):
    """Generate synthetic-but-separable features so the training pipeline can
    be verified without a dataset, librosa, or audio hardware.
    """
    rng = np.random.RandomState(seed)
    X, y = [], []
    for idx, emotion in enumerate(config.ALL_EMOTIONS):
        center = rng.normal(loc=idx * 2.0, scale=1.0, size=n_features)
        samples = center + rng.normal(scale=3.0, size=(n_per_class, n_features))
        X.append(samples)
        y.extend([emotion] * n_per_class)
    X = np.vstack(X)
    y = np.array(y)
    print(f"[train] Generated synthetic demo dataset: {X.shape[0]} samples, {X.shape[1]} features, "
          f"{len(set(y))} classes.")
    return X, y


# ---------------------------------------------------------------------------
# Model zoo
# ---------------------------------------------------------------------------

def build_classical_models():
    return {
        "SVM": SVC(kernel="rbf", C=10, gamma="scale", probability=True,
                    random_state=config.RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=300, max_depth=None,
                                                random_state=config.RANDOM_STATE, n_jobs=-1),
        "DecisionTree": DecisionTreeClassifier(max_depth=20, random_state=config.RANDOM_STATE),
        "MLP": MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu",
                              max_iter=500, early_stopping=True,
                              random_state=config.RANDOM_STATE),
    }


def train_cnn(X_train_seq, y_train_enc, X_test_seq, y_test_enc, n_classes):
    """Optional 1D-CNN over MFCC sequences. Requires TensorFlow; skipped otherwise."""
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models
    except ImportError:
        print("[train] TensorFlow not installed - skipping CNN (pip install tensorflow to enable it).")
        return None, None

    model = models.Sequential([
        layers.Input(shape=X_train_seq.shape[1:]),
        layers.Conv1D(64, 5, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Conv1D(128, 5, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Conv1D(128, 3, activation="relu", padding="same"),
        layers.GlobalAveragePooling1D(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(n_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    early_stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8,
                                                    restore_best_weights=True)
    model.fit(X_train_seq, y_train_enc, validation_split=0.15, epochs=60, batch_size=32,
              callbacks=[early_stop], verbose=2)

    test_loss, test_acc = model.evaluate(X_test_seq, y_test_enc, verbose=0)
    return model, test_acc


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run(data_dir, cache_path: str, models_dir: str, outputs_dir: str,
        include_cnn: bool = True, force_features: bool = False, demo: bool = False):
    from utils.plot_utils import plot_confusion_matrix, plot_model_comparison

    data_dirs = [data_dir] if isinstance(data_dir, str) else list(data_dir)

    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)

    # 1. Features -----------------------------------------------------------
    if demo:
        X, y = generate_demo_features()
    else:
        X, y = load_or_extract_features(data_dirs, cache_path, force=force_features)

    label_encoder = LabelEncoder()
    y_enc = label_encoder.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE, stratify=y_enc)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 2. Classical models -----------------------------------------------------
    results = {}
    trained_models = {}

    for name, model in build_classical_models().items():
        print(f"\n[train] Training {name}...")
        t0 = time.time()
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        acc = accuracy_score(y_test, preds)
        results[name] = acc
        trained_models[name] = model
        print(f"[train] {name} accuracy: {acc * 100:.2f}%  ({time.time() - t0:.1f}s)")
        print(classification_report(y_test, preds, target_names=label_encoder.classes_, zero_division=0))

        cm = confusion_matrix(y_test, preds)
        plot_confusion_matrix(cm, label_encoder.classes_, f"{name} - Confusion Matrix",
                               os.path.join(outputs_dir, f"confusion_matrix_{name}.png"))

    # 3. CNN (optional, needs sequence-shaped features -> only for real audio data) --
    if include_cnn and not demo and _AUDIO_LIBS_OK:
        print("\n[train] Preparing MFCC sequences for CNN...")
        if len(data_dirs) == 1:
            df = data_loader.build_dataframe(data_dirs[0])
        else:
            df = data_loader.build_combined_dataframe(data_dirs)
        X_seq = np.array([feature_extraction.extract_mfcc_sequence(p) for p in df["path"]])
        y_seq_enc = label_encoder.transform(df["emotion"].values)

        Xs_train, Xs_test, ys_train, ys_test = train_test_split(
            X_seq, y_seq_enc, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE,
            stratify=y_seq_enc)

        cnn_model, cnn_acc = train_cnn(Xs_train, ys_train, Xs_test, ys_test,
                                        n_classes=len(label_encoder.classes_))
        if cnn_model is not None:
            results["CNN"] = cnn_acc
            trained_models["CNN"] = cnn_model
            print(f"[train] CNN accuracy: {cnn_acc * 100:.2f}%")

    # 4. Compare & save best --------------------------------------------------
    plot_model_comparison(results, os.path.join(outputs_dir, "model_comparison.png"))

    best_name = max(results, key=results.get)
    best_model = trained_models[best_name]
    print(f"\n[train] Best model: {best_name} ({results[best_name] * 100:.2f}% accuracy)")

    joblib.dump(scaler, os.path.join(models_dir, "scaler.pkl"))
    joblib.dump(label_encoder, os.path.join(models_dir, "label_encoder.pkl"))
    with open(os.path.join(models_dir, "best_model_name.txt"), "w") as f:
        f.write(best_name)

    if best_name == "CNN":
        best_model.save(os.path.join(models_dir, "best_model_cnn.keras"))
    else:
        joblib.dump(best_model, os.path.join(models_dir, "best_model.pkl"))

    # Also save every classical model, in case you want to compare/swap later
    for name, model in trained_models.items():
        if name != "CNN":
            joblib.dump(model, os.path.join(models_dir, f"model_{name}.pkl"))

    print(f"\n[train] Saved best model + scaler + label encoder to: {models_dir}")
    print(f"[train] Confusion matrices + comparison chart saved to: {outputs_dir}")
    return results, best_name


def main():
    parser = argparse.ArgumentParser(description="Train VocalSense emotion recognition models.")
    parser.add_argument("--data_dir", nargs="+", default=[config.RAVDESS_DIR],
                         help="One or more dataset folders to train on. "
                              "Pass several to combine them, e.g. "
                              "--data_dir data/ravdess data/custom")
    parser.add_argument("--cache_path", default=config.FEATURES_CACHE)
    parser.add_argument("--models_dir", default=config.MODELS_DIR)
    parser.add_argument("--outputs_dir", default=config.OUTPUTS_DIR)
    parser.add_argument("--no_cnn", action="store_true", help="Skip CNN training")
    parser.add_argument("--force_features", action="store_true", help="Re-extract features, ignore cache")
    parser.add_argument("--demo", action="store_true",
                         help="Run the full pipeline on synthetic data (no dataset/librosa needed)")
    args = parser.parse_args()

    run(args.data_dir, args.cache_path, args.models_dir, args.outputs_dir,
        include_cnn=not args.no_cnn, force_features=args.force_features, demo=args.demo)


if __name__ == "__main__":
    main()
