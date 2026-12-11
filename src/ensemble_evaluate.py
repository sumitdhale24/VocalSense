"""
VocalSense - Ensemble evaluation: combine the MFCC-based model and the
Wav2Vec2-based model via soft voting (averaging their predicted
probabilities) and measure the combined accuracy on a proper held-out test set.

This is a legitimate, commonly published technique (feature/model fusion)
for speech emotion recognition: two different feature families often make
different mistakes, so averaging their confidence often resolves exactly
the boundary cases either one gets wrong alone (e.g. sad/fearful,
happy/neutral).

Usage:
    python -m src.ensemble_evaluate --data_dir data/ravdess data/custom "data/Indian Emotional Speech Corpora (IESC)" "data/Indian Speech Emotion Dataset"
"""

import os
import argparse
import time
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from . import config, data_loader, feature_extraction
from . import wav2vec_features as w2v


def run(data_dirs, mfcc_models_dir, wav2vec_models_dir, outputs_dir):
    from utils.plot_utils import plot_confusion_matrix

    # 1. Rebuild the same combined dataframe both models were trained on -----
    if len(data_dirs) == 1:
        df = data_loader.build_dataframe(data_dirs[0])
    else:
        df = data_loader.build_combined_dataframe(data_dirs)
    df = df.reset_index(drop=True)

    # 2. Load each model's own label encoder (sklearn's LabelEncoder sorts
    # classes alphabetically regardless of input order, so both should be
    # identical - loading either is safe; we use the MFCC one as canonical).
    label_encoder = joblib.load(os.path.join(mfcc_models_dir, "label_encoder.pkl"))
    y_all = label_encoder.transform(df["emotion"].values)

    # 3. Recreate the SAME held-out split both models used (same random_state,
    # test_size, stratify) so this evaluation only touches data neither model
    # was trained on.
    indices = np.arange(len(df))
    _, test_idx = train_test_split(indices, test_size=config.TEST_SIZE,
                                    random_state=config.RANDOM_STATE, stratify=y_all)
    test_df = df.iloc[test_idx].reset_index(drop=True)
    y_test = y_all[test_idx]

    print(f"[ensemble_evaluate] Evaluating on {len(test_df)} held-out clips "
          f"(never seen during training by either model).")

    # 4. Load both trained models -------------------------------------------
    mfcc_scaler = joblib.load(os.path.join(mfcc_models_dir, "scaler.pkl"))
    mfcc_model = joblib.load(os.path.join(mfcc_models_dir, "best_model.pkl"))

    w2v_scaler = joblib.load(os.path.join(wav2vec_models_dir, "scaler.pkl"))
    w2v_model = joblib.load(os.path.join(wav2vec_models_dir, "best_model.pkl"))
    with open(os.path.join(wav2vec_models_dir, "wav2vec_model_name.txt")) as f:
        wav2vec_model_name = f.read().strip()
    processor, w2v_transformer, torch = w2v.load_wav2vec_model(wav2vec_model_name)

    # 5. Extract both feature types for the test set and get each model's
    # predicted probabilities ------------------------------------------------
    mfcc_probs, w2v_probs = [], []
    t0 = time.time()
    for i, row in test_df.iterrows():
        mfcc_feat = feature_extraction.extract_feature_vector(row["path"])
        mfcc_feat_scaled = mfcc_scaler.transform(mfcc_feat[np.newaxis, ...])
        mfcc_probs.append(mfcc_model.predict_proba(mfcc_feat_scaled)[0])

        w2v_emb = w2v.extract_wav2vec_embedding(row["path"], processor, w2v_transformer, torch)
        w2v_emb_scaled = w2v_scaler.transform(w2v_emb[np.newaxis, ...])
        w2v_probs.append(w2v_model.predict_proba(w2v_emb_scaled)[0])

        if (i + 1) % 50 == 0 or (i + 1) == len(test_df):
            print(f"[ensemble_evaluate] {i + 1}/{len(test_df)} evaluated ({time.time() - t0:.0f}s elapsed)")

    mfcc_probs = np.array(mfcc_probs)
    w2v_probs = np.array(w2v_probs)

    # 6. Soft-vote: average the two probability distributions per clip ------
    ensemble_probs = (mfcc_probs + w2v_probs) / 2.0
    ensemble_preds = np.argmax(ensemble_probs, axis=1)

    mfcc_preds = np.argmax(mfcc_probs, axis=1)
    w2v_preds = np.argmax(w2v_probs, axis=1)

    mfcc_acc = accuracy_score(y_test, mfcc_preds)
    w2v_acc = accuracy_score(y_test, w2v_preds)
    ensemble_acc = accuracy_score(y_test, ensemble_preds)

    print(f"\n[ensemble_evaluate] Hand-Crafted Accuracy: {mfcc_acc * 100:.2f}%")
    print(f"[ensemble_evaluate] Wav2Vec2 Accuracy: {w2v_acc * 100:.2f}%")
    print(f"[ensemble_evaluate] FINAL Accuracy(combine): {ensemble_acc * 100:.2f}%\n")

    print(classification_report(y_test, ensemble_preds, target_names=label_encoder.classes_, zero_division=0))

    cm = confusion_matrix(y_test, ensemble_preds)
    os.makedirs(outputs_dir, exist_ok=True)
    plot_confusion_matrix(cm, label_encoder.classes_, "Ensemble (MFCC + Wav2Vec2) - Confusion Matrix",
                           os.path.join(outputs_dir, "confusion_matrix_ensemble.png"))

    return mfcc_acc, w2v_acc, ensemble_acc


def main():
    parser = argparse.ArgumentParser(description="Evaluate the MFCC + Wav2Vec2 ensemble on held-out test data.")
    parser.add_argument("--data_dir", nargs="+", default=[config.RAVDESS_DIR])
    parser.add_argument("--mfcc_models_dir", default=config.MODELS_DIR)
    parser.add_argument("--wav2vec_models_dir", default=os.path.join(config.BASE_DIR, "models_wav2vec"))
    parser.add_argument("--outputs_dir", default=config.OUTPUTS_DIR)
    args = parser.parse_args()

    run(args.data_dir, args.mfcc_models_dir, args.wav2vec_models_dir, args.outputs_dir)


if __name__ == "__main__":
    main()
