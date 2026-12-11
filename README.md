# VocalSense
### Real-Time Human Emotion Recognition using Machine Learning

A speech emotion recognition (SER) system that listens to live microphone
audio, extracts MFCC-based acoustic features, and classifies the speaker's
emotional state in real time using classical ML and deep learning models —
built to match the methodology, tools, and algorithms in the VocalSense
project report/PPT.

**Detects:** neutral, calm, happy, sad, angry, fearful, disgust, surprised

---

## How it works

```
Speech Input (mic) → Audio Preprocessing → Signal Framing → Feature Extraction (MFCC)
      → Emotion Classification (SVM / RF / DT / MLP / CNN) → Real-Time Display
```

This mirrors the Methodology section of the project report exactly.

## Project structure

```
VocalSense/
├── data/
│   ├── README.md              # dataset download & setup instructions
│   └── ravdess/                # (you add this) RAVDESS Actor_01..Actor_24
├── models/                     # trained model, scaler, label encoder (generated)
├── outputs/                    # confusion matrices, model comparison chart (generated)
├── src/
│   ├── config.py                # paths, emotion labels, audio/feature parameters
│   ├── data_loader.py           # indexes RAVDESS wav files -> labeled DataFrame
│   ├── feature_extraction.py    # MFCC + chroma + mel + contrast + ZCR + RMS
│   ├── train.py                 # trains & compares SVM, RF, DT, MLP, CNN
│   ├── predict_file.py          # predict emotion from a single .wav file
│   ├── realtime_predict.py      # live microphone emotion recognition (terminal)
│   └── gui_app.py               # simple desktop GUI for the live demo
├── utils/
│   └── plot_utils.py            # confusion matrix / comparison chart plotting
└── requirements.txt
```

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

TensorFlow (for the CNN) can be heavy to install — everything else in the
project works fine without it; `train.py` automatically skips the CNN if
TensorFlow isn't available.

## 2. Get the dataset

See [`data/README.md`](data/README.md). Short version: download RAVDESS,
extract the `Actor_*` folders into `data/ravdess/`.

Want to check your setup works first, with no download at all?

```bash
python -m src.train --demo
```

## 3. Train and compare models

```bash
python -m src.train --data_dir data/ravdess
```

This will:
1. Index every clip and parse its emotion from the filename (`data_loader.py`)
2. Extract a feature vector per clip (MFCC mean/std, chroma, mel spectrogram,
   spectral contrast, zero-crossing rate, RMS energy) and cache it so re-runs
   are instant (`feature_extraction.py`)
3. Train **SVM, Random Forest, Decision Tree, and MLP** (and a **1D-CNN** on
   raw MFCC sequences, if TensorFlow is installed)
4. Print an accuracy + classification report for each model
5. Save a confusion matrix per model and a comparison bar chart to `outputs/`
6. Save the **best-performing model** (plus its scaler & label encoder) to
   `models/` — this is what the real-time demo uses

Useful flags:
```bash
python -m src.train --data_dir data/ravdess --no_cnn        # skip the CNN (faster)
python -m src.train --data_dir data/ravdess --force_features # re-extract, ignore cache
```

## 4. Run real-time emotion recognition

Terminal version:
```bash
python -m src.realtime_predict
```

Desktop GUI version (big emoji + live confidence):
```bash
python -m src.gui_app
```

Both continuously record ~2.5s chunks from your microphone, skip silence,
and print/display the predicted emotion with a confidence score, refreshing
live — this is the "Real-Time Display" step from the methodology.

## 5. Predict a single audio file

```bash
python -m src.predict_file path/to/clip.wav
```

## Algorithms used

| Model | Role |
|---|---|
| **SVM** (RBF kernel) | Classifies emotions using optimal decision boundaries |
| **Random Forest** | Ensemble of decision trees for robust classification |
| **Decision Tree** | Simple, interpretable rule-based baseline |
| **MLP** | Learns nonlinear relationships in speech features |
| **CNN** (1D, optional) | Learns patterns directly from MFCC sequences |

`train.py` trains all of them and automatically keeps the best one — matching
the report's objective to "implement and evaluate machine-learning classifiers
... for emotion classification."

## Tools & libraries

Python · librosa (audio + MFCC) · scikit-learn (SVM/RF/DT/MLP) · TensorFlow/Keras
(CNN) · NumPy · Matplotlib · sounddevice (live microphone input) — the same
stack listed in the report's Tools and Platforms slide.

## Notes & known limitations (worth mentioning in your viva/report)

- Real-world background noise still degrades accuracy more than clean
  benchmark clips — the RMS-based silence gate helps but isn't full noise
  suppression or voice-activity detection.
- The model is trained on acted/scripted RAVDESS emotions; accuracy on
  spontaneous, natural speech (different accents, speaking styles) will be
  lower — exactly the "research gap" your literature survey slide calls out.
- CNN training needs meaningfully more data than the classical models to
  outperform them; on RAVDESS alone (1440 clips) SVM/Random Forest/MLP often
  match or beat it, which is worth reporting as a finding, not a bug.

## Extending this project

- Swap in **TESS**, **CREMA-D**, or **SAVEE** (or combine several) for more
  training data — only `data_loader.py`'s filename parsing needs to change.
- Add **data augmentation** (pitch shift, time stretch, noise injection) in
  `feature_extraction.py` to improve robustness — directly addresses the
  "Gaps in Research" slide.
- Try a **CNN-BiLSTM** or fine-tune a self-supervised model (wav2vec 2.0),
  as referenced in your literature survey, for a stronger deep-learning
  baseline.
