# Dataset setup - RAVDESS

VocalSense is built around the **RAVDESS** dataset (Ryerson Audio-Visual
Database of Emotional Speech and Song), which is what most of the reviewed
papers in the project's literature survey also use, and it matches exactly
the 8 emotions listed in your Objectives slide: neutral, calm, happy, sad,
angry, fearful, disgust, surprised.

## 1. Download

1. Go to: https://zenodo.org/record/1188976
2. Download **`Audio_Speech_Actors_01-24.zip`** (~215 MB, speech-only; there's
   also a Song version you can add later if you want more data).
3. Extract it.

## 2. Place it here

Extract so you end up with this structure:

```
data/
└── ravdess/
    ├── Actor_01/
    │   ├── 03-01-01-01-01-01-01.wav
    │   ├── 03-01-02-01-01-01-01.wav
    │   └── ...
    ├── Actor_02/
    ├── ...
    └── Actor_24/
```

That's it — `src/data_loader.py` walks this folder automatically and reads
the emotion straight out of each filename.

## 3. No dataset yet? Try the demo mode first

You can sanity-check the entire pipeline (training, comparison, saving
models) without downloading anything:

```bash
python -m src.train --demo
```

This trains on synthetic-but-separable features so you can confirm your
Python environment is set up correctly before committing to the real
~1440-clip download and feature-extraction step (which takes a few minutes).

## Using a different / additional dataset

If you'd rather use **TESS**, **CREMA-D**, **SAVEE**, or your own recordings,
just point `--data_dir` at your folder and adjust `src/data_loader.py`'s
`build_dataframe()` to parse that dataset's filename/label convention — every
other script (feature extraction, training, real-time prediction) only
depends on getting a `(path, emotion)` pair per clip, so nothing else needs
to change.
