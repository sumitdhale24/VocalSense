"""
VocalSense - Record your own emotion dataset

An interactive helper so your actors can record clips straight into the
correct folder/filename structure, with no manual renaming needed.

Saves clips into:
    data/custom/<emotion>/<actor>_<take_number>.wav

which src/data_loader.py already knows how to read (folder-per-emotion
layout) and train.py can combine with RAVDESS via:
    python -m src.train --data_dir data/ravdess data/custom

Usage:
    python -m src.record_dataset --actor actor1
    python -m src.record_dataset --actor actor2 --seconds 4
"""

import os
import sys
import argparse
import glob

from . import config

SUGGESTED_SENTENCES = [
    "I will be there tomorrow.",
    "This is what happened yesterday.",
    "Can you come here for a moment?",
]


def next_take_number(emotion_dir: str, actor: str) -> int:
    existing = glob.glob(os.path.join(emotion_dir, f"{actor}_*.wav"))
    if not existing:
        return 1
    nums = []
    for path in existing:
        base = os.path.basename(path).replace(".wav", "")
        try:
            nums.append(int(base.split("_")[-1]))
        except ValueError:
            continue
    return max(nums, default=0) + 1


def record_clip(seconds: float, sr: int):
    import sounddevice as sd
    print("   Recording...", end="", flush=True)
    audio = sd.rec(int(seconds * sr), samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    print(" done.")
    return audio.flatten()


def run(actor: str, dataset_dir: str, seconds: float, takes_per_emotion: int):
    try:
        import sounddevice as sd  # noqa: F401
        import soundfile as sf
    except ImportError:
        print("This script needs `sounddevice` and `soundfile`. "
              "Install with: pip install sounddevice soundfile")
        sys.exit(1)

    sr = config.SAMPLE_RATE
    os.makedirs(dataset_dir, exist_ok=True)

    print(f"\nRecording session for actor: {actor}")
    print(f"Emotions to record: {', '.join(config.ALL_EMOTIONS)}")
    print(f"Suggested sentences (say each one in every emotion):")
    for s in SUGGESTED_SENTENCES:
        print(f"   - {s}")
    print(f"\nEach take is {seconds}s. Press Enter right before you start speaking.\n")

    for emotion in config.ALL_EMOTIONS:
        emotion_dir = os.path.join(dataset_dir, emotion)
        os.makedirs(emotion_dir, exist_ok=True)

        print(f"\n=== Emotion: {emotion.upper()} ===")
        display = config.EMOTION_DISPLAY.get(emotion, {})
        if display:
            print(f"({display.get('emoji', '')}  try to genuinely feel/act this emotion)")

        take = next_take_number(emotion_dir, actor)
        target_take = take + takes_per_emotion - 1

        while take <= target_take:
            cmd = input(f"  Take {take} - press Enter to record ('s' to skip emotion, "
                        f"'r' to redo last take): ").strip().lower()
            if cmd == "s":
                break
            if cmd == "r":
                take = max(1, take - 1)
                continue

            signal = record_clip(seconds, sr)
            out_path = os.path.join(emotion_dir, f"{actor}_{take:02d}.wav")
            sf.write(out_path, signal, sr)
            print(f"   Saved -> {out_path}")
            take += 1

    print(f"\nDone! Recordings saved under: {dataset_dir}")
    print("Next: train on the combined dataset with:")
    print(f"   python -m src.train --data_dir {config.RAVDESS_DIR} {dataset_dir}")


def main():
    parser = argparse.ArgumentParser(description="Record a custom emotion speech dataset.")
    parser.add_argument("--actor", required=True, help="Actor name/id, e.g. actor1")
    parser.add_argument("--dataset_dir", default=os.path.join(config.DATA_DIR, "custom"))
    parser.add_argument("--seconds", type=float, default=4.0, help="Seconds per take")
    parser.add_argument("--takes", type=int, default=10, help="Takes to record per emotion")
    args = parser.parse_args()

    run(args.actor, args.dataset_dir, args.seconds, args.takes)


if __name__ == "__main__":
    main()
