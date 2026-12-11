"""
VocalSense - Wav2Vec2 setup smoke test

Run this FIRST, before the full training run, to confirm PyTorch,
Transformers, and the pretrained model all work correctly on your machine.
It downloads the model and processes exactly ONE audio file - if this
works, the full run will work too (just much slower, since it processes
thousands of files).

Usage:
    python -m src.test_wav2vec_setup path\\to\\any\\sample.wav
"""

import sys
import time
from . import wav2vec_features as w2v


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m src.test_wav2vec_setup path\\to\\any.wav")
        sys.exit(1)

    file_path = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) > 2 else "facebook/wav2vec2-base"

    print(f"Testing Wav2Vec2 setup with model: {model_name}")
    print(f"Sample file: {file_path}\n")

    t0 = time.time()
    try:
        processor, model, torch = w2v.load_wav2vec_model(model_name)
    except ImportError as e:
        print(f"\nSETUP FAILED (missing packages):\n{e}")
        sys.exit(1)
    except Exception as e:
        print(f"\nSETUP FAILED (couldn't download/load model - check your internet connection):\n{e}")
        sys.exit(1)
    load_time = time.time() - t0

    t0 = time.time()
    try:
        embedding = w2v.extract_wav2vec_embedding(file_path, processor, model, torch)
    except Exception as e:
        print(f"\nEMBEDDING EXTRACTION FAILED:\n{e}")
        sys.exit(1)
    embed_time = time.time() - t0

    print(f"SUCCESS!")
    print(f"  Model load time:        {load_time:.1f}s (one-time cost, cached after this)")
    print(f"  One-clip embed time:    {embed_time:.2f}s")
    print(f"  Embedding shape:        {embedding.shape}")
    print(f"\nEstimated time for N clips: ~{embed_time:.2f}s x N")
    print(f"  e.g. 4500 clips ~= {embed_time * 4500 / 60:.0f} minutes")
    print("\nIf that estimate is too slow for your deadline, use --max_per_class "
          "when running train_wav2vec.py to cap how many clips per emotion get used.")


if __name__ == "__main__":
    main()
