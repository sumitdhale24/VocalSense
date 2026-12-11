"""VocalSense - plotting helpers for training/evaluation reports."""

import os
import numpy as np
import matplotlib.pyplot as plt


def plot_confusion_matrix(cm, labels, title, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("True emotion")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                     ha="center", va="center",
                     color="white" if cm[i, j] > thresh else "black", fontsize=8)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot_utils] Saved confusion matrix -> {out_path}")


def plot_model_comparison(results: dict, out_path: str):
    """results: {"SVM": 0.81, "RandomForest": 0.78, ...}"""
    names = list(results.keys())
    scores = [results[n] * 100 for n in names]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(names, scores, color="#4A6FE3")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("VocalSense - Model Comparison")
    ax.set_ylim(0, 112)
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{score:.1f}%", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot_utils] Saved model comparison chart -> {out_path}")


def plot_waveform_and_mfcc(signal, sr, mfcc, out_path):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6))
    t = np.linspace(0, len(signal) / sr, num=len(signal))
    axes[0].plot(t, signal, linewidth=0.6, color="#4A6FE3")
    axes[0].set_title("Waveform")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude")

    im = axes[1].imshow(mfcc, aspect="auto", origin="lower", cmap="viridis")
    axes[1].set_title("MFCC")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("MFCC coefficient")
    fig.colorbar(im, ax=axes[1])

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[plot_utils] Saved waveform/MFCC plot -> {out_path}")
