"""
VocalSense - Desktop GUI for real-time emotion recognition (Wav2Vec2-based).

Same UI as src/gui_app.py, wired to the Wav2Vec2 model instead of MFCC.

Usage:
    python -m src.gui_app_wav2vec
"""

import sys
import threading
import queue
import tkinter as tk

from . import config
from .predict_file_wav2vec import load_trained_wav2vec_model
from .realtime_predict_wav2vec import rms_energy, classify_chunk, record_chunk


class VocalSenseWav2VecApp:
    def __init__(self, root):
        self.root = root
        self.root.title("VocalSense - Real-Time Emotion Recognition")
        self.root.geometry("420x420")
        self.root.configure(bg="#1B1F27")

        self.listening = False
        self._thread = None
        self.result_queue = queue.Queue()
        self.model = self.scaler = self.label_encoder = None
        self.processor = self.w2v_model = self.torch = None

        tk.Label(root, text="VocalSense", font=("Helvetica", 22, "bold"),
                 fg="white", bg="#1B1F27").pack(pady=(24, 0))
        tk.Label(root, text="Real-Time Emotion Recognition", font=("Helvetica", 11),
                 fg="#AAB0BC", bg="#1B1F27").pack(pady=(0, 20))

        self.emoji_label = tk.Label(root, text="\U0001F399\uFE0F", font=("Helvetica", 72), bg="#1B1F27")
        self.emoji_label.pack(pady=10)

        self.emotion_label = tk.Label(root, text="Press Start and speak", font=("Helvetica", 18, "bold"),
                                       fg="white", bg="#1B1F27")
        self.emotion_label.pack()

        self.confidence_label = tk.Label(root, text="", font=("Helvetica", 12),
                                          fg="#AAB0BC", bg="#1B1F27")
        self.confidence_label.pack(pady=(4, 20))

        self.toggle_btn = tk.Button(root, text="Start Listening", font=("Helvetica", 13, "bold"),
                                     bg="#4A6FE3", fg="white", relief="flat", padx=20, pady=10,
                                     command=self.toggle_listening)
        self.toggle_btn.pack(pady=10)

        self.status_label = tk.Label(root, text="Model not loaded", font=("Helvetica", 10),
                                      fg="#666B76", bg="#1B1F27")
        self.status_label.pack(side="bottom", pady=10)

        self.root.after(200, self._poll_queue)

    def toggle_listening(self):
        if not self.listening:
            self._start()
        else:
            self._stop()

    def _start(self):
        if self._thread is not None and self._thread.is_alive():
            self.status_label.config(text="Still stopping previous session, please wait...")
            return

        if self.model is None:
            self.status_label.config(text="Loading VocalSense (first time is slow)...")
            self.root.update()
            try:
                (self.model, self.scaler, self.label_encoder,
                 self.processor, self.w2v_model, self.torch) = load_trained_wav2vec_model()
                self.status_label.config(text="Model: VocalSense")
            except Exception as exc:
                self.status_label.config(text=f"No trained model found: {exc}")
                return

        self.listening = True
        self.toggle_btn.config(text="Stop Listening", bg="#E53935")
        self.emotion_label.config(text="Listening...")
        self._thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._thread.start()

    def _stop(self):
        self.listening = False
        self.toggle_btn.config(text="Start Listening", bg="#4A6FE3")
        self.emotion_label.config(text="Stopped")

    def _listen_loop(self):
        try:
            import sounddevice as sd
        except ImportError:
            self.result_queue.put(("__error__", "Install sounddevice: pip install sounddevice"))
            return

        sr = config.SAMPLE_RATE
        chunk_seconds = config.LISTEN_CHUNK_SECONDS
        while self.listening:
            signal = record_chunk(sd, chunk_seconds, sr)
            if not self.listening:
                break

            if rms_energy(signal) < config.SILENCE_RMS_THRESHOLD:
                self.result_queue.put(("__silence__", None))
                continue

            try:
                emotion, confidence = classify_chunk(
                    signal, sr, self.model, self.scaler, self.label_encoder,
                    self.processor, self.w2v_model, self.torch)
                self.result_queue.put((emotion, confidence))
            except Exception as exc:
                self.result_queue.put(("__silence__", None))
                print(f"[gui_app_wav2vec] Skipped a chunk due to: {exc}")

    def _poll_queue(self):
        try:
            while True:
                emotion, confidence = self.result_queue.get_nowait()
                if emotion == "__error__":
                    self.status_label.config(text=confidence)
                    self._stop()
                elif emotion == "__silence__":
                    self.emotion_label.config(text="...listening")
                    self.confidence_label.config(text="")
                else:
                    display = config.EMOTION_DISPLAY.get(emotion, {"emoji": "?", "color": "white"})
                    self.emoji_label.config(text=display["emoji"])
                    self.emotion_label.config(text=emotion.upper(), fg=display["color"])
                    self.confidence_label.config(text=f"{confidence * 100:.1f}% confidence")
        except queue.Empty:
            pass
        self.root.after(200, self._poll_queue)


def main():
    root = tk.Tk()
    VocalSenseWav2VecApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
