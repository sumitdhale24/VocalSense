"""
VocalSense — Premium Desktop GUI
Real-Time Speech Emotion Recognition using Machine Learning

Model:
    MFCC + Wav2Vec2 Ensemble with Soft Voting

Features:
    - Real-time microphone input
    - Speech-to-text transcription
    - MFCC + Wav2Vec2 ensemble emotion prediction
    - Confidence display
    - Emotion-specific UI colors
    - Premium desktop interface

Run:
    python -m src.gui_app_ensemble
"""

import os
import threading
import queue
import tkinter as tk

import numpy as np
import joblib
import speech_recognition as speech_rec

from . import config
from . import feature_extraction
from . import wav2vec_features as w2v
from .realtime_predict import rms_energy, record_chunk


class VocalSenseEnsembleApp:

    # ============================================================
    # PREMIUM COLOR PALETTE
    # ============================================================

    BG = "#10110F"
    CARD = "#191B18"
    CARD_2 = "#1E211D"
    BORDER = "#30342D"

    GOLD = "#D6B36A"
    GOLD_LIGHT = "#E7CA8A"

    MINT = "#8FD1B2"
    MINT_LIGHT = "#B6E8D0"

    TEXT = "#F4F0E8"
    MUTED = "#A9AAA3"
    DARK_MUTED = "#777A73"

    SUCCESS = "#75D6A3"
    ERROR = "#D96C6C"

    # ============================================================
    # EMOTION COLORS
    # ============================================================

    EMOTION_COLORS = {
        "happy": "#E8B84A",
        "sad": "#A99BCB",
        "angry": "#D96C6C",
        "neutral": "#8FD1B2",
        "fearful": "#D89B5A",
        "surprised": "#E6A6D4",
        "calm": "#86C7C0",
        "disgust": "#A6B86A",
    }

    # ============================================================
    # EMOTION EMOJIS
    # ============================================================

    EMOTION_EMOJIS = {
        "happy": "😊",
        "sad": "😢",
        "angry": "😠",
        "neutral": "😐",
        "fearful": "😨",
        "surprised": "😲",
        "calm": "😌",
        "disgust": "🤢",
    }

    def __init__(self, root):

        self.root = root

        self.root.title(
            "VocalSense: Real-Time Speech Emotion Recognition using Machine Learning"
        )

        self.root.geometry("1180x760")
        self.root.minsize(1050, 700)

        self.root.configure(
            bg=self.BG
        )

        # ========================================================
        # APPLICATION STATE
        # ========================================================

        self.listening = False
        self._thread = None

        self.result_queue = queue.Queue()

        self.loaded = False

        # Speech recognizer
        self.recognizer = speech_rec.Recognizer()

        # Fonts
        self.font_family = "Segoe UI"
        self.emoji_font = "Segoe UI Emoji"

        # ========================================================
        # HEADER
        # ========================================================

        header = tk.Frame(
            root,
            bg=self.BG
        )

        header.pack(
            fill="x",
            padx=48,
            pady=(28, 8)
        )

        tk.Label(
            header,
            text="VocalSense",
            font=(self.font_family, 32, "bold"),
            fg=self.TEXT,
            bg=self.BG
        ).pack()

        tk.Label(
            header,
            text="Real-Time Speech Emotion Recognition using Machine Learning",
            font=(self.font_family, 13),
            fg=self.MUTED,
            bg=self.BG
        ).pack(
            pady=(2, 8)
        )

        self.top_status = tk.Label(
            header,
            text="●  SYSTEM READY",
            font=(self.font_family, 10, "bold"),
            fg=self.MINT,
            bg=self.BG
        )

        self.top_status.pack()

        # ========================================================
        # MAIN CONTENT
        # ========================================================

        content = tk.Frame(
            root,
            bg=self.BG
        )

        content.pack(
            fill="both",
            expand=True,
            padx=48,
            pady=(12, 18)
        )

        content.grid_columnconfigure(
            0,
            weight=1
        )

        content.grid_columnconfigure(
            1,
            weight=1
        )

        content.grid_rowconfigure(
            0,
            weight=1
        )

        # ========================================================
        # LEFT CARD
        # ========================================================

        left_card = tk.Frame(
            content,
            bg=self.CARD,
            highlightbackground=self.BORDER,
            highlightthickness=1
        )

        left_card.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 10)
        )

        tk.Label(
            left_card,
            text="CURRENT EMOTION",
            font=(self.font_family, 11, "bold"),
            fg=self.GOLD,
            bg=self.CARD
        ).pack(
            pady=(28, 15)
        )

        # ========================================================
        # EMOJI
        # ========================================================

        self.emoji_label = tk.Label(
            left_card,
            text="🎙️",
            font=(self.emoji_font, 72),
            fg=self.TEXT,
            bg=self.CARD
        )

        self.emoji_label.pack(
            pady=(8, 5)
        )

        # ========================================================
        # EMOTION LABEL
        # ========================================================

        self.emotion_label = tk.Label(
            left_card,
            text="READY",
            font=(self.font_family, 27, "bold"),
            fg=self.TEXT,
            bg=self.CARD
        )

        self.emotion_label.pack(
            pady=(4, 2)
        )

        # ========================================================
        # CONFIDENCE TEXT
        # ========================================================

        self.confidence_label = tk.Label(
            left_card,
            text="Start listening and speak naturally",
            font=(self.font_family, 11),
            fg=self.MUTED,
            bg=self.CARD
        )

        self.confidence_label.pack(
            pady=(0, 18)
        )

        # ========================================================
        # CONFIDENCE BAR
        # ========================================================

        confidence_container = tk.Frame(
            left_card,
            bg=self.CARD_2,
            height=14
        )

        confidence_container.pack(
            fill="x",
            padx=70,
            pady=(2, 18)
        )

        confidence_container.pack_propagate(
            False
        )

        self.confidence_bar = tk.Frame(
            confidence_container,
            bg=self.GOLD
        )

        self.confidence_bar.pack(
            side="left",
            fill="y"
        )

        # ========================================================
        # STATUS
        # ========================================================

        self.status_label = tk.Label(
            left_card,
            text="●  System Ready",
            font=(self.font_family, 10, "bold"),
            fg=self.SUCCESS,
            bg=self.CARD
        )

        self.status_label.pack(
            pady=(4, 18)
        )

        # ========================================================
        # START / STOP BUTTON
        # ========================================================

        self.toggle_btn = tk.Button(
            left_card,
            text="🎙  Start Listening",
            font=(self.font_family, 13, "bold"),
            fg="#10110F",
            bg=self.GOLD,
            activeforeground="#10110F",
            activebackground=self.GOLD_LIGHT,
            relief="flat",
            bd=0,
            cursor="hand2",
            padx=24,
            pady=14,
            command=self.toggle_listening
        )

        self.toggle_btn.pack(
            fill="x",
            padx=38,
            pady=(4, 25)
        )

        # ========================================================
        # RIGHT CARD
        # ========================================================

        right_card = tk.Frame(
            content,
            bg=self.CARD,
            highlightbackground=self.BORDER,
            highlightthickness=1
        )

        right_card.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=(10, 0)
        )

        tk.Label(
            right_card,
            text="VOICE ANALYSIS",
            font=(self.font_family, 11, "bold"),
            fg=self.GOLD,
            bg=self.CARD
        ).pack(
            anchor="w",
            padx=28,
            pady=(28, 18)
        )

        # ========================================================
        # WHAT YOU SAID CARD
        # ========================================================

        speech_card = tk.Frame(
            right_card,
            bg=self.CARD_2,
            highlightbackground=self.BORDER,
            highlightthickness=1
        )

        speech_card.pack(
            fill="x",
            padx=24,
            pady=(0, 18)
        )

        tk.Label(
            speech_card,
            text="WHAT YOU SAID",
            font=(self.font_family, 10, "bold"),
            fg=self.MUTED,
            bg=self.CARD_2
        ).pack(
            anchor="w",
            padx=20,
            pady=(18, 8)
        )

        self.transcript_label = tk.Label(
            speech_card,
            text="Your spoken sentence will appear here.",
            font=(self.font_family, 15),
            fg=self.TEXT,
            bg=self.CARD_2,
            wraplength=470,
            justify="left"
        )

        self.transcript_label.pack(
            anchor="w",
            padx=20,
            pady=(0, 20)
        )

        # ========================================================
        # HOW IT WORKS
        # ========================================================

        how_card = tk.Frame(
            right_card,
            bg=self.CARD_2,
            highlightbackground=self.BORDER,
            highlightthickness=1
        )

        how_card.pack(
            fill="both",
            expand=True,
            padx=24,
            pady=(0, 24)
        )

        tk.Label(
            how_card,
            text="HOW IT WORKS",
            font=(self.font_family, 10, "bold"),
            fg=self.MUTED,
            bg=self.CARD_2
        ).pack(
            anchor="w",
            padx=20,
            pady=(18, 8)
        )

        description = (
            "The microphone captures your speech and the trained "
            "machine-learning models analyze the acoustic characteristics "
            "of your voice. MFCC and Wav2Vec2 predictions are combined "
            "using soft-voting ensemble fusion to generate the final "
            "emotion prediction."
        )

        tk.Label(
            how_card,
            text=description,
            font=(self.font_family, 11),
            fg=self.MUTED,
            bg=self.CARD_2,
            wraplength=470,
            justify="left"
        ).pack(
            anchor="w",
            padx=20,
            pady=(0, 20)
        )

        # ========================================================
        # MODEL INFORMATION
        # ========================================================

        model_info = tk.Frame(
            how_card,
            bg=self.CARD_2
        )

        model_info.pack(
            fill="x",
            padx=20,
            pady=(10, 0)
        )

        tk.Label(
            model_info,
            text="MFCC",
            font=(self.font_family, 9, "bold"),
            fg=self.GOLD,
            bg=self.CARD_2
        ).pack(
            side="left"
        )

        tk.Label(
            model_info,
            text="  +  ",
            font=(self.font_family, 9),
            fg=self.DARK_MUTED,
            bg=self.CARD_2
        ).pack(
            side="left"
        )

        tk.Label(
            model_info,
            text="Wav2Vec2",
            font=(self.font_family, 9, "bold"),
            fg=self.MINT,
            bg=self.CARD_2
        ).pack(
            side="left"
        )

        tk.Label(
            model_info,
            text="  →  Soft Voting Ensemble",
            font=(self.font_family, 9),
            fg=self.MUTED,
            bg=self.CARD_2
        ).pack(
            side="left"
        )

        # ========================================================
        # BOTTOM STATUS
        # ========================================================

        bottom = tk.Frame(
            root,
            bg=self.BG
        )

        bottom.pack(
            fill="x",
            padx=48,
            pady=(0, 8)
        )

        self.bottom_status = tk.Label(
            bottom,
            text="● Microphone Ready",
            font=(self.font_family, 9),
            fg=self.MUTED,
            bg=self.BG
        )

        self.bottom_status.pack(
            side="left"
        )

        tk.Label(
            bottom,
            text="Model: MFCC + Wav2Vec2 Ensemble",
            font=(self.font_family, 9),
            fg=self.MUTED,
            bg=self.BG
        ).pack(
            side="right"
        )

        # ========================================================
        # DISCLAIMER
        # ========================================================

        tk.Label(
            root,
            text=(
                "VocalSense is an AI/ML-based prediction model "
                "and may occasionally make incorrect predictions."
            ),
            font=(self.font_family, 9),
            fg=self.DARK_MUTED,
            bg=self.BG
        ).pack(
            pady=(0, 12)
        )

        # ========================================================
        # QUEUE POLLING
        # ========================================================

        self.root.after(
            200,
            self._poll_queue
        )

    # ============================================================
    # LOAD MODELS
    # ============================================================

    def _load_models(self):

        # -----------------------------
        # MFCC MODEL
        # -----------------------------

        self.mfcc_scaler = joblib.load(
            os.path.join(
                config.MODELS_DIR,
                "scaler.pkl"
            )
        )

        self.mfcc_label_encoder = joblib.load(
            os.path.join(
                config.MODELS_DIR,
                "label_encoder.pkl"
            )
        )

        self.mfcc_model = joblib.load(
            os.path.join(
                config.MODELS_DIR,
                "best_model.pkl"
            )
        )

        # -----------------------------
        # WAV2VEC2 MODEL
        # -----------------------------

        w2v_dir = os.path.join(
            config.BASE_DIR,
            "models_wav2vec"
        )

        self.w2v_scaler = joblib.load(
            os.path.join(
                w2v_dir,
                "scaler.pkl"
            )
        )

        self.w2v_model = joblib.load(
            os.path.join(
                w2v_dir,
                "best_model.pkl"
            )
        )

        with open(
            os.path.join(
                w2v_dir,
                "wav2vec_model_name.txt"
            ),
            encoding="utf-8"
        ) as f:

            wav2vec_model_name = f.read().strip()

        (
            self.processor,
            self.w2v_transformer,
            self.torch
        ) = w2v.load_wav2vec_model(
            wav2vec_model_name
        )

        self.loaded = True

    # ============================================================
    # TOGGLE LISTENING
    # ============================================================

    def toggle_listening(self):

        if not self.listening:
            self._start()

        else:
            self._stop()

    # ============================================================
    # START
    # ============================================================

    def _start(self):

        if (
            self._thread is not None
            and self._thread.is_alive()
        ):

            self.status_label.config(
                text="Still stopping previous session...",
                fg=self.ERROR
            )

            return

        # --------------------------------------------------------
        # LOAD MODELS
        # --------------------------------------------------------

        if not self.loaded:

            self.status_label.config(
                text="● Loading trained models...",
                fg=self.GOLD
            )

            self.top_status.config(
                text="● LOADING MODEL",
                fg=self.GOLD
            )

            self.root.update()

            try:

                self._load_models()

                self.status_label.config(
                    text="● Models Loaded",
                    fg=self.SUCCESS
                )

            except Exception as exc:

                self.status_label.config(
                    text=f"Model error: {exc}",
                    fg=self.ERROR
                )

                self.top_status.config(
                    text="● MODEL ERROR",
                    fg=self.ERROR
                )

                return

        # --------------------------------------------------------
        # START LISTENING
        # --------------------------------------------------------

        self.listening = True

        self.toggle_btn.config(
            text="■  Stop Listening",
            bg=self.ERROR,
            activebackground="#E47C7C",
            fg=self.TEXT,
            activeforeground=self.TEXT
        )

        self.emotion_label.config(
            text="LISTENING...",
            fg=self.GOLD
        )

        self.emoji_label.config(
            text="🎙️"
        )

        self.confidence_label.config(
            text="Speak naturally for approximately 3 seconds",
            fg=self.MUTED
        )

        self.transcript_label.config(
            text="Listening for your sentence...",
            fg=self.MUTED
        )

        self.status_label.config(
            text="● Listening to microphone...",
            fg=self.GOLD
        )

        self.top_status.config(
            text="● LISTENING",
            fg=self.GOLD
        )

        self.bottom_status.config(
            text="● Microphone Active",
            fg=self.GOLD
        )

        self._thread = threading.Thread(
            target=self._listen_loop,
            daemon=True
        )

        self._thread.start()

    # ============================================================
    # STOP
    # ============================================================

    def _stop(self):

        self.listening = False

        self.toggle_btn.config(
            text="🎙  Start Listening",
            bg=self.GOLD,
            activebackground=self.GOLD_LIGHT,
            fg="#10110F",
            activeforeground="#10110F"
        )

        self.emotion_label.config(
            text="READY",
            fg=self.TEXT
        )

        self.emoji_label.config(
            text="🎙️"
        )

        self.confidence_label.config(
            text="Start listening and speak naturally",
            fg=self.MUTED
        )

        self.confidence_bar.config(
            width=1,
            bg=self.GOLD
        )

        self.status_label.config(
            text="● System Ready",
            fg=self.SUCCESS
        )

        self.top_status.config(
            text="● SYSTEM READY",
            fg=self.MINT
        )

        self.bottom_status.config(
            text="● Microphone Ready",
            fg=self.MUTED
        )

    # ============================================================
    # CLASSIFICATION
    # ============================================================

    def _classify(
        self,
        signal,
        sr_rate
    ):

        # ========================================================
        # MFCC FEATURES
        # ========================================================

        mfcc_feat = (
            feature_extraction
            .extract_feature_vector_from_signal(
                signal,
                sr_rate
            )
        )

        mfcc_feat_scaled = (
            self.mfcc_scaler
            .transform(
                mfcc_feat[np.newaxis, ...]
            )
        )

        mfcc_probs = (
            self.mfcc_model
            .predict_proba(
                mfcc_feat_scaled
            )[0]
        )

        # ========================================================
        # WAV2VEC2 EMBEDDING
        # ========================================================

        w2v_emb = (
            w2v
            .extract_wav2vec_embedding_from_signal(
                signal,
                sr_rate,
                self.processor,
                self.w2v_transformer,
                self.torch
            )
        )

        w2v_emb_scaled = (
            self.w2v_scaler
            .transform(
                w2v_emb[np.newaxis, ...]
            )
        )

        w2v_probs = (
            self.w2v_model
            .predict_proba(
                w2v_emb_scaled
            )[0]
        )

        # ========================================================
        # SOFT VOTING ENSEMBLE
        # ========================================================

        ensemble_probs = (
            mfcc_probs + w2v_probs
        ) / 2.0

        top_idx = int(
            np.argmax(
                ensemble_probs
            )
        )

        emotion = (
            self.mfcc_label_encoder
            .classes_[top_idx]
        )

        confidence = float(
            ensemble_probs[top_idx]
        )

        return (
            emotion,
            confidence
        )

    # ============================================================
    # SPEECH TO TEXT
    # ============================================================

    def _transcribe_audio(
        self,
        signal,
        sample_rate
    ):

        try:

            # Convert normalized float audio
            # into signed 16-bit PCM

            audio_int16 = np.int16(
                np.clip(
                    signal,
                    -1.0,
                    1.0
                ) * 32767
            )

            audio_bytes = (
                audio_int16.tobytes()
            )

            audio_data = speech_rec.AudioData(
                audio_bytes,
                sample_rate,
                2
            )

            try:

                text = (
                    self.recognizer
                    .recognize_google(
                        audio_data,
                        language="en-US"
                    )
                )

                return text

            except speech_rec.UnknownValueError:

                return (
                    "Could not understand the speech."
                )

            except speech_rec.RequestError as exc:

                print(
                    "[Speech Recognition] "
                    f"Service error: {exc}"
                )

                return (
                    "Speech recognition service unavailable."
                )

        except Exception as exc:

            print(
                "[Speech-to-Text Error] "
                f"{exc}"
            )

            return (
                "Unable to transcribe speech."
            )

    # ============================================================
    # LISTENING THREAD
    # ============================================================

    def _listen_loop(self):

        try:

            import sounddevice as sd

        except ImportError:

            self.result_queue.put(
                (
                    "__error__",
                    "Install sounddevice: "
                    "python -m pip install sounddevice",
                    ""
                )
            )

            return

        sample_rate = config.SAMPLE_RATE

        chunk_seconds = (
            config.LISTEN_CHUNK_SECONDS
        )

        while self.listening:

            # ====================================================
            # RECORD AUDIO
            # ====================================================

            signal = record_chunk(
                sd,
                chunk_seconds,
                sample_rate
            )

            if not self.listening:
                break

            # ====================================================
            # SILENCE DETECTION
            # ====================================================

            if (
                rms_energy(signal)
                < config.SILENCE_RMS_THRESHOLD
            ):

                self.result_queue.put(
                    (
                        "__silence__",
                        None,
                        ""
                    )
                )

                continue

            # ====================================================
            # SPEECH → TEXT
            # ====================================================

            spoken_text = (
                self._transcribe_audio(
                    signal,
                    sample_rate
                )
            )

            # ====================================================
            # EMOTION PREDICTION
            # ====================================================

            try:

                emotion, confidence = (
                    self._classify(
                        signal,
                        sample_rate
                    )
                )

                # Send emotion + confidence + text
                # to the GUI thread

                self.result_queue.put(
                    (
                        emotion,
                        confidence,
                        spoken_text
                    )
                )

            except Exception as exc:

                print(
                    "[gui_app_ensemble] "
                    "Prediction error: "
                    f"{exc}"
                )

                self.result_queue.put(
                    (
                        "__silence__",
                        None,
                        spoken_text
                    )
                )

    # ============================================================
    # GUI QUEUE POLLING
    # ============================================================

    def _poll_queue(self):

        try:

            while True:

                result = (
                    self.result_queue
                    .get_nowait()
                )

                # ------------------------------------------------
                # Make sure result has 3 values
                # ------------------------------------------------

                if len(result) == 3:

                    emotion, confidence, spoken_text = result

                else:

                    emotion, confidence = result

                    spoken_text = ""

                # =================================================
                # ERROR
                # =================================================

                if emotion == "__error__":

                    self.status_label.config(
                        text=str(confidence),
                        fg=self.ERROR
                    )

                    self._stop()

                # =================================================
                # SILENCE
                # =================================================

                elif emotion == "__silence__":

                    self.emotion_label.config(
                        text="LISTENING...",
                        fg=self.GOLD
                    )

                    self.confidence_label.config(
                        text="Listening for speech...",
                        fg=self.MUTED
                    )

                    if spoken_text:

                        self.transcript_label.config(
                            text=f'"{spoken_text}"',
                            fg=self.TEXT
                        )

                # =================================================
                # EMOTION RESULT
                # =================================================

                else:

                    emotion = str(
                        emotion
                    ).lower()

                    color = (
                        self.EMOTION_COLORS
                        .get(
                            emotion,
                            self.GOLD
                        )
                    )

                    emoji = (
                        self.EMOTION_EMOJIS
                        .get(
                            emotion,
                            "🎙️"
                        )
                    )

                    # --------------------------------------------
                    # WHAT YOU SAID
                    # --------------------------------------------

                    if spoken_text:

                        self.transcript_label.config(
                            text=f'"{spoken_text}"',
                            fg=self.TEXT
                        )

                    else:

                        self.transcript_label.config(
                            text="Speech transcription unavailable.",
                            fg=self.MUTED
                        )

                    # --------------------------------------------
                    # EMOJI
                    # --------------------------------------------

                    self.emoji_label.config(
                        text=emoji,
                        font=(
                            self.emoji_font,
                            72
                        )
                    )

                    # --------------------------------------------
                    # EMOTION
                    # --------------------------------------------

                    self.emotion_label.config(
                        text=emotion.upper(),
                        fg=color
                    )

                    # --------------------------------------------
                    # CONFIDENCE
                    # --------------------------------------------

                    confidence_value = (
                        float(confidence)
                    )

                    self.confidence_label.config(
                        text=(
                            f"{confidence_value * 100:.1f}% "
                            "confidence"
                        ),
                        fg=self.MUTED
                    )

                    # --------------------------------------------
                    # CONFIDENCE BAR
                    # --------------------------------------------

                    self.confidence_bar.config(
                        bg=color
                    )

                    bar_width = max(
                        2,
                        int(
                            300
                            * min(
                                confidence_value,
                                1.0
                            )
                        )
                    )

                    self.confidence_bar.config(
                        width=bar_width
                    )

                    # --------------------------------------------
                    # STATUS
                    # --------------------------------------------

                    self.status_label.config(
                        text=(
                            f"● Detected "
                            f"{emotion.upper()}"
                        ),
                        fg=color
                    )

                    self.top_status.config(
                        text=(
                            f"● "
                            f"{emotion.upper()} "
                            f"DETECTED"
                        ),
                        fg=color
                    )

                    self.bottom_status.config(
                        text="● Analysis Complete",
                        fg=color
                    )

        except queue.Empty:

            pass

        # Continue polling

        self.root.after(
            200,
            self._poll_queue
        )


# ================================================================
# MAIN
# ================================================================

def main():

    root = tk.Tk()

    VocalSenseEnsembleApp(
        root
    )

    root.mainloop()


if __name__ == "__main__":

    main()




# """
# VocalSense - Desktop GUI for real-time emotion recognition using the
# ENSEMBLE of the MFCC-based model and the Wav2Vec2-based model (soft voting).

# Usage:
#     python -m src.gui_app_ensemble
# """

# import os
# import sys
# import threading
# import queue
# import tkinter as tk
# import numpy as np
# import joblib

# from . import config
# from . import feature_extraction
# from . import wav2vec_features as w2v
# from .realtime_predict import rms_energy, record_chunk  # thread-safe mic capture, already fixed


# class VocalSenseEnsembleApp:
#     def __init__(self, root):
#         self.root = root
#         self.root.title("VocalSense (Ensemble) - Real-Time Emotion Recognition")
#         self.root.geometry("420x420")
#         self.root.configure(bg="#1B1F27")

#         self.listening = False
#         self._thread = None
#         self.result_queue = queue.Queue()
#         self.loaded = False

#         tk.Label(root, text="VocalSense", font=("Helvetica", 22, "bold"),
#                  fg="white", bg="#1B1F27").pack(pady=(24, 0))
#         tk.Label(root, text="Ensemble (MFCC + Wav2Vec2) Recognition", font=("Helvetica", 11),
#                  fg="#AAB0BC", bg="#1B1F27").pack(pady=(0, 20))

#         self.emoji_label = tk.Label(root, text="\U0001F399\uFE0F", font=("Helvetica", 72), bg="#1B1F27")
#         self.emoji_label.pack(pady=10)

#         self.emotion_label = tk.Label(root, text="Press Start and speak", font=("Helvetica", 18, "bold"),
#                                        fg="white", bg="#1B1F27")
#         self.emotion_label.pack()

#         self.confidence_label = tk.Label(root, text="", font=("Helvetica", 12),
#                                           fg="#AAB0BC", bg="#1B1F27")
#         self.confidence_label.pack(pady=(4, 20))

#         self.toggle_btn = tk.Button(root, text="Start Listening", font=("Helvetica", 13, "bold"),
#                                      bg="#4A6FE3", fg="white", relief="flat", padx=20, pady=10,
#                                      command=self.toggle_listening)
#         self.toggle_btn.pack(pady=10)

#         self.status_label = tk.Label(root, text="Model not loaded", font=("Helvetica", 10),
#                                       fg="#666B76", bg="#1B1F27")
#         self.status_label.pack(side="bottom", pady=10)

#         self.root.after(200, self._poll_queue)

#     def _load_models(self):
#         self.mfcc_scaler = joblib.load(os.path.join(config.MODELS_DIR, "scaler.pkl"))
#         self.mfcc_label_encoder = joblib.load(os.path.join(config.MODELS_DIR, "label_encoder.pkl"))
#         self.mfcc_model = joblib.load(os.path.join(config.MODELS_DIR, "best_model.pkl"))

#         w2v_dir = os.path.join(config.BASE_DIR, "models_wav2vec")
#         self.w2v_scaler = joblib.load(os.path.join(w2v_dir, "scaler.pkl"))
#         self.w2v_model = joblib.load(os.path.join(w2v_dir, "best_model.pkl"))
#         with open(os.path.join(w2v_dir, "wav2vec_model_name.txt")) as f:
#             wav2vec_model_name = f.read().strip()
#         self.processor, self.w2v_transformer, self.torch = w2v.load_wav2vec_model(wav2vec_model_name)
#         self.loaded = True

#     def toggle_listening(self):
#         if not self.listening:
#             self._start()
#         else:
#             self._stop()

#     def _start(self):
#         if self._thread is not None and self._thread.is_alive():
#             self.status_label.config(text="Still stopping previous session, please wait...")
#             return

#         if not self.loaded:
#             self.status_label.config(text="Loading models (first time is slow)...")
#             self.root.update()
#             try:
#                 self._load_models()
#                 self.status_label.config(text="Models: MFCC + Wav2Vec2")
#             except Exception as exc:
#                 self.status_label.config(text=f"No trained model found: {exc}")
#                 return

#         self.listening = True
#         self.toggle_btn.config(text="Stop Listening", bg="#E53935")
#         self.emotion_label.config(text="Listening...")
#         self._thread = threading.Thread(target=self._listen_loop, daemon=True)
#         self._thread.start()

#     def _stop(self):
#         self.listening = False
#         self.toggle_btn.config(text="Start Listening", bg="#4A6FE3")
#         self.emotion_label.config(text="Stopped")

#     def _classify(self, signal, sr):
#         mfcc_feat = feature_extraction.extract_feature_vector_from_signal(signal, sr)
#         mfcc_feat_scaled = self.mfcc_scaler.transform(mfcc_feat[np.newaxis, ...])
#         mfcc_probs = self.mfcc_model.predict_proba(mfcc_feat_scaled)[0]

#         w2v_emb = w2v.extract_wav2vec_embedding_from_signal(signal, sr, self.processor,
#                                                               self.w2v_transformer, self.torch)
#         w2v_emb_scaled = self.w2v_scaler.transform(w2v_emb[np.newaxis, ...])
#         w2v_probs = self.w2v_model.predict_proba(w2v_emb_scaled)[0]

#         ensemble_probs = (mfcc_probs + w2v_probs) / 2.0
#         top_idx = int(np.argmax(ensemble_probs))
#         emotion = self.mfcc_label_encoder.classes_[top_idx]
#         confidence = float(ensemble_probs[top_idx])
#         return emotion, confidence

#     def _listen_loop(self):
#         try:
#             import sounddevice as sd
#         except ImportError:
#             self.result_queue.put(("__error__", "Install sounddevice: pip install sounddevice"))
#             return

#         sr = config.SAMPLE_RATE
#         chunk_seconds = config.LISTEN_CHUNK_SECONDS
#         while self.listening:
#             signal = record_chunk(sd, chunk_seconds, sr)
#             if not self.listening:
#                 break

#             if rms_energy(signal) < config.SILENCE_RMS_THRESHOLD:
#                 self.result_queue.put(("__silence__", None))
#                 continue

#             try:
#                 emotion, confidence = self._classify(signal, sr)
#                 self.result_queue.put((emotion, confidence))
#             except Exception as exc:
#                 self.result_queue.put(("__silence__", None))
#                 print(f"[gui_app_ensemble] Skipped a chunk due to: {exc}")

#     def _poll_queue(self):
#         try:
#             while True:
#                 emotion, confidence = self.result_queue.get_nowait()
#                 if emotion == "__error__":
#                     self.status_label.config(text=confidence)
#                     self._stop()
#                 elif emotion == "__silence__":
#                     self.emotion_label.config(text="...listening")
#                     self.confidence_label.config(text="")
#                 else:
#                     display = config.EMOTION_DISPLAY.get(emotion, {"emoji": "?", "color": "white"})
#                     self.emoji_label.config(text=display["emoji"])
#                     self.emotion_label.config(text=emotion.upper(), fg=display["color"])
#                     self.confidence_label.config(text=f"{confidence * 100:.1f}% confidence")
#         except queue.Empty:
#             pass
#         self.root.after(200, self._poll_queue)


# def main():
#     root = tk.Tk()
#     VocalSenseEnsembleApp(root)
#     root.mainloop()


# if __name__ == "__main__":
#     main()
