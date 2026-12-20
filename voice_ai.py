#!/usr/bin/env python3
"""
Voice AI assistant - fully local.

    you speak -> faster-whisper (speech to text) -> Ollama LLM -> voice reply

Run:   python voice_ai.py
Help:  python voice_ai.py --help
"""
import argparse
import asyncio
import os
import queue
import sys
import tempfile
import threading
from collections import deque

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import config
from text_utils import ReplyFilter, chunk_get, clean_for_speech, normalize

SAMPLE_RATE = 16000                   # Whisper and the VAD both want 16 kHz mono
FRAME_MS = 30                         # the VAD accepts 10, 20 or 30 ms frames
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
PREROLL_FRAMES = 10                   # keep 0.3 s before speech starts so the first word isn't cut
START_FRAMES = 3                      # this many voiced frames in a row = speech started

# Whisper sometimes "hears" these in near-silence. Ignore them.
PHANTOM_PHRASES = {"you", "thanks for watching", "thank you for watching"}


# =============================================================== 1. EARS (STT)
class Listener:
    """Records one utterance from the mic (stops when you stop talking) and transcribes it."""

    def __init__(self):
        import webrtcvad
        from faster_whisper import WhisperModel

        self.vad = webrtcvad.Vad(config.VAD_AGGRESSIVENESS)
        print(f"Loading speech model '{config.WHISPER_MODEL}' "
              "(first run downloads it, please wait)...")
        self.model = WhisperModel(config.WHISPER_MODEL, device="auto", compute_type="int8")

    def record(self):
        """Block until the user speaks and then pauses. Returns float32 audio or None."""
        import sounddevice as sd

        preroll = deque(maxlen=PREROLL_FRAMES)
        frames, speaking = [], False
        voiced_run = silence_run = 0
        silence_limit = config.SILENCE_END_MS // FRAME_MS
        max_frames = config.MAX_RECORD_SECONDS * 1000 // FRAME_MS

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16",
                            blocksize=FRAME_SAMPLES, device=config.INPUT_DEVICE) as mic:
            while True:
                data, _ = mic.read(FRAME_SAMPLES)
                frame = data[:, 0].copy()
                is_speech = self.vad.is_speech(frame.tobytes(), SAMPLE_RATE)

                if not speaking:
                    preroll.append(frame)
                    voiced_run = voiced_run + 1 if is_speech else 0
                    if voiced_run >= START_FRAMES:
                        speaking = True
                        frames = list(preroll)
                else:
                    frames.append(frame)
                    silence_run = 0 if is_speech else silence_run + 1
                    if silence_run >= silence_limit or len(frames) >= max_frames:
                        break

        speech_ms = (len(frames) - silence_run) * FRAME_MS
        if speech_ms < config.MIN_SPEECH_MS:
            return None
        return np.concatenate(frames).astype(np.float32) / 32768.0

    def transcribe(self, audio):
        segments, _ = self.model.transcribe(
            audio,
            language=config.LANGUAGE,
            beam_size=1,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segments).strip()
        if normalize(text) in PHANTOM_PHRASES:
            return ""
        return text


# ============================================================= 2. BRAIN (Ollama)
class Brain:
    """Talks to the local Ollama server and remembers the recent conversation."""

    def __init__(self):
        import ollama

        self.ollama = ollama
        self.client = ollama.Client(host=config.OLLAMA_HOST)
        self.history = []
        self.think_off = True
        self._check_server()

    def _check_server(self):
        ollama = self.ollama
        try:
            self.client.show(config.OLLAMA_MODEL)
        except ollama.ResponseError as e:
            if getattr(e, "status_code", None) == 404:
                sys.exit(f"\nModel '{config.OLLAMA_MODEL}' is not downloaded.\n"
                         f"Run:  ollama pull {config.OLLAMA_MODEL}\n")
            sys.exit(f"\nOllama error: {e}\n")
        except Exception:
            sys.exit("\nCannot reach Ollama. Is it running?\n"
                     "Open the Ollama app, or run `ollama serve` in another terminal.\n")

        # Warm up (loads the model into memory) and check that `think=False` is supported.
        try:
            self.client.chat(model=config.OLLAMA_MODEL,
                             messages=[{"role": "user", "content": "hi"}],
                             think=False, keep_alive="30m",
                             options={"num_predict": 1, "num_ctx": config.NUM_CTX})
        except Exception:
            self.think_off = False

    def stream_sentences(self, user_text):
        """Send the user's text to the LLM and yield the reply one sentence at a time."""
        self.history.append({"role": "user", "content": user_text})
        self.history = self.history[-config.MAX_HISTORY_MESSAGES:]
        while self.history and self.history[0]["role"] != "user":
            self.history.pop(0)

        kwargs = dict(
            model=config.OLLAMA_MODEL,
            messages=[{"role": "system", "content": config.SYSTEM_PROMPT}] + self.history,
            stream=True,
            keep_alive="30m",
            options={"num_predict": config.MAX_REPLY_TOKENS, "num_ctx": config.NUM_CTX},
        )
        if self.think_off:
            kwargs["think"] = False

        flt = ReplyFilter()
        truncated = False
        try:
            for chunk in self.client.chat(**kwargs):
                tok = chunk["message"]["content"]
                if chunk_get(chunk, "done_reason") == "length":
                    truncated = True
                for sentence in flt.feed(tok):
                    yield sentence
            for sentence in flt.finish(truncated):
                yield sentence
            if flt.failed:
                yield ("Sorry, I got lost in thought. Please pick a faster model "
                       "that does not think, like llama3.2:3b.")
            elif flt.hid_reasoning:
                print("[note: this model 'thinks' before answering, which is slow. "
                      "Try llama3.2:3b for faster replies.]")
        finally:
            reply = " ".join(flt.sentences).strip()
            if reply:
                self.history.append({"role": "assistant", "content": reply})
            elif self.history and self.history[-1]["role"] == "user":
                self.history.pop()            # nothing came back; don't keep a dangling question


# ============================================================== 3. MOUTH (TTS)
class Pyttsx3Speaker:
    """Offline voice using the operating system's built-in speech engine."""

    def __init__(self):
        import pyttsx3

        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", config.PYTTSX3_RATE)

    def speak(self, text):
        self.engine.say(text)
        self.engine.runAndWait()


class EdgeSpeaker:
    """Natural-sounding neural voices (Microsoft Edge TTS). Needs internet."""

    def __init__(self):
        import edge_tts  # noqa: F401  (fail early if not installed)
        import soundfile  # noqa: F401

        self.fallback = None

    def speak(self, text):
        if self.fallback:
            return self.fallback.speak(text)
        import edge_tts
        import sounddevice as sd
        import soundfile as sf

        tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
        tmp.close()
        try:
            asyncio.run(edge_tts.Communicate(text, config.EDGE_VOICE,
                                             rate=config.EDGE_RATE).save(tmp.name))
            data, rate = sf.read(tmp.name, dtype="float32")
            sd.play(data, rate)
            sd.wait()
        except Exception as e:
            print(f"[edge-tts failed ({e}); switching to the offline voice]")
            self.fallback = Pyttsx3Speaker()
            self.fallback.speak(text)
        finally:
            try:
                os.remove(tmp.name)
            except OSError:
                pass


def make_speaker():
    if config.TTS_ENGINE == "edge":
        try:
            return EdgeSpeaker()
        except ImportError:
            print("edge-tts is not installed, using the offline voice instead.")
    return Pyttsx3Speaker()


# ================================================================= 4. THE LOOP
def respond(brain, speaker, user_text):
    """
    The LLM generates in a background thread while the main thread speaks each finished
    sentence, so you hear the first sentence long before the full answer is written.
    (Speech stays on the main thread because some OS speech engines require that.)
    """
    q = queue.Queue()

    def worker():
        try:
            for sentence in brain.stream_sentences(user_text):
                q.put(sentence)
        except Exception as e:
            q.put(e)
        finally:
            q.put(None)

    threading.Thread(target=worker, daemon=True).start()

    while True:
        item = q.get()
        if item is None:
            break
        if isinstance(item, Exception):
            print(f"[LLM error: {item}]")
            continue
        text = clean_for_speech(item)
        if text:
            print("AI :", text)
            speaker.speak(text)


def parse_args():
    p = argparse.ArgumentParser(description="Local voice AI assistant")
    p.add_argument("--list-devices", action="store_true", help="show audio devices and exit")
    p.add_argument("--text", action="store_true",
                   help="type your questions instead of speaking (the AI still talks back)")
    p.add_argument("--model", help=f"Ollama model (default: {config.OLLAMA_MODEL})")
    p.add_argument("--whisper", help=f"Whisper size (default: {config.WHISPER_MODEL})")
    p.add_argument("--language", help="speech language code, e.g. en, hi, te, or 'auto'")
    p.add_argument("--tts", choices=["pyttsx3", "edge"], help="voice engine")
    p.add_argument("--voice", help="edge-tts voice name, e.g. en-IN-NeerjaNeural")
    p.add_argument("--device", type=int, help="microphone device number")
    return p.parse_args()


def main():
    args = parse_args()

    if args.list_devices:
        import sounddevice as sd
        print(sd.query_devices())
        return

    if args.model:
        config.OLLAMA_MODEL = args.model
    if args.whisper:
        config.WHISPER_MODEL = args.whisper
    if args.language:
        config.LANGUAGE = None if args.language == "auto" else args.language
    if args.tts:
        config.TTS_ENGINE = args.tts
    if args.voice:
        config.EDGE_VOICE = args.voice
    if args.device is not None:
        config.INPUT_DEVICE = args.device

    brain = Brain()
    speaker = make_speaker()
    listener = None if args.text else Listener()

    print("\nReady. Say 'goodbye' (or press Ctrl+C) to quit.\n")
    speaker.speak(config.GREETING)

    try:
        while True:
            if args.text:
                user_text = input("You: ").strip()
            else:
                print("Listening...")
                audio = listener.record()
                if audio is None:
                    continue
                print("Thinking...")
                user_text = listener.transcribe(audio)
                if user_text:
                    print("You:", user_text)

            if not user_text:
                continue
            if normalize(user_text) in config.EXIT_WORDS:
                speaker.speak("Goodbye!")
                break

            respond(brain, speaker, user_text)
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")


if __name__ == "__main__":
    main()
