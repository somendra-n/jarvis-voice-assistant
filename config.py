"""
Settings for the voice assistant.
Edit this file to change the model, language, voice, or microphone behaviour.
You can also override some of these from the command line (see README).
"""

# ---------------------------------------------------------------- LLM (Ollama)
OLLAMA_MODEL = "llama3.2:3b"         # any model you have pulled: `ollama list` (use one that does NOT "think")
OLLAMA_HOST = "http://localhost:11434"
MAX_HISTORY_MESSAGES = 12            # how many past messages the AI remembers
MAX_REPLY_TOKENS = 200               # keeps answers short (faster to speak)
NUM_CTX = 2048                       # smaller context = faster. Keep the same everywhere (see app.py)

SYSTEM_PROMPT = (
    "Your name is Jarvis. You are a smart, calm and slightly witty personal voice assistant. "
    "You are not Qwen, Llama, Gemma or any other model, and you never mention them: "
    "if asked who you are, say you are Jarvis. "
    "Your replies are read aloud, so answer in 1 to 3 short sentences, use plain spoken "
    "language, and never use markdown, bullet points, emojis, or code blocks. "
    "Reply in the same language the user speaks. "
    "If web search results are provided, use them for current facts."
)

GREETING = "Hello, I'm Jarvis. How can I help you?"

# ------------------------------------------------- Speech to text (faster-whisper)
WHISPER_MODEL = "base"               # tiny / base / small / medium (bigger = more accurate, slower)
LANGUAGE = "en"                      # "en", "hi", "te", ... or None to auto-detect

# ---------------------------------------------------------- Text to speech (voice)
TTS_ENGINE = "pyttsx3"               # "pyttsx3" = offline, robotic | "edge" = natural, needs internet
PYTTSX3_RATE = 175                   # words per minute for pyttsx3
EDGE_VOICE = "en-US-AriaNeural"      # e.g. en-IN-NeerjaNeural, hi-IN-SwaraNeural, te-IN-ShrutiNeural
EDGE_RATE = "+0%"                    # speaking speed for edge voices, e.g. "+10%" or "-10%"

# ------------------------------------------------------------ Microphone / VAD
INPUT_DEVICE = None                  # None = default mic. Run `python voice_ai.py --list-devices`
VAD_AGGRESSIVENESS = 2               # 0-3. Higher = ignores more background noise
SILENCE_END_MS = 800                 # how long a pause means "I finished talking"
MIN_SPEECH_MS = 300                  # ignore sounds shorter than this (coughs, clicks)
MAX_RECORD_SECONDS = 30              # safety limit for one question

# Saying exactly one of these (nothing else) ends the program.
EXIT_WORDS = {"exit", "quit", "stop", "goodbye", "good bye", "bye bye", "stop listening"}
