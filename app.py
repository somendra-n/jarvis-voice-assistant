"""
Jarvis - voice assistant with a Streamlit interface.

Run:  streamlit run app.py

Flow:  browser mic -> faster-whisper -> Ollama (streaming) -> text on screen + voice.
The voice is spoken by YOUR BROWSER (Web Speech API), sentence by sentence, as soon as each
sentence is written. No audio drivers or extra packages are needed for the voice.
"""
import datetime
import hashlib
import io
import json
import os
import time

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402

import config  # noqa: E402
from text_utils import ReplyFilter, chunk_get, clean_for_speech, normalize  # noqa: E402
from web_search import needs_search, search_web  # noqa: E402

st.set_page_config(page_title="Jarvis", page_icon="🤖", layout="centered")

# label -> (language Whisper listens for, language/accent the browser voice speaks)
LANGUAGES = {
    "English (UK voice)": ("en", "en-GB"),
    "English (India voice)": ("en", "en-IN"),
    "English (US voice)": ("en", "en-US"),
    "Hindi": ("hi", "hi-IN"),
    "Telugu": ("te", "te-IN"),
    "Auto-detect what I say": ("auto", "en-GB"),
}
PHANTOMS = {"you", "thanks for watching", "thank you for watching"}


# ----------------------------------------------------------- voice (in the browser)
_SPEAK_JS = """
<body style="margin:0;font:13px sans-serif;color:#888"><div id="out"></div>
<script>
(function () {
  var D = %(data)s;
  var out = document.getElementById("out");
  var P = window.parent, synth = P.speechSynthesis;
  if (!synth) { out.textContent = "This browser has no speech synthesis. Try Chrome or Edge."; return; }

  function pick() {
    var vs = synth.getVoices(), L = D.lang.toLowerCase();
    var c = vs.filter(function (v) { return v.lang.toLowerCase().replace("_", "-") === L; });
    if (!c.length) c = vs.filter(function (v) { return v.lang.toLowerCase().split("-")[0] === L.split("-")[0]; });
    function score(v) {
      var s = 0;
      if (/natural|online/i.test(v.name)) s += 4;
      if (/google/i.test(v.name)) s += 2;
      if (/male|ryan|george|daniel|guy|prabhat|madhur|mohan|ravi|david|mark|hemant/i.test(v.name) && !/female/i.test(v.name)) s += 1;
      return s;
    }
    c.sort(function (a, b) { return score(b) - score(a); });
    return c[0];
  }

  function go() {
    var voice = pick();
    if (P.__jarvisTurn !== D.turn) {            // a new question: stop the old answer
      synth.cancel();
      P.__jarvisTurn = D.turn;
      P.__jarvisSpoken = {};
    }
    D.items.forEach(function (it) {
      if (P.__jarvisSpoken[it.id]) return;      // already queued by an earlier update
      P.__jarvisSpoken[it.id] = true;
      var u = new P.SpeechSynthesisUtterance(it.text);
      u.lang = D.lang; u.rate = D.rate;
      if (voice) u.voice = voice;
      synth.speak(u);
    });
    if (D.show) {
      out.textContent = "Voices found in this browser: " + synth.getVoices().length +
        ". Using: " + (voice ? voice.name + " (" + voice.lang + ")" : "the default voice") + ".";
    }
  }

  if (synth.getVoices().length) { go(); }
  else {
    var done = false;
    function once() { if (!done) { done = true; go(); } }
    synth.onvoiceschanged = once;
    setTimeout(once, 700);
  }
})();
</script></body>
"""


def browser_say(slot, turn_id, sentences, lang, rate, show=False):
    """
    Have the browser speak `sentences`. Safe to call again with a longer list: the page
    remembers what it has already queued, so each sentence is spoken exactly once.
    """
    data = {
        "turn": turn_id,
        "lang": lang,
        "rate": rate,
        "show": show,
        "items": [{"id": f"{turn_id}-{i}", "text": s} for i, s in enumerate(sentences)],
    }
    # json.dumps + escaping "<" keeps model text from ever breaking out of the <script>
    payload = json.dumps(data).replace("<", "\\u003c").replace("\u2028", "\\u2028")
    with slot:
        components.html(_SPEAK_JS % {"data": payload}, height=40 if show else 0)


# ------------------------------------------------------------ cached resources
@st.cache_resource
def get_client():
    import ollama

    return ollama.Client(host=config.OLLAMA_HOST)


def installed_models():
    """Names of the models downloaded in Ollama, or None if Ollama isn't running."""
    try:
        resp = get_client().list()
    except Exception:
        return None
    items = getattr(resp, "models", None)
    if items is None:
        items = resp.get("models", []) if isinstance(resp, dict) else []
    names = []
    for m in items:
        name = (m.get("model") or m.get("name")) if isinstance(m, dict) else getattr(m, "model", None)
        if name and "embed" not in name:
            names.append(name)
    return names


@st.cache_resource(show_spinner="Waking up Jarvis (loading the model into memory)...")
def warm_up(model):
    """Load the model once so the first answer is fast. Returns True if think=False works."""
    probe = dict(model=model, messages=[{"role": "user", "content": "hi"}], keep_alive="60m",
                 options={"num_predict": 1, "num_ctx": config.NUM_CTX})
    try:
        get_client().chat(think=False, **probe)
        return True
    except Exception:
        try:
            get_client().chat(**probe)
        except Exception:
            pass
        return False


@st.cache_resource(show_spinner="Loading speech recognition (first time downloads it)...")
def load_whisper(size):
    from faster_whisper import WhisperModel

    return WhisperModel(size, device="auto", compute_type="int8")


# --------------------------------------------------------------------- helpers
def transcribe(audio_bytes, whisper_size, language):
    model = load_whisper(whisper_size)
    segments, _ = model.transcribe(
        io.BytesIO(audio_bytes),
        language=None if language == "auto" else language,
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    text = " ".join(s.text.strip() for s in segments).strip()
    return "" if normalize(text) in PHANTOMS else text


def pick_default(models):
    """Prefer a model called jarvis (if you created one), then the model from config.py."""
    for wanted in ("jarvis", config.OLLAMA_MODEL):
        for i, name in enumerate(models):
            if name == wanted or name.split(":")[0] == wanted:
                return i
    return 0


def run_turn(user_text, model, think_off, speak, voice_lang, rate, use_web, stt_seconds=None):
    """Answer one question: stream the reply to the screen and speak it sentence by sentence."""
    t0 = time.time()
    turn_id = str(time.time_ns())
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    with st.chat_message("assistant", avatar="🤖"):
        box, info, voice_slot = st.empty(), st.empty(), st.empty()

        context = ""
        if use_web and needs_search(user_text):
            info.caption("Searching the web...")
            context = search_web(user_text)

        history = [{"role": m["role"], "content": m["content"]}
                   for m in st.session_state.messages][-config.MAX_HISTORY_MESSAGES:]
        while history and history[0]["role"] != "user":
            history.pop(0)
        if context:
            history[-1] = {"role": "user", "content":
                           f"{user_text}\n\n[Web search results - use them for up-to-date facts]\n{context}"}

        system = config.SYSTEM_PROMPT + f" Today's date is {datetime.date.today():%A, %d %B %Y}."
        kwargs = dict(
            model=model,
            messages=[{"role": "system", "content": system}] + history,
            stream=True,
            keep_alive="60m",
            options={"num_predict": config.MAX_REPLY_TOKENS, "num_ctx": config.NUM_CTX},
        )
        if think_off:
            kwargs["think"] = False

        flt, truncated, first_word = ReplyFilter(), False, None
        spoken = []

        def speak_new(sentences):
            for s in sentences:
                clean = clean_for_speech(s)
                if clean:
                    spoken.append(clean)
            if speak and sentences:
                browser_say(voice_slot, turn_id, spoken, voice_lang, rate)

        try:
            info.caption("Thinking...")
            for chunk in get_client().chat(**kwargs):
                if chunk_get(chunk, "done_reason") == "length":
                    truncated = True
                tok = chunk["message"]["content"]
                if not tok:
                    continue
                new = flt.feed(tok)
                if flt.text and first_word is None:
                    first_word = time.time() - t0
                if flt.text:
                    box.markdown(flt.text + " ▌")
                speak_new(new)
            speak_new(flt.finish(truncated))
        except Exception as e:
            st.session_state.messages.pop()          # drop the unanswered question
            box.empty()
            info.empty()
            st.error(f"Jarvis could not answer: {e}")
            return

        reply = " ".join(flt.sentences).strip()
        if flt.failed or not reply:
            st.session_state.messages.pop()
            box.empty()
            info.empty()
            if flt.failed:
                st.error("This model spent all its time 'thinking' and never answered. "
                         "Pick a model that doesn't think (like llama3.2:3b) in the sidebar.")
            else:
                st.warning("The model returned an empty answer. Try again or pick another model.")
            return

        box.markdown(reply)
        parts = []
        if stt_seconds is not None:
            parts.append(f"heard you in {stt_seconds:.1f}s")
        if context:
            parts.append("used web search")
        if first_word is not None:
            parts.append(f"first words in {first_word:.1f}s")
        parts.append(f"total {time.time() - t0:.1f}s")
        meta = " · ".join(parts)
        info.caption(meta)
        if flt.hid_reasoning:
            st.warning("This model 'thinks' before answering, which makes it slow. "
                       "For faster replies choose llama3.2:3b (or another non-thinking model).")

        st.session_state.messages.append({"role": "assistant", "content": reply, "meta": meta})


# ------------------------------------------------------------------------- UI
st.title("🤖 Jarvis")
st.caption("Tap the mic and talk, or type. Jarvis answers on screen and out loud.")

models = installed_models()
if models is None:
    st.error("Cannot reach Ollama. Start the Ollama app (or run `ollama serve`) and refresh this page.")
    st.stop()
if not models:
    st.error("No models found. Run `ollama pull llama3.2:3b` in a terminal, then refresh this page.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    model = st.selectbox("AI model", models, index=pick_default(models),
                         help="Use a model that doesn't 'think' (llama3.2:3b, gemma3, qwen2.5). "
                              "Smaller = faster.")
    whisper_size = st.selectbox("Speech recognition", ["tiny", "base", "small"], index=1,
                                help="tiny = fastest, small = most accurate.")
    language_label = st.selectbox("Language", list(LANGUAGES))
    speak = st.toggle("Jarvis speaks replies", value=True)
    rate = st.slider("Voice speed", 0.7, 1.5, 1.0, 0.05)
    use_web = st.toggle("Web search for current facts", value=True,
                        help="Used only for questions like 'who is the prime minister' or 'weather today'.")
    st.divider()
    col1, col2 = st.columns(2)
    test_voice = col1.button("🔊 Test voice")
    clear_chat = col2.button("🗑 Clear")
    test_slot = st.empty()

whisper_lang, voice_lang = LANGUAGES[language_label]

load_whisper(whisper_size)
think_off = warm_up(model)

if "messages" not in st.session_state or clear_chat:
    st.session_state.messages = []
    st.session_state.last_audio = None

if test_voice:
    browser_say(test_slot, f"test-{time.time_ns()}", ["Hello, I am Jarvis. Can you hear me?"],
                voice_lang, rate, show=True)

audio = st.audio_input("🎤 Tap the mic, speak, then tap stop", key="mic")
typed = st.chat_input("...or type your question here")

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🤖" if m["role"] == "assistant" else None):
        st.markdown(m["content"])
        if m.get("meta"):
            st.caption(m["meta"])

pending = None
if audio is not None:
    data = audio.getvalue()
    digest = hashlib.md5(data).hexdigest()
    if digest != st.session_state.get("last_audio"):
        st.session_state.last_audio = digest
        pending = ("voice", data)
if pending is None and typed:
    pending = ("text", typed)

if pending:
    kind, payload = pending
    stt_seconds = None
    if kind == "voice":
        with st.spinner("Listening..."):
            t = time.time()
            text = transcribe(payload, whisper_size, whisper_lang)
            stt_seconds = time.time() - t
    else:
        text = payload.strip()

    if not text:
        st.warning("I didn't catch that. Try again, a little closer to the mic.")
    else:
        run_turn(text, model, think_off, speak, voice_lang, rate, use_web, stt_seconds)
