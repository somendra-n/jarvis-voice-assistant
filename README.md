# Jarvis - local voice assistant

You talk -> Jarvis listens -> a local AI model thinks -> Jarvis answers out loud.
Runs on your computer with Ollama. No API keys.

```
Browser mic -> [faster-whisper: speech -> text] -> [Ollama: text -> reply, streaming]
            -> [your browser's voice: one sentence at a time] -> your speakers
```

## Files

| File | What it does |
|---|---|
| `app.py` | **The Streamlit interface** (start here) |
| `web_search.py` | Optional web search for current facts (prime minister, weather, news) |
| `config.py` | Jarvis's name and personality (`SYSTEM_PROMPT`), default model, limits |
| `Modelfile` | Optional: creates an Ollama model literally named `jarvis` |
| `text_utils.py` | Cleans the AI's text (hides "thinking" text, splits sentences) |
| `voice_ai.py` | Older terminal version |

## Setup (once)

1. Install Python 3.10+ and Ollama (https://ollama.com/download).
2. Download a model that does **not** "think":
   ```bash
   ollama pull llama3.2:3b
   ```
3. In this folder:
   ```bash
   python -m venv venv
   venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
   pip install -r requirements.txt
   ```

## Run

```bash
streamlit run app.py
```

A page opens at http://localhost:8501. Use **Chrome or Edge**.

1. Click **Test voice** in the sidebar. You should hear Jarvis, and the sidebar shows which voice was used.
2. Click the mic, speak, click stop. Or type in the box at the bottom.
3. Jarvis writes the answer on screen and speaks it sentence by sentence.

The voice is spoken by your browser, so it uses your normal speakers and needs no audio setup.
In Edge you get the best (natural) voices.

Under each answer you will see timings like `heard you in 0.8s - first words in 1.1s - total 2.4s`.

## Why Jarvis used to read out its thinking

Some models (for example the "thinking" versions of Qwen3, such as the one `qwen3:4b` can point to) write
out their reasoning first ("Okay, the user said...") and only then answer. That is slow, and the
reasoning used to get spoken. Two fixes are built in:

1. The app hides reasoning text, and warns you if the model does it.
2. The default model is now `llama3.2:3b`, which answers directly.

Other good non-thinking models: `llama3.2:1b` (fastest), `gemma3:4b` (best for Hindi/Telugu), `qwen2.5:3b`.

## Name it "Jarvis" inside Ollama (optional)

The app already makes any model answer as Jarvis. To also create a model called `jarvis`:

```bash
ollama create jarvis -f Modelfile
```

It then appears in the sidebar and is selected automatically.

## Making it faster

| What | How |
|---|---|
| Biggest win: a non-thinking, smaller model | `llama3.2:3b`, or `llama3.2:1b` for the fastest replies |
| Faster hearing | Speech recognition `tiny` (less accurate) or `base` |
| Shorter answers | Lower `MAX_REPLY_TOKENS` in `config.py` |
| Skip web search | Turn it off in the sidebar. It adds about 1-2 s on questions like "who is the PM" |
| GPU | Ollama uses an NVIDIA GPU automatically if drivers are installed |

Already built in: replies stream, each sentence is spoken the moment it is written, the model
stays loaded in memory, and the context window is kept small.

## Current facts

Local models only know what they learned before training, so "who is the prime minister" can be out
of date. With **Web search** on, questions that look like current affairs (prime minister, president,
news, weather, price, score...) are searched first and the results are given to the model.
The caption under the answer says `used web search`.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Cannot reach Ollama" | Open the Ollama app, or run `ollama serve`, then refresh |
| "No models found" | `ollama pull llama3.2:3b` |
| Mic button does nothing | Allow the microphone for localhost in the browser (padlock icon in the address bar) |
| Answer shows "Okay, the user said..." | You picked a thinking model. Choose `llama3.2:3b` in the sidebar |
| "I didn't catch that" | Speak closer, or use a bigger speech model (`small`) |
| No sound from Jarvis | Use Chrome or Edge, click Test voice, check the browser tab isn't muted and the system volume. The sidebar tells you how many voices the browser found |
| Voice is robotic | Edge has the best voices (natural ones). Chrome uses the system voices |
| Wrong words in Hindi/Telugu | Pick the language in the sidebar and use speech model `small` |
| Slow | See "Making it faster" |
