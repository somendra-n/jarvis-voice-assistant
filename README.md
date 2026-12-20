# Jarvis - Local Voice Assistant

Talk to your computer and get spoken answers back. Jarvis runs **fully on your machine** with [Ollama](https://ollama.com): no API keys, no cloud AI, no subscription.

```
Browser mic -> [faster-whisper: speech -> text] -> [Ollama: text -> reply, streaming]
            -> [browser voice: one sentence at a time] -> your speakers
```

## Features

- **Voice in, voice out**: click the mic, speak, and Jarvis answers aloud sentence by sentence.
- **Local and private**: speech recognition (faster-whisper) and the language model (Ollama) both run on your computer.
- **Streaming replies**: Jarvis starts speaking as soon as the first sentence is written.
- **Optional web search**: current-affairs questions (prime minister, news, weather, scores) are searched first, so answers are not out of date.
- **Multilingual**: English, Hindi, Telugu and more through the language setting and a suitable model.
- **Hides "thinking" text**: reasoning from thinking models is filtered out and never spoken.
- **Timings on every answer**: e.g. `heard you in 0.8s - first words in 1.1s - total 2.4s`.

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/download)
- Chrome or Edge (Edge has the best natural voices)
- A microphone

## Installation

```bash
# 1. Get the code
git clone https://github.com/YOUR_USERNAME/jarvis-voice-assistant.git
cd jarvis-voice-assistant

# 2. Download a model that does not "think"
ollama pull llama3.2:3b

# 3. Create a virtual environment and install packages
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Mac / Linux
pip install -r requirements.txt
```

## Usage

```bash
streamlit run app.py
```

A page opens at <http://localhost:8501>.

1. Click **Test voice** in the sidebar. You should hear Jarvis.
2. Click the mic, speak, then click stop. Or type in the box at the bottom.
3. Jarvis writes the answer on screen and speaks it.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface (start here) |
| `config.py` | Name, personality (`SYSTEM_PROMPT`), default model, limits |
| `text_utils.py` | Cleans model output, hides reasoning, splits sentences |
| `web_search.py` | Optional web search for current facts |
| `Modelfile` | Optional: creates an Ollama model named `jarvis` |
| `voice_ai.py` | Older terminal version |
| `requirements.txt` | Python dependencies |

## Configuration

Edit `config.py`:

| Setting | What it does |
|---|---|
| `OLLAMA_MODEL` | Model used for replies (run `ollama list` to see yours) |
| `SYSTEM_PROMPT` | Jarvis's name and personality |
| `MAX_REPLY_TOKENS` | Shorter value = shorter, faster answers |
| `WHISPER_MODEL` | `tiny`, `base`, `small`, `medium` (bigger = more accurate, slower) |
| `LANGUAGE` | `"en"`, `"hi"`, `"te"` ... or `None` to auto-detect |

### Optional: a model literally named "jarvis"

```bash
ollama create jarvis -f Modelfile
```

It then appears in the sidebar and is selected automatically.

## Making it faster

| What | How |
|---|---|
| Smaller model | `llama3.2:3b`, or `llama3.2:1b` for the fastest replies |
| Faster hearing | Speech model `tiny` or `base` |
| Shorter answers | Lower `MAX_REPLY_TOKENS` in `config.py` |
| Skip web search | Turn it off in the sidebar (saves 1-2 s on current-affairs questions) |
| GPU | Ollama uses an NVIDIA GPU automatically if drivers are installed |

Other good non-thinking models: `gemma3:4b` (best for Hindi/Telugu), `qwen2.5:3b`.

## Troubleshooting

| Problem | Fix |
|---|---|
| "Cannot reach Ollama" | Open the Ollama app, or run `ollama serve`, then refresh |
| "No models found" | `ollama pull llama3.2:3b` |
| Mic button does nothing | Allow the microphone for localhost (padlock icon in the address bar) |
| Answer starts with "Okay, the user said..." | You picked a thinking model. Choose `llama3.2:3b` |
| "I didn't catch that" | Speak closer, or use a bigger speech model (`small`) |
| No sound | Use Chrome or Edge, click **Test voice**, check tab mute and system volume |
| Voice sounds robotic | Use Edge for natural voices |
| Wrong words in Hindi/Telugu | Select the language in the sidebar and use speech model `small` |

## Tech stack

[Streamlit](https://streamlit.io) · [Ollama](https://ollama.com) · [faster-whisper](https://github.com/SYSTRAN/faster-whisper) · [ddgs](https://pypi.org/project/ddgs/) · pyttsx3 / edge-tts

## Contributing

Issues and pull requests are welcome. Fork the repo, create a branch (`git switch -c my-feature`), commit, and open a pull request.

## License

MIT. See [LICENSE](LICENSE).
