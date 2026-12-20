"""Small text helpers (no audio or model dependencies, so they are easy to test)."""
import re

# A sentence ends at . ! ? (or the Hindi danda) followed by whitespace, or at a newline.
_SENTENCE_END = re.compile(r"[.!?\u0964]+[\"')\]]*\s|\n")
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S)
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")


def strip_think(text: str) -> str:
    """Remove finished <think>...</think> blocks that some models emit."""
    return _THINK_BLOCK.sub("", text)


def pop_sentence(buf: str, min_len: int = 12):
    """
    Take the first complete sentence out of `buf`.
    Returns (sentence, rest) or (None, buf) if no complete sentence yet.
    Very short sentences ("Sure!") are merged with the next one so speech sounds smooth.
    """
    for m in _SENTENCE_END.finditer(buf):
        if m.end() >= min_len:
            return buf[: m.end()].strip(), buf[m.end():]
    return None, buf


def clean_for_speech(text: str) -> str:
    """Remove markdown / emojis so the voice doesn't read symbols aloud."""
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)     # [label](url) -> label
    text = re.sub(r"^\s*[-*\u2022]\s+", "", text, flags=re.M)  # bullet markers
    text = re.sub(r"[*_#`>~|]", "", text)
    text = _EMOJI.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize(text: str) -> str:
    """Lowercase and drop punctuation, for matching exit words."""
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


# --------------------------------------------------------------------------------------
# Hiding the model's "thinking" text
# --------------------------------------------------------------------------------------
# Some models (e.g. the "thinking" versions of Qwen3) write out their reasoning first and
# then a closing </think> tag, often WITHOUT an opening <think> tag. Without protection the
# reasoning gets read aloud as if it were the answer.
_REASONING_OPENERS = (
    "okay, the user", "okay, let me", "okay, so", "ok, the user", "hmm", "alright, the user",
    "the user ", "let me think", "first, i ", "wait, ",
)


def chunk_get(chunk, key):
    """Read a field from an Ollama stream chunk (works for objects and dicts)."""
    try:
        return chunk[key]
    except Exception:
        return getattr(chunk, key, None)


class ReplyFilter:
    """
    Turns a stream of tokens into clean, speakable sentences.

        f = ReplyFilter()
        for token in stream:
            for sentence in f.feed(token): speak(sentence)
        for sentence in f.finish(truncated): speak(sentence)

    - removes <think>...</think> blocks, and text before a lone </think>
    - holds back text that looks like reasoning until the answer starts
    - f.hid_reasoning is True if any reasoning was hidden
    - f.failed is True if the model ran out of tokens while still reasoning
    """

    def __init__(self):
        self.buf = ""
        self.state = "start"       # start -> answer | hold (looks like reasoning) | think_tag
        self.sentences = []
        self.hid_reasoning = False
        self.failed = False

    @property
    def text(self):
        """Everything that is safe to show so far."""
        if self.state in ("start", "hold", "think_tag"):
            return " ".join(self.sentences)
        return " ".join(self.sentences + [self.buf.strip()]).strip()

    def feed(self, token):
        self.buf += token
        if "</think>" in self.buf:               # reasoning is over, even if <think> was never seen
            self.buf = self.buf.split("</think>", 1)[1].lstrip()
            self.state = "answer"
            self.hid_reasoning = True
        if "<think>" in self.buf:                # inside a reasoning block: wait for its end
            self.state = "think_tag"
            self.hid_reasoning = True
            return []
        if self.state == "start":
            head = self.buf.lstrip().lower()
            if len(head) < 20:
                return []
            self.state = "hold" if head.startswith(_REASONING_OPENERS) else "answer"
        if self.state == "hold":
            self.hid_reasoning = True
            return []
        out = []
        while True:
            sentence, self.buf = pop_sentence(self.buf)
            if sentence is None:
                break
            self.sentences.append(sentence)
            out.append(sentence)
        return out

    def finish(self, truncated=False):
        """Call when the stream ends. Returns any last words still waiting."""
        if self.state == "think_tag":
            return []
        if self.state == "hold":
            if truncated:                        # cut off while still reasoning: no answer exists
                self.failed = True
                return []
            self.hid_reasoning = False           # it was a normal answer that only looked like reasoning
        self.state = "answer"
        tail = self.buf.strip()
        self.buf = ""
        if tail:
            self.sentences.append(tail)
            return [tail]
        return []
