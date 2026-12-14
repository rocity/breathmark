r"""Voice markup: a small, strict tag language for lines that a TTS engine will read.

    [excited]She does it [exaggerated]perfectly[/exaggerated]![/excited]
    [sigh] So the buyer backed out again. [pause 600ms] Third time this month.
    Tap {GCash|gee-cash} to pay.

emotion        [calm] [excited] ...  [/x]   a whole line or part of it; emotions never nest in each other
style          [emphasis] [slow] ... [/x]   inline spans, may nest in emotions and in other styles
event          [laugh] [sigh] ...           no closing tag
pause          [pause 400ms] [pause 1.5s]   50 ms to 5 s
pronunciation  {written|spoken}             the written form is shown, the spoken form is voiced
literals       \[ \] \{ \}

`parse` returns a ParsedLine or raises MarkupError with every problem and its column, so a person (or an LLM writing
the script) can fix a line in one go. The tag names are yours to change: see `Tags`.
"""
from __future__ import annotations

import difflib
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field

PAUSE_MIN_MS, PAUSE_MAX_MS = 50, 5000
LONG_LINE_WORDS = 60

_TAG = re.compile(r"\[(/?)([A-Za-z_][\w-]*)(?:\s+([^\]]*))?\]")
_PAUSE_ARG = re.compile(r"^(\d+(?:\.\d+)?)\s*(ms|s)$")
_WORD = re.compile(r"[0-9]+(?:[.,][0-9]+)*%?|[^\W\d_]+(?:['’][^\W\d_]+)*")


@dataclass(frozen=True)
class Tags:
    """The tag names a script may use. Names are lowercase; "pause" is reserved."""
    emotions: tuple[str, ...] = ("calm", "excited", "serious", "empathetic", "disappointed", "curious", "amused")
    styles: tuple[str, ...] = ("exaggerated", "emphasis", "whisper", "slow", "fast")
    events: tuple[str, ...] = ("laugh", "chuckle", "sigh", "breath")
    neutral: str = "calm"           # the emotion of a line without emotion tags

    def __post_init__(self):
        names = self.all
        if len(set(names)) != len(names):
            raise ValueError("a tag name may be used once, and 'pause' is reserved")
        if any(n != n.lower() for n in names):
            raise ValueError("tag names must be lowercase")

    @property
    def all(self) -> tuple[str, ...]:
        return (*self.emotions, *self.styles, *self.events, "pause")


DEFAULT_TAGS = Tags()


@dataclass(frozen=True)
class Pace:
    """How fast the voice reads, for `estimate_seconds`. Measure your own voice for better estimates."""
    neutral_wpm: float = 140.0
    expressive_wpm: float = 160.0
    style_rate: Mapping[str, float] = field(        # multiplier on words per minute
        default_factory=lambda: {"slow": 0.8, "fast": 1.2, "whisper": 0.95})
    event_seconds: Mapping[str, float] = field(
        default_factory=lambda: {"laugh": 0.7, "chuckle": 0.4, "sigh": 0.6, "breath": 0.3})
    default_event_seconds: float = 0.5


DEFAULT_PACE = Pace()


# ---------------------------------------------------------------- results
@dataclass
class Issue:
    col: int            # 1-based column in the raw text
    message: str

    def __str__(self):
        return f"col {self.col}: {self.message}"


class MarkupError(ValueError):
    def __init__(self, issues: list[Issue], text: str = ""):
        self.issues = issues
        self.text = text
        super().__init__("; ".join(str(i) for i in issues))

    def to_dict(self) -> dict:
        return {"errors": [asdict(i) for i in self.issues]}


@dataclass
class Text:
    text: str                       # written form
    spoken: str                     # what the TTS should say
    emotion: str | None = None      # the emotion span it sits in, None outside one
    styles: list[str] = field(default_factory=list)
    kind: str = "text"


@dataclass
class Event:
    name: str
    kind: str = "event"


@dataclass
class Pause:
    ms: int
    kind: str = "pause"


@dataclass
class ParsedLine:
    raw: str
    plain: str                      # written text, tags removed
    spoken: str                     # spoken text, tags removed, pronunciation applied
    items: list                     # Text | Event | Pause, in order
    line_emotion: str | None        # emotion of the whole line; None if it changes mid-line
    emotions: list[str]             # every emotion tag used, in order of first use
    warnings: list[str] = field(default_factory=list)
    neutral: str = "calm"           # what untagged text is read as

    @property
    def words(self) -> int:
        return count_words(self.spoken)

    def segments(self) -> list[dict]:
        """What to render, in order: {"kind": "speech", "text", "spoken", "emotion", "styles"},
        {"kind": "event", "name"} and {"kind": "silence", "ms"}. `check` and `fix` take this list too, so they know
        which pauses you asked for."""
        out: list[dict] = []
        for x in self.items:
            if isinstance(x, Pause):
                out.append({"kind": "silence", "ms": x.ms})
            elif isinstance(x, Event):
                out.append({"kind": "event", "name": x.name})
            elif x.text.strip():
                out.append({"kind": "speech", "text": x.text.strip(), "spoken": x.spoken.strip(),
                            "emotion": x.emotion or self.neutral, "styles": list(x.styles)})
        return out

    def to_dict(self) -> dict:
        return {**asdict(self), "words": self.words}


# ---------------------------------------------------------------- parser
def _suggest(name: str, tags: Tags) -> str:
    near = difflib.get_close_matches(name.lower(), tags.all, n=1, cutoff=0.6)
    return f" Did you mean [{near[0]}]?" if near else ""


def parse(text: str, tags: Tags = DEFAULT_TAGS) -> ParsedLine:
    issues: list[Issue] = []
    items: list = []
    stack: list[list] = []          # [tag, col, text chunks seen while open]
    buf_w: list[str] = []
    buf_s: list[str] = []
    ignore_close: list[str] = []    # closers whose opener was already reported, so they add no second error

    def emotion_now():
        return next((e[0] for e in reversed(stack) if e[0] in tags.emotions), None)

    def flush():
        w, s = "".join(buf_w), "".join(buf_s)
        buf_w.clear()
        buf_s.clear()
        if w:
            for e in stack:
                e[2].append(w)
            styles = [e[0] for e in stack if e[0] in tags.styles]
            prev = items[-1] if items else None
            if isinstance(prev, Text) and prev.emotion == emotion_now() and prev.styles == styles:
                prev.text += w
                prev.spoken += s
            else:
                items.append(Text(w, s, emotion_now(), styles))

    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "\\" and i + 1 < n and text[i + 1] in "[]{}":
            buf_w.append(text[i + 1])
            buf_s.append(text[i + 1])
            i += 2
            continue
        if c == "[":
            m = _TAG.match(text, i)
            if not m:
                end = text.find("]", i)
                issues.append(Issue(i + 1, "unreadable tag" + (f" '{text[i:end + 1]}'" if end > 0 else
                                    ": '[' is never closed (write \\[ for a literal bracket)")))
                i = end + 1 if end > 0 else n
                continue
            closing, name, arg = m.group(1) == "/", m.group(2), m.group(3)
            col = i + 1
            i = m.end()
            if name != name.lower():
                issues.append(Issue(col, f"tags are lowercase: write [{'/' if closing else ''}{name.lower()}]"))
                name = name.lower()
            if name not in tags.all:
                if closing and name in ignore_close:
                    ignore_close.remove(name)
                    continue
                issues.append(Issue(col, f"unknown tag [{'/' if closing else ''}{name}].{_suggest(name, tags)} "
                                         f"Known: {', '.join(tags.all)}"))
                if not closing:
                    ignore_close.append(name)
                continue
            if name == "pause":
                if closing:
                    issues.append(Issue(col, "[pause] has no closing tag"))
                    continue
                pm = _PAUSE_ARG.match((arg or "").strip())
                if not pm:
                    issues.append(Issue(col, "pause needs a length, e.g. [pause 400ms] or [pause 1.5s]"))
                    continue
                ms = round(float(pm.group(1)) * (1000 if pm.group(2) == "s" else 1))
                if not PAUSE_MIN_MS <= ms <= PAUSE_MAX_MS:
                    issues.append(Issue(col, f"pause {ms} ms is out of range ({PAUSE_MIN_MS}-{PAUSE_MAX_MS} ms)"))
                    continue
                flush()
                items.append(Pause(ms))
                continue
            if arg:
                issues.append(Issue(col, f"[{name}] takes no arguments"))
            if name in tags.events:
                if closing:
                    issues.append(Issue(col, f"[{name}] is an event and has no closing tag; write [{name}] once"))
                else:
                    flush()
                    items.append(Event(name))
                continue
            # span tags
            flush()
            if not closing:
                if any(e[0] == name for e in stack):
                    issues.append(Issue(col, f"[{name}] is already open; spans of the same tag cannot nest"))
                    ignore_close.append(name)
                    continue
                if name in tags.emotions and emotion_now():
                    issues.append(Issue(col, f"emotion [{name}] inside [{emotion_now()}]: close "
                                             f"[/{emotion_now()}] first (emotions cannot nest)"))
                    ignore_close.append(name)
                    continue
                stack.append([name, col, []])
            else:
                if name in ignore_close and (not stack or stack[-1][0] != name):
                    ignore_close.remove(name)
                    continue
                if all(e[0] != name for e in stack):
                    issues.append(Issue(col, f"[/{name}] closes nothing: no [{name}] is open"))
                    continue
                top, top_col, _ = stack[-1]
                if top != name:
                    issues.append(Issue(col, f"overlapping spans: [/{name}] closes while [{top}] "
                                             f"(col {top_col}) is still open; close [/{top}] first"))
                    while stack and stack[-1][0] != name:
                        ignore_close.append(stack.pop()[0])
                _, open_col, seen = stack.pop()
                if not "".join(seen).strip():
                    issues.append(Issue(open_col, f"[{name}] span is empty"))
            continue
        if c == "{":
            end = text.find("}", i)
            if end < 0:
                issues.append(Issue(i + 1, "'{' is never closed: pronunciation is {written|spoken}"))
                i = n
                continue
            inner = text[i + 1:end]
            if "{" in inner or "[" in inner:
                issues.append(Issue(i + 1, "no tags or braces inside a pronunciation hint"))
            elif inner.count("|") != 1 or not all(p.strip() for p in inner.split("|")):
                issues.append(Issue(i + 1, f"pronunciation '{{{inner}}}' must be {{written|spoken}}"))
            else:
                w, s = inner.split("|")
                buf_w.append(w)
                buf_s.append(s)
            i = end + 1
            continue
        if c in "]}":
            issues.append(Issue(i + 1, f"stray '{c}' (write \\{c} for a literal one)"))
            i += 1
            continue
        buf_w.append(c)
        buf_s.append(c)
        i += 1
    flush()
    for name, col, _ in stack:
        issues.append(Issue(col, f"[{name}] is never closed: add [/{name}]"))
    if not issues and not any(isinstance(x, Text) and x.text.strip() for x in items):
        issues.append(Issue(1, "line has no spoken text"))
    if issues:
        raise MarkupError(sorted(issues, key=lambda x: x.col), text)

    for x in items:     # normalise whitespace inside segments, keep a single space at joins
        if isinstance(x, Text):
            x.text = re.sub(r"\s+", " ", x.text)
            x.spoken = re.sub(r"\s+", " ", x.spoken)
    plain = re.sub(r"\s+", " ", "".join(x.text for x in items if isinstance(x, Text))).strip()
    spoken = re.sub(r"\s+", " ", "".join(x.spoken for x in items if isinstance(x, Text))).strip()

    texts = [x for x in items if isinstance(x, Text) and x.text.strip()]
    emotions = list(dict.fromkeys(x.emotion for x in texts if x.emotion))
    heard = list(dict.fromkeys(x.emotion or tags.neutral for x in texts))
    line_emotion = heard[0] if len(heard) == 1 else None
    warnings = []
    if line_emotion is None:
        warnings.append("emotion changes mid-line (" + " -> ".join(heard) + "): render it in parts")
    if count_words(spoken) > LONG_LINE_WORDS:
        warnings.append(f"long line ({count_words(spoken)} words): splitting it gives a steadier delivery")
    return ParsedLine(text, plain, spoken, items, line_emotion, emotions, warnings, tags.neutral)


def validate(text: str, tags: Tags = DEFAULT_TAGS) -> list[Issue]:
    """[] when the line is valid, else every issue found."""
    try:
        parse(text, tags)
        return []
    except MarkupError as e:
        return e.issues


# ---------------------------------------------------------------- timing
def count_words(text: str) -> int:
    """Spoken words: hyphenated compounds count per part, "15%" counts as two ("fifteen percent")."""
    return sum(2 if w.endswith("%") else 1 for w in _WORD.findall(text.replace("-", " ")))


def estimate_seconds(line: ParsedLine | str, pace: Pace = DEFAULT_PACE) -> float:
    """Expected spoken length: words at the voice's pace, plus pauses and events."""
    if isinstance(line, str):
        line = parse(line)
    secs = 0.0
    for x in line.items:
        if isinstance(x, Pause):
            secs += x.ms / 1000
        elif isinstance(x, Event):
            secs += pace.event_seconds.get(x.name, pace.default_event_seconds)
        else:
            wpm = pace.neutral_wpm if (x.emotion or line.neutral) == line.neutral else pace.expressive_wpm
            for s in x.styles:
                wpm *= pace.style_rate.get(s, 1.0)
            secs += count_words(x.spoken) / (wpm / 60)
    return secs
