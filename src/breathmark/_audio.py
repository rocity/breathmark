"""Shared by the rhythm check and the pause repair: silence detection and matching written words to heard words."""
from __future__ import annotations

import difflib
import re
from collections.abc import Iterable, Sequence

import numpy as np

Word = tuple[str, float, float]     # (word, start_s, end_s)

CLOSERS = "\"'”’)]"                 # skipped when looking for the punctuation mark at a word's end
QUIET_DB = -38.0                    # true silence, relative to the take's peak
SOFT_DB = -30.0                     # a dip that already sounds like a pause (breath, room tone)
WINDOW_S = 0.12                     # look this far past Whisper's word edges for the silence between two words


def norm(word: str) -> str:
    return re.sub(r"[^\w]", "", word.lower())


def to_mono(y: np.ndarray) -> np.ndarray:
    """(samples,) or (samples, channels) float audio to (samples,)."""
    y = np.asarray(y)
    if not np.issubdtype(y.dtype, np.floating):
        raise TypeError(f"audio must be float in [-1, 1], got {y.dtype} (for int16: y.astype('float32') / 32768)")
    if y.ndim == 1:
        return y
    if y.ndim == 2 and y.shape[1] <= 8:
        return y.mean(axis=1)
    raise ValueError(f"audio must have shape (samples,) or (samples, channels), got {y.shape}")


def quiet_runs(mono: np.ndarray, sr: int, db: float = QUIET_DB) -> list[tuple[float, float]]:
    """Silent stretches (start_s, end_s) of at least 30 ms: 5 ms frames whose peak is `db` under the take's peak."""
    hop = max(1, int(sr * 0.005))
    n = len(mono) // hop
    if n == 0:
        return []
    hop_s = hop / sr                # not exactly 5 ms at 22.05 or 44.1 kHz; a rounded value would drift
    frames = np.abs(mono[: n * hop]).reshape(n, hop).max(axis=1)
    quiet = 20 * np.log10(frames / (frames.max() or 1.0) + 1e-9) < db
    runs, start = [], None
    for f, q in enumerate(np.append(quiet, False)):
        if q and start is None:
            start = f
        elif not q and start is not None:
            if (f - start) * hop_s >= 0.03 - 1e-9:
                runs.append((start * hop_s, f * hop_s))
            start = None
    return runs


def match_words(written: Sequence[str], heard: Sequence[Word]) -> dict[int, int]:
    """{index of a written word: index of the heard word that matches it}."""
    sm = difflib.SequenceMatcher(a=[norm(w) for w in written], b=[norm(w[0]) for w in heard], autojunk=False)
    return {a + k: b + k for a, b, n in sm.get_matching_blocks() for k in range(n)}


def asked_pauses(segments: Iterable[dict] | None, written: Sequence[str]) -> set[int]:
    """Indexes of the written words that are followed by a pause you asked for (a "silence" segment)."""
    out: set[int] = set()
    cursor = 0
    said: list[str] = []            # the words since the last pause
    for sg in segments or []:
        if sg.get("kind") == "speech":
            said += [w for w in sg.get("text", "").split() if norm(w)]      # a lone "!" after a tag is not a word
        elif sg.get("kind") == "silence" and said:
            last, guess = norm(said[-1]), cursor + len(said) - 1
            near = [i for i in range(max(0, guess - 4), min(len(written), guess + 5)) if norm(written[i]) == last]
            at = min(near, key=lambda i: abs(i - guess)) if near else None
            if at is not None:
                out.add(at)
            cursor, said = (guess if at is None else at) + 1, []
    return out


def words_from_whisper(result) -> list[Word]:
    """Word timings from an openai-whisper result (word_timestamps=True), faster-whisper segments, a list of
    {"word", "start", "end"}, or a list of (word, start, end)."""
    def get(x, key):
        return x.get(key) if isinstance(x, dict) else getattr(x, key, None)

    if isinstance(result, dict):
        result = result["segments"] if "segments" in result else result["words"]
    out: list[Word] = []
    for x in result:
        if get(x, "word") is not None:
            out.append((get(x, "word").strip(), float(get(x, "start")), float(get(x, "end"))))
        elif get(x, "words") is not None:
            out += words_from_whisper(get(x, "words"))
        elif isinstance(x, (tuple, list)) and len(x) == 3:
            out.append((str(x[0]).strip(), float(x[1]), float(x[2])))
        else:
            raise ValueError("no word timings in this result: transcribe with word_timestamps=True")
    return out
