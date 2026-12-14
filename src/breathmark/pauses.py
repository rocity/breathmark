"""Pause repair: TTS models rush through punctuation. This lengthens the silence a take already has there, using the
take's own room tone, so the performance itself is untouched.

Sentence marks are topped up to a minimum pause, commas are stretched by a factor. Two things are left alone: the
pauses you asked for, and boundaries with no silence at all. Those have no safe place to cut; the rhythm check reports
them as run-ons, so render that take again.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from ._audio import CLOSERS, SOFT_DB, WINDOW_S, Word, asked_pauses, match_words, quiet_runs, to_mono

_TONE_S = 0.06          # the quietest stretch of this length inside the gap is the room tone that gets tiled
_XFADE_S = 0.005


@dataclass(frozen=True)
class PauseRules:
    minimum_s: Mapping[str, float] = field(
        default_factory=lambda: {"?": 0.55, ".": 0.45, "!": 0.45, ";": 0.35, ":": 0.35})
    comma_stretch: float = 1.5      # 1.0 leaves commas alone
    comma_max_s: float = 0.35       # a comma pause longer than this is already long enough


DEFAULT_RULES = PauseRules()


@dataclass
class Insert:
    at: int                         # sample index in the original take
    samples: int                    # how many samples to add there
    tone: np.ndarray                # room tone to fill them with


def _quietest(y: np.ndarray, sr: int) -> np.ndarray:
    """The quietest _TONE_S window of a gap (room tone without breath)."""
    w = max(1, min(len(y), int(_TONE_S * sr)))
    if len(y) <= w:
        return y.copy()
    at = min(range(0, len(y) - w + 1, max(1, w // 4)), key=lambda s: float(np.mean(y[s:s + w] ** 2)))
    return y[at:at + w].copy()


def _fill(tone: np.ndarray, n: int, sr: int) -> np.ndarray:
    """n samples of tiled room tone, crossfaded between tiles (no clicks)."""
    if n <= 0 or not len(tone):
        return np.zeros(max(n, 0), np.float32)
    x = max(1, int(_XFADE_S * sr))
    if len(tone) <= 2 * x:
        return np.resize(tone, n).astype(np.float32)
    out, ramp = tone.copy(), np.linspace(0, 1, x, dtype=np.float32)
    while len(out) < n:
        out[-x:] = out[-x:] * ramp[::-1] + tone[:x] * ramp
        out = np.concatenate([out, tone[x:]])
    return out[:n].astype(np.float32)


def plan(text: str, words: Sequence[Word], y: np.ndarray, sr: int, segments: Iterable[dict] | None = None,
         rules: PauseRules = DEFAULT_RULES) -> list[Insert]:
    """Where a take needs more room, and how much. Same arguments as `check`."""
    written, y = text.split(), to_mono(y)
    if not written or not words or not len(y):
        return []
    heard, asked = match_words(written, words), asked_pauses(segments, written)
    hard, soft = quiet_runs(y, sr), quiet_runs(y, sr, SOFT_DB)
    out = []
    for i in range(len(written) - 1):
        j = heard.get(i)
        if j is None or heard.get(i + 1) != j + 1 or i in asked:
            continue
        mark = written[i].rstrip(CLOSERS)[-1:]
        if mark in rules.minimum_s:
            runs = soft
        elif mark == "," and rules.comma_stretch > 1.0:
            runs = hard
        else:
            continue
        lo, hi = words[j][2] - WINDOW_S, words[j + 1][1] + WINDOW_S
        s, e = max(((max(s, lo), min(e, hi)) for s, e in runs if e > lo and s < hi),
                   key=lambda r: r[1] - r[0], default=(0.0, 0.0))
        gap = e - s
        if gap < 0.03:
            continue
        if mark in rules.minimum_s:
            add = rules.minimum_s[mark] - gap
        else:
            add = gap * (rules.comma_stretch - 1.0) if gap <= rules.comma_max_s else 0.0
        if add < 0.02:
            continue
        a, b = int(s * sr), int(e * sr)
        out.append(Insert((a + b) // 2, int(add * sr), _quietest(y[a:b], sr)))
    return out


def apply(y: np.ndarray, sr: int, inserts: Iterable[Insert]) -> np.ndarray:
    """The take with the inserts in place: (samples,) or (samples, channels), same as the input."""
    parts, prev = [], 0
    for x in sorted(inserts, key=lambda x: x.at):
        fill = _fill(x.tone, x.samples, sr).astype(y.dtype)
        parts += [y[prev:x.at], fill if y.ndim == 1 else np.repeat(fill[:, None], y.shape[1], axis=1)]
        prev = x.at
    return np.concatenate([*parts, y[prev:]]) if parts else y


def shift_words(words: Sequence[Word], sr: int, inserts: Iterable[Insert]) -> list[Word]:
    """The word timings after `apply`, for captions. Word edges that had drifted past a cut are pulled back to it."""
    cuts = sorted(((x.at / sr, x.samples / sr) for x in inserts), reverse=True)
    out = []
    for w, s, e in words:
        mid = (s + e) / 2
        for at, add in cuts:        # last cut first, so every cut still sees the original times before it
            if mid >= at:
                s, e = max(s, at) + add, e + add
            else:
                e = min(e, at)
        out.append((w, s, e))
    return out


def fix(text: str, words: Sequence[Word], y: np.ndarray, sr: int, segments: Iterable[dict] | None = None,
        rules: PauseRules = DEFAULT_RULES) -> np.ndarray:
    """`plan` and `apply` in one go: the take with its punctuation pauses lengthened."""
    return apply(y, sr, plan(text, words, y, sr, segments, rules))
