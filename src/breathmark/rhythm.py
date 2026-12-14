"""Rhythm check: find takes that say the right words but read the sentence unnaturally, so you can render them again.

Whisper's word edges drift into pauses, so they only say *which* words a silence sits between. The silences
themselves are measured in the audio.

mid_pause  a clear pause between two words with no punctuation and no [pause] between them
run_on     no pause at all where one sentence ends and the next starts
drag       one word held far longer than the take's own pace for a word that size
rate       the whole take is far faster or slower than normal speech (characters per voiced second)
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np

from ._audio import CLOSERS, SOFT_DB, WINDOW_S, Word, asked_pauses, match_words, norm, quiet_runs, to_mono

PAUSE_CHARS = set(",.;:!?…—–-")
SENTENCE_END = set(".!?…")


@dataclass(frozen=True)
class RhythmLimits:
    """Thresholds. The defaults were calibrated on narration from a few cloned voices, where the takes picked by ear
    had a median of 17 characters per second. Calibrate on your own good takes if your voice is far from that."""
    mid_pause_s: float = 0.35
    run_on_s: float = 0.02
    drag_ratio: float = 3.0         # against the take's median voiced time per character
    drag_min_s: float = 0.7         # short words have noisy timings
    min_chars_per_s: float = 9.5
    max_chars_per_s: float = 25.5
    min_matched: float = 0.6        # with fewer of the words found, the take said something else: not checked


DEFAULT_LIMITS = RhythmLimits()


@dataclass
class RhythmReport:
    checked: bool                   # False: no words, no audio, or too few of the written words were heard
    matched: float = 0.0            # share of the written words found in the take
    chars_per_s: float | None = None
    mid_pauses: list[dict] = field(default_factory=list)
    run_ons: list[dict] = field(default_factory=list)
    drags: list[dict] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Checked, and nothing found."""
        return self.checked and not self.issues

    def to_dict(self) -> dict:
        return {"ok": self.ok, **asdict(self)}


def _spelled_long(word: str) -> bool:
    """Numbers ("2012") and acronyms ("HMO") are spoken much longer than their written length."""
    core = re.sub(r"[^\w]", "", word)
    return any(ch.isdigit() for ch in core) or sum(ch.isupper() for ch in core) >= 2


def _gap(runs, a: float, b: float) -> float:
    """The longest silence in the stretch between two words."""
    lo, hi = a - WINDOW_S, b + WINDOW_S
    return max((min(e, hi) - max(s, lo) for s, e in runs if e > lo and s < hi), default=0.0)


def _voiced(runs, s: float, e: float) -> float:
    return max(0.0, (e - s) - sum(max(0.0, min(e, b) - max(s, a)) for a, b in runs))


def check(text: str, words: Sequence[Word], y: np.ndarray, sr: int, segments: Iterable[dict] | None = None,
          limits: RhythmLimits = DEFAULT_LIMITS) -> RhythmReport:
    """Check one take. text: the written words (ParsedLine.plain). words: Whisper's [(word, start_s, end_s)] for the
    same audio. segments: ParsedLine.segments(), so the pauses you asked for are not flagged."""
    written, y = text.split(), to_mono(y)
    if not written or not words or not len(y):
        return RhythmReport(checked=False)
    heard = match_words(written, words)
    share = len(heard) / len(written)
    if share < limits.min_matched:
        return RhythmReport(checked=False, matched=round(share, 2))
    hard, soft = quiet_runs(y, sr), quiet_runs(y, sr, SOFT_DB)
    asked = asked_pauses(segments, written)

    mid, run_on = [], []
    for i in range(len(written) - 1):
        j = heard.get(i)
        if j is None or heard.get(i + 1) != j + 1 or i in asked:
            continue
        mark = written[i].rstrip(CLOSERS)[-1:]
        end, start = words[j][2], words[j + 1][1]
        where = dict(after=written[i], before=written[i + 1])
        gap, dip = _gap(hard, end, start), _gap(soft, end, start)
        if mark not in PAUSE_CHARS and gap >= limits.mid_pause_s:
            mid.append(dict(where, gap_s=round(gap, 2)))
        if mark in SENTENCE_END and dip < limits.run_on_s:
            run_on.append(dict(where, gap_s=round(dip, 2)))

    # pace: voiced time per character. The last word is left out of drags: Whisper stretches its end to the end of
    # the audio.
    per_word = [(i, j, len(norm(written[i])), _voiced(hard, words[j][1], words[j][2]))
                for i, j in sorted(heard.items()) if norm(written[i])]
    voiced_s = _voiced(hard, words[0][1], words[-1][2])
    cps = sum(c for _, _, c, _ in per_word) / voiced_s if voiced_s > 0.3 else None
    rates = [v / c for _, _, c, v in per_word if v > 0]
    per_char = float(np.median(rates)) if rates else 0.0
    drags = []
    for i, j, c, v in per_word:
        if j == len(words) - 1 or per_char <= 0 or _spelled_long(written[i]):
            continue
        if v >= limits.drag_min_s and v / (per_char * c) >= limits.drag_ratio:
            drags.append(dict(word=written[i], voiced_s=round(v, 2), ratio=round(v / (per_char * c), 1)))

    issues = [f"pause between '{m['after']}' and '{m['before']}' ({m['gap_s']:.2f} s)" for m in mid]
    issues += [f"no pause after '{r['after']}'" for r in run_on]
    issues += [f"'{d['word']}' dragged ({d['voiced_s']:.2f} s)" for d in drags]
    # short lines give a noisy pace; numbers and acronyms are said far longer than they are written
    if len(written) >= 6 and cps is not None and not any(_spelled_long(w) for w in written):
        if cps > limits.max_chars_per_s:
            issues.append(f"too fast ({cps:.1f} chars/s)")
        elif cps < limits.min_chars_per_s:
            issues.append(f"too slow ({cps:.1f} chars/s)")
    return RhythmReport(True, round(share, 2), round(cps, 2) if cps else None, mid, run_on, drags, issues)
