from types import SimpleNamespace

import numpy as np
import pytest

from breathmark import RhythmLimits, check, parse, words_from_whisper

SR = 16000
TEXT = "Most people waited, watched, and only bought late. Then it fell."
NATURAL = [("Most", .25, .05), ("people", .3, .05), ("waited,", .35, .25), ("watched,", .35, .25), ("and", .15, .05),
           ("only", .25, .05), ("bought", .3, .05), ("late.", .35, .5), ("Then", .25, .05), ("it", .1, .05),
           ("fell.", .3, 0)]


def changed(**words):
    """NATURAL with some words' (voiced_s, pause_after_s) replaced."""
    return [(w, *words.get(w.strip(".,"), (d, p))) for w, d, p in NATURAL]


@pytest.fixture
def run(take):
    def _run(plan, text=TEXT, segments=None, sr=SR, **limits):
        y, words = take(plan, sr)
        return check(text, words, y, sr, segments, RhythmLimits(**limits))
    return _run


@pytest.mark.parametrize("sr", [16000, 22050, 24000, 44100, 48000])
def test_natural_take_passes(run, sr):
    r = run(NATURAL, sr=sr)
    assert r.ok and r.matched == 1.0


def test_silences_do_not_drift_late_in_a_long_take(take):
    """At 22.05 kHz a 5 ms frame is 110 samples, not 110.25: assuming 5 ms puts a pause 136 ms off after a minute."""
    from breathmark._audio import quiet_runs
    y, words = take([("word", 60, .5), ("end", .3, 0)], 22050)
    s, e = quiet_runs(y, 22050)[-1]
    assert s == pytest.approx(60.05, abs=0.01) and e == pytest.approx(60.55, abs=0.01)


def test_pause_mid_phrase_flags(run):
    r = run(changed(only=(.25, .6)))
    assert [m["after"] for m in r.mid_pauses] == ["only"]
    assert not r.ok and "'only' and 'bought'" in r.issues[0]


def test_limits_are_adjustable(run):
    assert run(changed(only=(.25, .6)), mid_pause_s=0.8).ok


def test_long_pause_at_a_comma_is_fine(run):
    assert run(changed(waited=(.35, .8))).ok


def test_a_pause_you_asked_for_is_fine(run):
    line = parse("Tick to one side [pause 400ms] tock to the other and back again.")
    plan = [(w, .25, .5 if w == "side" else .05) for w in line.plain.split()]
    assert run(plan, line.plain, line.segments()).mid_pauses == []
    assert run(plan, line.plain).mid_pauses


def test_an_asked_pause_is_found_after_styled_words(run):
    """Each span is its own segment, and punctuation after a closing tag is a segment without a word."""
    line = parse("She [slow]really[/slow] did [emphasis]this[/emphasis], [pause 500ms] "
                 "and [slow]that[/slow] [pause 500ms] again and again.")
    plan = [(w, .25, .6 if w in ("this,", "that") else .05) for w in line.plain.split()]
    assert run(plan, line.plain, line.segments()).mid_pauses == []


def test_sentences_run_together_flag(run):
    assert [x["after"] for x in run(changed(late=(.35, 0.0))).run_ons] == ["late."]


def test_dragged_word_flags_but_not_the_last_word(run):
    assert [d["word"] for d in run(changed(**{"and": (1.2, .05)})).drags] == ["and"]
    assert run(changed(fell=(1.5, 0))).drags == []


def test_rate_out_of_range_flags(run):
    assert any("too slow" in i for i in run([(w, d * 3, p) for w, d, p in NATURAL]).issues)
    assert any("too fast" in i for i in run([(w, d / 2, p) for w, d, p in NATURAL]).issues)


def test_wrong_words_are_not_checked(run):
    r = run([("Something", .3, .05), ("else", .3, .6), ("entirely.", .4, 0)])
    assert not r.checked and not r.ok and r.issues == []


def test_empty_input_is_not_checked():
    assert not check("", [], np.zeros(0, np.float32), SR).checked


def test_integer_audio_is_refused():
    with pytest.raises(TypeError, match="32768"):
        check("Hi.", [("Hi.", 0, .5)], np.zeros(SR, np.int16), SR)


def test_word_timings_from_every_source():
    want = [("Hi", 0.0, 0.2), ("you.", 0.3, 0.6)]
    dicts = [{"word": " Hi", "start": 0.0, "end": 0.2}, {"word": " you.", "start": 0.3, "end": 0.6}]
    assert words_from_whisper({"text": "Hi you.", "segments": [{"words": dicts[:1]}, {"words": dicts[1:]}]}) == want
    assert words_from_whisper(dicts) == want
    assert words_from_whisper([list(w) for w in want]) == want
    segs = (SimpleNamespace(words=[SimpleNamespace(**d)]) for d in dicts)       # faster-whisper yields segments
    assert words_from_whisper(segs) == want
    with pytest.raises(ValueError, match="word_timestamps"):
        words_from_whisper({"segments": [{"text": "Hi you."}]})
