import numpy as np
import pytest

from breathmark import PauseRules, check, fix, parse, pauses

SR = 16000
STAGES = "Stage one. Then two."


def stages(gap):
    return [("Stage", .3, .05), ("one.", .3, gap), ("Then", .3, .05), ("two.", .3, 0)]


@pytest.fixture
def added(take):
    """Seconds of pause that `fix` adds."""
    def _added(text, plan, segments=None, **rules):
        y, words = take(plan, noise=0.0005)
        return (len(fix(text, words, y, SR, segments, PauseRules(**rules))) - len(y)) / SR
    return _added


def test_short_sentence_pause_is_topped_up_to_the_minimum(added):
    assert added(STAGES, stages(.15)) == pytest.approx(.45 - .15, abs=.03)
    assert added(STAGES, stages(.15), minimum_s={".": 1.0}) == pytest.approx(1.0 - .15, abs=.03)


def test_long_enough_pause_is_left_alone(added):
    assert added(STAGES, stages(.7)) == 0


def test_commas_stretch_by_half(added):
    plan = [("One", .3, .05), ("side,", .35, .2), ("then", .3, .05), ("back.", .3, 0)]
    assert added("One side, then back.", plan) == pytest.approx(.1, abs=.03)
    assert added("One side, then back.", plan, comma_stretch=1.0) == 0


def test_asked_pauses_and_run_ons_are_left_alone(added):
    assert added(STAGES, stages(.2), parse("Stage one. [pause 200ms] Then two.").segments()) == 0
    assert added(STAGES, stages(0.0)) == 0


def test_an_asked_pause_after_a_styled_word_is_left_alone(added):
    segments = parse("Stage [emphasis]one[/emphasis]. [pause 200ms] Then two.").segments()
    assert added(STAGES, stages(.2), segments) == 0


def test_the_rest_of_the_take_is_untouched_and_the_tone_is_quiet(take):
    y, words = take(stages(.15), noise=0.0005)
    (ins,) = pauses.plan(STAGES, words, y, SR)
    out = pauses.apply(y, SR, [ins])
    assert np.array_equal(out[:ins.at], y[:ins.at]) and np.array_equal(out[ins.at + ins.samples:], y[ins.at:])
    assert 0 < np.abs(out[ins.at:ins.at + ins.samples]).max() < 0.01


def test_stereo_and_dtype_are_kept(take):
    y, words = take(stages(.15), noise=0.0005)
    stereo = np.stack([y, y * 0.5], axis=1).astype(np.float64)
    out = fix(STAGES, words, stereo, SR)
    assert out.shape[1] == 2 and out.dtype == np.float64 and len(out) > len(y)


def test_shifted_words_still_match_the_audio(take):
    """After the repair and the shift, every word is still on its tone, and the pauses are as long as planned."""
    text = "Stage one. Then two. Then three."
    plan = [*stages(.15)[:3], ("two.", .3, .15), ("Then", .3, .05), ("three.", .3, 0)]
    y, words = take(plan, noise=0.0005)
    ins = pauses.plan(text, words, y, SR)
    out, moved = pauses.apply(y, SR, ins), pauses.shift_words(words, SR, ins)
    assert len(ins) == 2 and [w[0] for w in moved] == text.split()
    for (_, s, _), (_, dur, _) in zip(moved, plan, strict=True):
        assert np.abs(out[int((s + .01) * SR):int((s + dur - .01) * SR)]).max() > 0.4
    assert all(a[2] <= b[1] + 1e-6 for a, b in zip(moved, moved[1:], strict=False))
    assert pauses.plan(text, moved, out, SR) == []      # nothing left to repair
    assert check(text, moved, out, SR).run_ons == []
