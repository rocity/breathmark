import numpy as np
import pytest

SR = 16000


def make_take(plan, sr=SR, noise=0.0):
    """plan: [(word, voiced_s, pause_after_s)] -> (audio, Whisper-style words). Words are tone bursts. Word ends run
    80 ms into the pause after them, the way Whisper's do."""
    rng = np.random.default_rng(0)
    parts, words, t = [], [], 0.05

    def quiet(s):
        return (noise * rng.standard_normal(int(s * sr))).astype(np.float32)

    parts.append(quiet(0.05))
    for word, dur, pause in plan:
        parts.append((0.5 * np.sin(2 * np.pi * 220 * np.arange(int(dur * sr)) / sr)).astype(np.float32))
        parts.append(quiet(pause))
        words.append((word, t, t + dur + min(pause, 0.08)))
        t += dur + pause
    return np.concatenate(parts), words


@pytest.fixture
def take():
    return make_take
