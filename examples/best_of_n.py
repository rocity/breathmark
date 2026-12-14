# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "breathmark[audio] @ git+https://github.com/rocity/breathmark",
#     "faster-whisper",
#     "av<17",      # faster-whisper 1.2.1 fails to open files with PyAV 19
# ]
# ///
"""Pick the best of several takes of one line, then repair its pauses.

    uv run examples/best_of_n.py "Where is it now? [pause 500ms] Nobody knows." take1.wav take2.wav -o best.wav

Render the takes with any TTS engine: parse(line).segments() is what to render, piece by piece.
"""
import argparse

import soundfile as sf
from faster_whisper import WhisperModel

from breathmark import check, fix, parse, words_from_whisper

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("line")
ap.add_argument("takes", nargs="+")
ap.add_argument("-o", "--out", required=True)
ap.add_argument("--model", default="small")
ap.add_argument("--device", default="auto", help="auto, cpu or cuda")
a = ap.parse_args()

line = parse(a.line)
whisper = WhisperModel(a.model, device=a.device)
best = None
for path in a.takes:
    segments, _ = whisper.transcribe(path, word_timestamps=True)
    words = words_from_whisper(segments)
    y, sr = sf.read(path, dtype="float32")
    report = check(line.plain, words, y, sr, line.segments())
    print(f"{path}: {'; '.join(report.issues) or ('ok' if report.ok else 'wrong words')}")
    rank = (not report.checked, len(report.issues), -report.matched)
    if best is None or rank < best[0]:
        best = rank, path, words, y, sr

_, path, words, y, sr = best
sf.write(a.out, fix(line.plain, words, y, sr, line.segments()), sr)
print(f"best: {path} -> {a.out}")
