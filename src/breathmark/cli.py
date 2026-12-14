"""breathmark lint | check | fix"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__, check, estimate_seconds, fix, parse, words_from_whisper
from .markup import MarkupError


def _audio():
    try:
        import soundfile
        return soundfile
    except ImportError:
        raise SystemExit("reading audio files needs soundfile: pip install 'breathmark[audio]'") from None


def _take(a):
    """(parsed line, word timings, audio, sample rate) for check and fix."""
    sf = _audio()
    try:
        line = parse(a.line)
    except MarkupError as e:
        raise SystemExit("\n".join(f"--line: {i}" for i in e.issues)) from None
    try:
        words = words_from_whisper(json.loads(Path(a.words).read_text(encoding="utf-8")))
        y, sr = sf.read(a.wav, dtype="float32")
    except (OSError, ValueError, KeyError, sf.LibsndfileError) as e:
        raise SystemExit(f"can't read the take: {e}") from None
    return line, words, y, sr


def cmd_lint(a) -> int:
    """One line of dialog per row; blank rows and rows starting with # are skipped."""
    try:
        text = sys.stdin.read() if a.script == "-" else Path(a.script).read_text(encoding="utf-8")
    except OSError as e:
        raise SystemExit(f"can't read the script: {e}") from None
    bad = lines = words = 0
    secs = 0.0
    for n, row in enumerate(text.splitlines(), 1):
        if not row.strip() or row.lstrip().startswith("#"):
            continue
        lines += 1
        try:
            p = parse(row)
        except MarkupError as e:
            bad += len(e.issues)
            for i in e.issues:
                print(f"{a.script}:{n}:{i.col}: error: {i.message}")
            continue
        for w in p.warnings:
            print(f"{a.script}:{n}:1: warning: {w}")
        secs += estimate_seconds(p)
        words += p.words
    print(f"{lines} lines, {words} words, about {int(secs // 60)}:{int(secs % 60):02d}, {bad} errors")
    return 1 if bad else 0


def cmd_check(a) -> int:
    line, words, y, sr = _take(a)
    r = check(line.plain, words, y, sr, line.segments())
    if a.json:
        print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2))
    elif not r.checked:
        print(f"not checked: only {r.matched:.0%} of the written words were heard")
    else:
        print("\n".join(r.issues) or "ok")
    return 0 if r.ok else 1


def cmd_fix(a) -> int:
    line, words, y, sr = _take(a)
    out = fix(line.plain, words, y, sr, line.segments())
    sf = _audio()
    sf.write(a.out, out, sr, subtype=sf.info(a.wav).subtype)
    print(f"{a.out}: {(len(out) - len(y)) / sr:+.2f} s of pauses")
    return 0


def main(argv=None) -> int:
    for st in (sys.stdout, sys.stderr):     # a legacy Windows console must not crash on "Silìd"
        if hasattr(st, "reconfigure"):
            st.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(prog="breathmark", description="Markup, rhythm check and pause repair for TTS takes.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="op", required=True)
    p = sub.add_parser("lint", help="check a script's markup, one line of dialog per row")
    p.add_argument("script", help="text file, or - for stdin")
    p.set_defaults(run=cmd_lint)
    for name, run, what in (("check", cmd_check, "flag unnatural pauses, run-ons, dragged words and odd pace"),
                            ("fix", cmd_fix, "lengthen the pauses at punctuation")):
        p = sub.add_parser(name, help=what)
        p.add_argument("wav")
        p.add_argument("--line", required=True, help="the written line, with its markup if it has any")
        p.add_argument("--words", required=True, help="JSON with word timings (Whisper's output works as it is)")
        if name == "check":
            p.add_argument("--json", action="store_true")
        else:
            p.add_argument("-o", "--out", required=True)
        p.set_defaults(run=run)
    a = ap.parse_args(argv)
    return a.run(a)


if __name__ == "__main__":
    sys.exit(main())
