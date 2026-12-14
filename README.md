# breathmark

Tools for narration made with text-to-speech. breathmark does three things, with any TTS engine:

- **Markup**: a small, strict tag language for scripts, with emotions, styles, pauses and pronunciations. Errors come
  with a column and a suggestion.
- **Rhythm check**: finds takes that say the right words but read them badly: a pause mid-phrase, two sentences run
  together, a dragged word, a rushed or slow read.
- **Pause repair**: lengthens pauses that are too short after punctuation, using the take's own room tone.

It doesn't generate speech and it runs no models itself. The rhythm check and the repair need word timings, which
Whisper gives you. The only dependency is numpy.

## Install

```
pip install "breathmark[audio]"
```

`[audio]` adds soundfile, which the command line needs to read audio files. Leave it out if you pass arrays yourself.

## Use

```python
import soundfile as sf
import whisper      # openai-whisper; faster-whisper works too
from breathmark import check, fix, parse, words_from_whisper

line = parse("[curious]Where is it now?[/curious] [pause 500ms] Nobody [emphasis]knows[/emphasis].")

line.plain          # "Where is it now? Nobody knows."
line.segments()     # what to render: speech with its emotion and styles, events, silences

# ... render line.segments() to take.wav with your TTS engine ...

y, sr = sf.read("take.wav", dtype="float32")
words = words_from_whisper(whisper.load_model("turbo").transcribe("take.wav", word_timestamps=True))

report = check(line.plain, words, y, sr, line.segments())
report.ok           # False: render another take
report.issues       # ["pause between 'is' and 'it' (0.52 s)", "'Nobody' dragged (0.91 s)"]

sf.write("fixed.wav", fix(line.plain, words, y, sr, line.segments()), sr)
```

[examples/best_of_n.py](https://github.com/rocity/breathmark/blob/main/examples/best_of_n.py) picks the best of several takes and repairs it.

From the command line:

```
breathmark lint script.txt
breathmark check take.wav --line "Where is it now? Nobody knows." --words take.json
breathmark fix   take.wav --line "Where is it now? Nobody knows." --words take.json -o fixed.wav
```

`take.json` is Whisper's own output: `whisper take.wav --word_timestamps True --output_format json`. `lint` and `check`
exit with 1 when they find something.

## Markup

| Kind | Write | Notes |
|---|---|---|
| Emotion | `[excited]...[/excited]` | calm, excited, serious, empathetic, disappointed, curious, amused. Around a whole line or part of it. Emotions don't nest. |
| Style | `[emphasis]...[/emphasis]` | exaggerated, emphasis, whisper, slow, fast. These can nest. |
| Event | `[sigh]` | laugh, chuckle, sigh, breath. No closing tag. |
| Pause | `[pause 400ms]`, `[pause 1.5s]` | 50 ms to 5 s. |
| Pronunciation | `{GIF\|jif}` | The first form is shown, the second is voiced. |
| Literal | `\[` `\]` `\{` `\}` | |

`parse` reports every problem in a line at once, which helps when an LLM writes the script:

```
script.txt:2:1: error: unknown tag [excitd]. Did you mean [excited]? Known: calm, excited, ...
script.txt:5:14: error: pause needs a length, e.g. [pause 400ms] or [pause 1.5s]
```

Use your own tag names with `parse(text, Tags(emotions=("flat", "joyful"), neutral="flat"))`. How a tag sounds is up to
your renderer.

`estimate_seconds(line, Pace(neutral_wpm=150))` gives the expected length of a line before you render it.

## What the check measures

Whisper's word edges drift into pauses, so breathmark uses them only to tell which words a silence sits between. The
silences themselves are measured in the audio.

| Issue | Default threshold (`RhythmLimits`) |
|---|---|
| Pause mid-phrase | 0.35 s with no punctuation and no `[pause]` |
| Sentences run together | under 0.02 s after `.` `!` `?` `…` |
| Dragged word | 3x the take's own pace for a word that size, and at least 0.7 s |
| Pace | outside 9.5 to 25.5 characters per voiced second |

The repair (`PauseRules`) tops up `?` to 0.55 s, `.` and `!` to 0.45 s, and `;` and `:` to 0.35 s. It stretches commas by
1.5. `[pause]` marks are never changed. For captions, `breathmark.pauses` has `plan`, `apply` and `shift_words`, which
moves the word timings along with the audio.

## Limits

- The thresholds were calibrated on narration from a few cloned voices. Check them against takes you like before you
  trust them with a very different voice.
- It was made for Latin-script text with spaces between words. Languages without word spaces won't work.
- If two sentences run together with no silence between them, `fix` can't repair that. `check` flags it, so you can
  render the line again.
- If Whisper hears fewer than 60% of the written words, the take isn't checked (`report.checked` is False). Check the
  words themselves with a word error rate tool, such as jiwer.

## Develop

```
uv sync
uv run pytest
uv run ruff check
```

MIT licence.
