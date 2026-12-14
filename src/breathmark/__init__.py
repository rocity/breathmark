"""Markup for TTS scripts, a rhythm check for the takes, and pause repair at punctuation."""
from ._audio import Word, words_from_whisper
from .markup import MarkupError, Pace, ParsedLine, Tags, estimate_seconds, parse, validate
from .pauses import PauseRules, fix
from .rhythm import RhythmLimits, RhythmReport, check

__version__ = "0.1.0"
__all__ = ["MarkupError", "Pace", "ParsedLine", "PauseRules", "RhythmLimits", "RhythmReport", "Tags", "Word",
           "check", "estimate_seconds", "fix", "parse", "validate", "words_from_whisper"]
