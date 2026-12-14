import pytest

from breathmark import MarkupError, Pace, Tags, estimate_seconds, parse, validate
from breathmark.markup import DEFAULT_TAGS, count_words


def msgs(text):
    return [i.message for i in validate(text)]


# ---------------------------------------------------------------- valid markup
def test_line_emotion_with_inline_span():
    p = parse("[excited]She does it [exaggerated]perfectly[/exaggerated]![/excited]")
    assert p.plain == "She does it perfectly!"
    assert p.line_emotion == "excited"
    assert [(x.text, x.emotion, x.styles) for x in p.items] == [
        ("She does it ", "excited", []), ("perfectly", "excited", ["exaggerated"]), ("!", "excited", [])]


def test_untagged_line_is_neutral():
    p = parse("Enter a property title, a description, and the price.")
    assert p.line_emotion == "calm" and p.emotions == []


def test_mid_line_emotion_change_is_allowed_with_warning():
    p = parse("[serious]Here's the plan.[/serious] [excited]And it works![/excited]")
    assert p.line_emotion is None
    assert p.emotions == ["serious", "excited"]
    assert "serious -> excited" in p.warnings[0]


def test_partly_tagged_line_names_the_neutral_part():
    p = parse("Here's the plan. [excited]And it works![/excited]")
    assert p.line_emotion is None and "calm -> excited" in p.warnings[0]
    assert [s["emotion"] for s in p.segments()] == ["calm", "excited"]


def test_neutral_tag_next_to_untagged_text_is_one_emotion():
    assert parse("[calm]Here's the plan.[/calm] It works.").line_emotion == "calm"


def test_events_and_pauses():
    p = parse("[sigh] So the buyer backed out again. [pause 600ms] Third time. [pause 1.5s] [laugh]")
    assert [s["kind"] for s in p.segments()] == ["event", "speech", "silence", "speech", "silence", "event"]
    assert [x.ms for x in p.items if x.kind == "pause"] == [600, 1500]
    assert p.plain == "So the buyer backed out again. Third time."


@pytest.mark.parametrize("tag", DEFAULT_TAGS.styles)
def test_every_style(tag):
    p = parse(f"Say it [{tag}]this way[/{tag}].")
    assert any(x.kind == "text" and tag in x.styles for x in p.items)


@pytest.mark.parametrize("tag", DEFAULT_TAGS.emotions)
def test_every_emotion(tag):
    assert parse(f"[{tag}]Hello there.[/{tag}]").line_emotion == tag


@pytest.mark.parametrize("tag", DEFAULT_TAGS.events)
def test_every_event(tag):
    assert any(x.kind == "event" and x.name == tag for x in parse(f"[{tag}] Okay.").items)


def test_pronunciation_hint():
    p = parse("Open {Nguyen's|win's} {GIF|jif}.")
    assert p.plain == "Open Nguyen's GIF."
    assert p.spoken == "Open win's jif."


def test_escaped_brackets_are_literal():
    assert parse(r"Type \[draft\] in the \{title\} box.").plain == "Type [draft] in the {title} box."


def test_styles_nest_inside_emotions_and_each_other():
    p = parse("[serious]Never [emphasis][slow]ever[/slow][/emphasis] share it.[/serious]")
    assert any(x.styles == ["emphasis", "slow"] for x in p.items if x.kind == "text")


def test_your_own_tags():
    tags = Tags(emotions=("flat", "joyful"), styles=("shout",), events=("sniff",), neutral="flat")
    assert parse("[joyful]Hi [shout]you[/shout][/joyful] ", tags).line_emotion == "joyful"
    assert parse("[sniff] Hi.", tags).line_emotion == "flat"
    assert validate("[excited]Hi[/excited]", tags)


@pytest.mark.parametrize("kw", [{"styles": ("calm",)}, {"events": ("pause",)}, {"events": ("Sniff",)}])
def test_bad_tag_sets_are_refused(kw):
    with pytest.raises(ValueError):
        Tags(**kw)


# ---------------------------------------------------------------- errors
def test_unknown_tag_suggests_fix_and_reports_once():
    issues = validate("[excitedd]Hi[/excitedd]")
    assert len(issues) == 1
    assert issues[0].col == 1 and "Did you mean [excited]?" in issues[0].message


def test_uppercase_tag():
    assert any("lowercase" in x for x in msgs("[Excited]Hi[/Excited]"))


def test_unclosed_span():
    assert msgs("[excited]Hi") == ["[excited] is never closed: add [/excited]"]


def test_overlapping_spans_report_once_with_column():
    issues = validate("[excited][whisper]a[/excited][/whisper]")
    assert len(issues) == 1 and issues[0].col == 20 and "overlapping" in issues[0].message


def test_emotions_cannot_nest():
    assert msgs("[excited][serious]x[/serious][/excited]") == [
        "emotion [serious] inside [excited]: close [/excited] first (emotions cannot nest)"]


def test_same_span_cannot_nest():
    assert len(validate("[slow][slow]a[/slow][/slow]")) == 1


def test_event_has_no_closing_tag():
    assert any("event and has no closing tag" in x for x in msgs("[sigh]x[/sigh]"))


def test_closing_without_opening():
    assert msgs("Hi[/excited]") == ["[/excited] closes nothing: no [excited] is open"]


@pytest.mark.parametrize("bad,why", [("[pause 9s]Hi", "out of range"), ("[pause 10ms]Hi", "out of range"),
                                     ("[pause]Hi", "needs a length"), ("[pause fast]Hi", "needs a length"),
                                     ("Hi[/pause]", "no closing tag")])
def test_pause_errors(bad, why):
    assert any(why in x for x in msgs(bad))


def test_empty_span():
    assert msgs("[emphasis][/emphasis] hi") == ["[emphasis] span is empty"]


@pytest.mark.parametrize("bad", ["{GIF}", "{|jif}", "{GIF|}", "{a|b|c}", "{GIF|jif", "Hello ] world", "[1] note"])
def test_bad_brackets(bad):
    assert validate(bad)


def test_no_spoken_text():
    assert msgs("[pause 400ms]") == ["line has no spoken text"]


def test_error_object_lists_every_issue_in_order():
    with pytest.raises(MarkupError) as e:
        parse("[excitedd]Hi [pause 9s] there[sigh]x[/sigh]")
    cols = [i.col for i in e.value.issues]
    assert cols == sorted(cols) and len(e.value.to_dict()["errors"]) == 3


# ---------------------------------------------------------------- timing
def test_estimate_adds_pauses_and_slow_spans():
    base = estimate_seconds("Save your money every month.")
    assert base == pytest.approx(5 / (140 / 60))
    assert estimate_seconds("Save your money [pause 1s] every month.") == pytest.approx(base + 1.0)
    assert estimate_seconds("[slow]Save your money every month.[/slow]") == pytest.approx(base / 0.8)
    assert estimate_seconds("Save your money every month.", Pace(neutral_wpm=280)) == pytest.approx(base / 2)


def test_word_count():
    assert count_words("A six-step wizard costs 15% less") == 8
