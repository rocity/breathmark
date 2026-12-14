import json

import pytest

from breathmark.cli import main

sf = pytest.importorskip("soundfile")
SR = 16000
TEXT = "Stage [emphasis]one[/emphasis]. Then two."


@pytest.fixture
def files(take, tmp_path):
    y, words = take([("Stage", .3, .05), ("one.", .3, .15), ("Then", .3, .05), ("two.", .3, 0)], noise=0.0005)
    wav, js = tmp_path / "take.wav", tmp_path / "words.json"
    sf.write(wav, y, SR, subtype="PCM_16")
    js.write_text(json.dumps({"segments": [{"words": [dict(word=w, start=s, end=e) for w, s, e in words]}]}))
    return [str(wav), "--line", TEXT, "--words", str(js)]


def test_lint(tmp_path, capsys):
    script = tmp_path / "script.txt"
    script.write_text("# intro\n[excited]Hello there.[/excited]\n\nSave 15% [pause 1s] today.\n", encoding="utf-8")
    assert main(["lint", str(script)]) == 0
    assert "2 lines, 6 words" in capsys.readouterr().out
    script.write_text("Fine.\n[excitd]Hello.[/excitd]\n", encoding="utf-8")
    assert main(["lint", str(script)]) == 1
    assert f"{script}:2:1: error: unknown tag [excitd]. Did you mean [excited]?" in capsys.readouterr().out


def test_check(files, capsys):
    assert main(["check", *files]) == 0
    assert capsys.readouterr().out == "ok\n"
    assert main(["check", *files, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_fix(files, tmp_path):
    out = tmp_path / "fixed.wav"
    assert main(["fix", *files, "-o", str(out)]) == 0
    assert sf.info(out).duration - sf.info(files[0]).duration == pytest.approx(.3, abs=.03)
    assert sf.info(out).subtype == "PCM_16"


@pytest.mark.parametrize("change", [{2: "[oops]Hi"}, {0: "missing.wav"}, {4: "missing.json"}])
def test_bad_input_is_a_message_not_a_traceback(files, change):
    for k, v in change.items():
        files[k] = v
    with pytest.raises(SystemExit) as e:
        main(["check", *files])
    assert isinstance(e.value.code, str)
