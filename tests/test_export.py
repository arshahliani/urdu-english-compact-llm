from pathlib import Path

from urdu_llm.demo.export import save_transcript, to_markdown


def test_keeps_both_speakers_and_urdu():
    text = to_markdown([{"role": "user", "content": "سلام"},
                        {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]}])
    assert "**You:** سلام" in text
    assert "**Assistant:** Hello" in text


def test_skips_empty_and_system_turns():
    text = to_markdown([{"role": "system", "content": "hidden"}, {"role": "user", "content": " "}])
    assert "hidden" not in text and "**You:**" not in text


def test_saved_file_is_utf8():
    path = save_transcript([{"role": "user", "content": "اردو"}])
    assert "اردو" in Path(path).read_text(encoding="utf-8")
