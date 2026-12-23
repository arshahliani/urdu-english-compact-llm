from urdu_llm.demo.app import history_to_messages


def test_system_prompt_first_and_new_message_last():
    msgs = history_to_messages([], "سلام", "be helpful")
    assert msgs[0] == {"role": "system", "content": "be helpful"}
    assert msgs[-1] == {"role": "user", "content": "سلام"}


def test_blank_system_prompt_is_left_out():
    assert [m["role"] for m in history_to_messages([], "hi", "  ")] == ["user"]


def test_text_parts_are_joined():
    history = [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]
    assert history_to_messages(history, "c", "")[0]["content"] == "ab"
