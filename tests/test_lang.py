import pytest

from urdu_llm.lang import (EN, LATIN_OTHER, MIXED, OTHER_ARABIC, UNKNOWN, UR,
                           detect_language, is_language_consistent, urdu_ratio)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("پاکستان کا دارالحکومت اسلام آباد ہے۔", UR),
        ("کیا حال ہے؟", UR),
        ("The capital of Pakistan is Islamabad.", EN),
        ("Hi", UNKNOWN),
        ("12345 !!!", UNKNOWN),
        # code-switching: half Urdu, half English
        ("میں نے آج machine learning کی class attend کی اور homework submit kiya", MIXED),
        # Roman Urdu: Latin script but not English
        ("aap kaise hain mujhe aap se mil kar bohat khushi hui hai yaar", LATIN_OTHER),
        # Arabic (no Urdu-specific letters) leaking into an Urdu corpus
        ("الحمد لله رب العالمين الرحمن الرحيم مالك يوم الدين اياك نعبد واياك نستعين", OTHER_ARABIC),
    ],
)
def test_detect_language(text, expected):
    assert detect_language(text) == expected


def test_urdu_ratio_bounds():
    assert urdu_ratio("") == 0.0
    assert urdu_ratio("سلام") == 1.0
    assert urdu_ratio("abc") == 0.0


def test_language_consistency():
    assert is_language_consistent("یہ ایک اچھا سوال ہے۔", UR)
    assert not is_language_consistent("This is a good question.", UR)
    assert is_language_consistent("This is a good question.", EN)
    with pytest.raises(ValueError):
        is_language_consistent("x", "fr")


from urdu_llm.lang import instruction_language, strip_quoted, translation_target  # noqa: E402


def test_instruction_language_ignores_quoted_text():
    assert instruction_language("Categorize the statement into 'tourism' or 'weather': 'اسپین کی سیر کرنے کا تجربہ'") == EN
    assert instruction_language("اس انگریزی جملے کو اردو میں ترجمہ کریں: 'The night sky was filled with stars.'") == UR
    assert "stars" not in strip_quoted("Translate: 'The night sky was filled with stars.'")


@pytest.mark.parametrize("instruction, target", [
    ("اس کا انگریزی میں ترجمہ کریں: 'ایک پرستا ہوا بادشاہ ہے۔'", EN),
    ("اس انگریزی جملے کو اردو میں ترجمہ کریں: 'Effective communication is key.'", UR),
    ("Translate this Urdu phrase into English: 'آؤ ہم مل کر یہ کام کریں'", EN),
    ("Translate this sentence into Urdu: 'The night sky was filled with stars.'", UR),
    ("Translate this: 'hello'", None),
])
def test_translation_target(instruction, target):
    assert translation_target(instruction) == target
