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
