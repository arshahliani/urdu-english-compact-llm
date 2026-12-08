"""Script-based language identification for Urdu / English / mixed text.

Used in three places:
  * Stage 1 - keep Urdu lines in the CPT corpus, check the English replay data,
              filter SFT examples whose response language is wrong;
  * Stage 4 - "language consistency" metric: does the model answer in the
              language it was asked in (Urdu -> Urdu, English -> English)?
  * failure analysis - detect code-switching and Roman-Urdu answers.

It is deliberately dependency-free and deterministic (no fastText model to
download), and it is precise for the only distinction we need: Urdu in
Perso-Arabic script vs English in Latin script. Texts in Arabic script that
contain no Urdu-specific letters (likely Arabic / Persian) are reported as
"other_arabic"; Latin text that does not look like English (e.g. Roman Urdu)
is reported as "latin_other".
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Arabic script blocks (basic, supplement, extended-A, presentation forms A/B)
_ARABIC_RANGES = ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF),
                  (0xFB50, 0xFDFF), (0xFE70, 0xFEFF))
# Letters used in Urdu but (practically) never in Arabic and rarely in Persian
URDU_MARKERS = frozenset("ٹڈڑںےۓھ")
_ENGLISH_STOPWORDS = frozenset(
    "the a an and or but of to in on at for with from by is are was were be been being "
    "it this that these those he she they we you i my your his her their our not no do "
    "does did have has had will would can could should what which who how why when where "
    "as if so than then there here about into over after before".split()
)
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[a-z]+)?")

UR, EN, MIXED = "ur", "en", "mixed"
OTHER_ARABIC, LATIN_OTHER, UNKNOWN = "other_arabic", "latin_other", "unknown"


def _is_arabic(cp: int) -> bool:
    return any(lo <= cp <= hi for lo, hi in _ARABIC_RANGES)


@dataclass(frozen=True)
class ScriptStats:
    arabic: int        # letters in Arabic script (Urdu, Arabic, Persian ...)
    latin: int         # ASCII + Latin-1/Extended letters
    other: int         # letters of any other script (Devanagari, CJK ...)
    urdu_markers: int  # Urdu-specific letters (subset of `arabic`)

    @property
    def letters(self) -> int:
        return self.arabic + self.latin + self.other

    @property
    def arabic_ratio(self) -> float:
        return self.arabic / self.letters if self.letters else 0.0

    @property
    def latin_ratio(self) -> float:
        return self.latin / self.letters if self.letters else 0.0


def script_stats(text: str) -> ScriptStats:
    arabic = latin = other = markers = 0
    for ch in text:
        if not ch.isalpha():
            continue
        cp = ord(ch)
        if _is_arabic(cp):
            arabic += 1
            if ch in URDU_MARKERS:
                markers += 1
        elif cp < 0x0250:  # ASCII, Latin-1 Supplement, Latin Extended-A/B
            latin += 1
        else:
            other += 1
    return ScriptStats(arabic, latin, other, markers)


def urdu_ratio(text: str) -> float:
    """Share of letters written in Arabic script (0..1)."""
    return script_stats(text).arabic_ratio


def english_stopword_ratio(text: str) -> float:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return 0.0
    return sum(w in _ENGLISH_STOPWORDS for w in words) / len(words)


def detect_language(text: str, dominant: float = 0.8, min_letters: int = 3) -> str:
    """Classify ``text`` as ur / en / mixed / other_arabic / latin_other / unknown.

    * ``dominant``  - share of letters one script needs to "own" the text.
    * Arabic-script text of >= 40 letters with NO Urdu-specific letter is
      reported as ``other_arabic`` (Arabic / Persian leaking into the corpus).
    * Latin text of >= 8 words with almost no English function words is
      reported as ``latin_other`` (typically Roman Urdu).
    """
    stats = script_stats(text)
    if stats.letters < min_letters:
        return UNKNOWN
    if stats.arabic_ratio >= dominant:
        if stats.urdu_markers == 0 and stats.arabic >= 40:
            return OTHER_ARABIC
        return UR
    if stats.latin_ratio >= dominant:
        n_words = len(_WORD_RE.findall(text))
        if n_words >= 8 and english_stopword_ratio(text) < 0.1:
            return LATIN_OTHER
        return EN
    return MIXED


# Quoted spans: '...', "...", ‘...’, ’...‘ (Urdu order), “...”, ”...“, «...»
_QUOTED_RE = re.compile(r"'[^'\n]{2,}'|\"[^\"\n]{2,}\"|[‘’][^‘’\n]{2,}[‘’]|[“”][^“”\n]{2,}[“”]|«[^»\n]{2,}»")


def strip_quoted(text: str) -> str:
    """Remove quoted material, e.g. the sentence a user asks to translate or classify."""
    return _QUOTED_RE.sub(" ", text)


def instruction_language(text: str) -> str:
    """Language of an instruction itself, ignoring quoted material.

    "Classify this sentence: 'یہ اچھا ہے'" is an ENGLISH instruction.
    Falls back to the full text if nothing is left after removing quotes.
    """
    lang = detect_language(strip_quoted(text))
    return lang if lang != UNKNOWN else detect_language(text)


_TO_ENGLISH_RE = re.compile(r"انگریزی\s+(?:میں|زبان\s+میں)|\b(?:in|into|to)\s+english\b", re.I)
_TO_URDU_RE = re.compile(r"اردو\s+(?:میں|زبان\s+میں)|\b(?:in|into|to)\s+urdu\b", re.I)


def translation_target(instruction: str) -> str | None:
    """Target language ('en' / 'ur') named in a translation request, or None."""
    to_en = bool(_TO_ENGLISH_RE.search(strip_quoted(instruction)))
    to_ur = bool(_TO_URDU_RE.search(strip_quoted(instruction)))
    if to_en == to_ur:
        return None
    return EN if to_en else UR


def is_language_consistent(response: str, expected: str) -> bool:
    """True when the response is written in the expected language ('ur' or 'en').

    ``expected`` is normally the prompt's language; for translation prompts it
    is the target language (set explicitly in the evaluation prompt file).
    """
    if expected not in (UR, EN):
        raise ValueError(f"expected must be 'ur' or 'en', got {expected!r}")
    return detect_language(response) == expected
