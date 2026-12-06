"""Text cleaning primitives for the Urdu CPT corpus.

Line/markup steps are ported from Assignment 1 (``prepare_corpus.py``:
``strip_markup`` and ``urdu_line_ok``) so the corpus follows the same
conventions; the mojibake repair and the document-level quality filters are
new for the semester project.

Quality filters (``quality_check``) are adapted from the Gopher (Rae et al.,
2021) and C4 / RefinedWeb heuristics, with thresholds re-tuned for Urdu:
  * document length in words
  * mean word length (catches character soup / long URL-like tokens)
  * share of "symbol" characters (code, CSS, emoji spam, tables)
  * share of duplicated lines inside the document (menus, lists, spam)
  * share of text covered by the most frequent word 3-gram (repetition loops)
  * document language must be Urdu (drops Arabic / Persian in the same script)
"""
from __future__ import annotations

import html
import re
from collections import Counter
from dataclasses import dataclass

from ..lang import UR, detect_language

EOT = "<|endoftext|>"

# ----------------------------------------------------------------------------
# 1. Markup / boilerplate stripping (from A1)
# ----------------------------------------------------------------------------
_TAG_RE = re.compile(r"<[^>\n]{1,500}>")
_SCRIPT_RE = re.compile(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>")
_URL_RE = re.compile(r"(?i)(?:https?://|www\.)\S+")
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_WIKI_HEADING_RE = re.compile(r"(?m)^\s*=+[^=\n]*=+\s*$")
_WIKI_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}|\{\|.*?\|\}", re.S)
_WIKI_LINK_RE = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
_WIKI_EXT_RE = re.compile(r"\[https?://\S+(?:\s+([^\]]*))?\]")
_WIKI_QUOTE_RE = re.compile(r"'{2,}")
_WIKI_CAT_RE = re.compile(r"(?mi)^\s*\[\[(?:category|زمرہ|file|فائل|image|تصویر):[^\n]*$")
MENU_PHRASES = ("شیئر کریں", "مزید پڑھیں", "فالو کریں", "ہمارے بارے میں",
                "رابطہ کریں", "تمام حقوق محفوظ", "پرائیویسی پالیسی", "فیس بک پر",
                "ٹویٹر پر", "واٹس ایپ پر", "اشتہار")


def strip_markup(text: str) -> str:
    """Return plain text: no HTML, wiki markup, URLs, e-mails, menu lines."""
    if not text:
        return ""
    text = text.replace(EOT, " ")  # the special token must never occur in raw text
    text = _SCRIPT_RE.sub(" ", text)
    text = _TAG_RE.sub(" ", html.unescape(_TAG_RE.sub(" ", text)))
    text = _WIKI_CAT_RE.sub("", text)
    text = _WIKI_TEMPLATE_RE.sub(" ", text)
    text = _WIKI_LINK_RE.sub(r"\1", text)
    text = _WIKI_EXT_RE.sub(lambda m: m.group(1) or "", text)
    text = _WIKI_HEADING_RE.sub("", text)
    text = _WIKI_QUOTE_RE.sub("", text)
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    return "\n".join(ln for ln in text.split("\n")
                     if not (len(ln) < 80 and any(p in ln for p in MENU_PHRASES)))


# Site-name suffixes in page titles ("<headline> - ایکسپریس اردو")
_SITE_SUFFIX_RE = re.compile(r"(?m)\s*[-|–]\s*(?:ایکسپریس اردو|Express Urdu|express\.pk)\s*$", re.I)


def strip_site_suffixes(text: str) -> str:
    return _SITE_SUFFIX_RE.sub("", text)


# Pre-tokenised corpora (UFAL) put spaces around punctuation: "رہے ۔" -> "رہے۔"
# Quote marks are left alone: Urdu text uses ’…‘ (reversed), so their side is ambiguous.
_SPACE_BEFORE_PUNCT_RE = re.compile(r" +([۔،؛؟!?.,:;)\]])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[]) +")


def detokenize(text: str) -> str:
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    return _SPACE_AFTER_OPEN_RE.sub(r"\1", text)


# ----------------------------------------------------------------------------
# 2. Malformed Unicode: mojibake repair (new)
# ----------------------------------------------------------------------------
# UTF-8 Arabic-script bytes start with D8-DB; decoded as cp1252 / latin-1 they
# show up as Ø Ù Ú Û followed by another Latin-1 / cp1252 character.
_MOJIBAKE_RE = re.compile("[ØÙÚÛ][\u0080-ÿŒœŠšŸŽž"
                          "ƒˆ˜–—‘-„†-•…"
                          "‰‹›€™]")


def fix_mojibake(line: str) -> str | None:
    """Repair a line of UTF-8 text that was decoded as cp1252/latin-1.

    Returns the repaired line, the line unchanged if it shows no mojibake,
    or ``None`` if it is mojibake that cannot be repaired (caller drops it).
    """
    if len(_MOJIBAKE_RE.findall(line)) < 3:
        return line
    for codec in ("cp1252", "latin-1"):
        try:
            return line.encode(codec).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return None


# ----------------------------------------------------------------------------
# 3. Line-level language filter (from A1)
# ----------------------------------------------------------------------------
_ALL_LETTERS_RE = re.compile(r"[^\W\d_]")
_AR_LETTER_RE = re.compile("[ء-ؿف-يٮٯٱ-ۓە"
                           "ۺ-ۿݐ-ݿ]")
URDU_STOPWORDS = frozenset({"کے", "کی", "کا", "کو", "ہے", "ہیں", "اور", "میں", "سے", "نے", "پر",
                            "کہ", "یہ", "وہ", "ہو", "تھا", "تھی", "تھے", "بھی", "ایک", "ہوں", "گا",
                            "گی", "گے", "کر", "کیا", "جو", "ہم", "آپ", "اس", "ان", "تو"})


def urdu_line_ok(line: str, min_ratio: float = 0.5) -> bool:
    """True if the line is mostly Urdu-script text (code-mixing is allowed)."""
    total = len(_ALL_LETTERS_RE.findall(line))
    if total == 0:
        return False
    ar = len(_AR_LETTER_RE.findall(line))
    if ar == 0 or ar / total < min_ratio:
        return False
    words = line.split()
    if len(words) >= 6 and not any(w in URDU_STOPWORDS for w in words):
        return False
    return True


# ----------------------------------------------------------------------------
# 4. Document-level quality filters (new)
# ----------------------------------------------------------------------------
_OK_CHAR_RE = re.compile(r"[\w\s.,،؛؟!?:;'\"()\[\]\-–—/%۔٪]", re.U)


@dataclass(frozen=True)
class QualityConfig:
    min_words: int = 50
    max_words: int = 100_000
    min_mean_word_len: float = 2.0
    max_mean_word_len: float = 10.0
    max_symbol_ratio: float = 0.10
    max_dup_line_frac: float = 0.30
    max_top_trigram_frac: float = 0.20

    @classmethod
    def from_dict(cls, d: dict | None) -> "QualityConfig":
        return cls(**(d or {}))


def _top_trigram_frac(words: list[str]) -> float:
    if len(words) < 30:
        return 0.0
    grams = Counter(zip(words, words[1:], words[2:]))
    (gram, count), = grams.most_common(1)
    covered = count * sum(len(w) for w in gram)
    return covered / max(1, sum(len(w) for w in words))


def quality_check(text: str, cfg: QualityConfig = QualityConfig()) -> str | None:
    """Return None if the document passes, otherwise the name of the failed filter."""
    words = text.split()
    n = len(words)
    if n < cfg.min_words:
        return "too_short"
    if n > cfg.max_words:
        return "too_long"
    mean_len = sum(len(w) for w in words) / n
    if not cfg.min_mean_word_len <= mean_len <= cfg.max_mean_word_len:
        return "mean_word_length"
    n_chars = len(text)
    symbols = n_chars - len(_OK_CHAR_RE.findall(text))
    if symbols / max(1, n_chars) > cfg.max_symbol_ratio:
        return "symbol_ratio"
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if len(lines) >= 5:
        dup = len(lines) - len(set(lines))
        if dup / len(lines) > cfg.max_dup_line_frac:
            return "duplicate_lines"
    if _top_trigram_frac(words) > cfg.max_top_trigram_frac:
        return "repetitive_ngrams"
    if detect_language(text) != UR:
        return "not_urdu"
    return None
