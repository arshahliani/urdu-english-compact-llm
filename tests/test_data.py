"""Unit tests for Stage 1 data utilities (no network, no tokenizer needed)."""
import json

import pytest

from urdu_llm.data.build_mixes import take_prefix, water_fill
from urdu_llm.data.decontaminate import Decontaminator
from urdu_llm.data.minhash import MinHashDeduplicator
from urdu_llm.data.normalize import normalize
from urdu_llm.data.sources import iter_documents
from urdu_llm.data.textclean import (QualityConfig, detokenize, fix_mojibake, quality_check,
                                     strip_markup, strip_site_suffixes, urdu_line_ok)

URDU_DOC = ("پاکستان جنوبی ایشیا کا ایک ملک ہے جس کی آبادی بیس کروڑ سے زیادہ ہے۔ اس کا دارالحکومت اسلام آباد ہے "
            "اور سب سے بڑا شہر کراچی ہے۔ ملک کی قومی زبان اردو ہے لیکن یہاں پنجابی، سندھی، پشتو اور بلوچی بھی "
            "بولی جاتی ہیں۔ پاکستان کی معیشت کا بڑا حصہ زراعت پر مشتمل ہے اور دریائے سندھ اس کی زندگی کی "
            "علامت سمجھا جاتا ہے۔ یہاں کے پہاڑی علاقے سیاحوں میں بہت مقبول ہیں۔")


# ---------------------------------------------------------------- textclean
def test_strip_markup_removes_html_urls_and_menus():
    raw = "<p>خبر <b>اہم</b> ہے</p>\nمزید پڑھیں\nدیکھیں https://example.com/x اور a@b.com"
    out = strip_markup(raw)
    assert "<" not in out and "http" not in out and "@" not in out
    assert "مزید پڑھیں" not in out and "اہم" in out


def test_strip_markup_removes_special_token():
    assert "<|endoftext|>" not in strip_markup("متن <|endoftext|> متن")


def test_fix_mojibake_repairs_cp1252_decoded_utf8():
    good = "پاکستان زندہ باد"
    broken = good.encode("utf-8").decode("cp1252", errors="replace")
    assert fix_mojibake(good) == good
    repaired = fix_mojibake(good.encode("utf-8").decode("latin-1"))
    assert repaired == good
    assert fix_mojibake(broken) in (good, None)  # unrepairable variants are dropped


def test_detokenize_and_site_suffix():
    assert detokenize("وہ آئے ۔ ( ہاں ) ، ٹھیک ؟") == "وہ آئے۔ (ہاں)، ٹھیک؟"
    assert detokenize("’ دبئی چلو ‘") == "’ دبئی چلو ‘"  # quotes untouched (ambiguous in Urdu)
    assert strip_site_suffixes("سرخی - ایکسپریس اردو") == "سرخی"


def test_urdu_line_filter():
    assert urdu_line_ok("یہ ایک اردو جملہ ہے اور یہ کافی لمبا ہے")
    assert not urdu_line_ok("This line is entirely English text here")
    # Arabic-script line without any Urdu function word (likely Arabic / Persian)
    assert not urdu_line_ok("الحمد لله رب العالمين الرحمن الرحيم مالك يوم")


def test_quality_filters():
    q = QualityConfig()
    assert quality_check(URDU_DOC, q) is None
    assert quality_check("بہت مختصر متن", q) == "too_short"
    assert quality_check(("ایک دو تین " * 40).strip(), q) in ("repetitive_ngrams", "duplicate_lines")
    lines = "\n".join(["یہ ایک ہی سطر بار بار دہرائی گئی ہے"] * 8 + [URDU_DOC])
    assert quality_check(lines, q) == "duplicate_lines"
    assert quality_check(URDU_DOC + " {}<>|@#$%^&*~" * 30, q) == "symbol_ratio"
    english = "This is an English document about the economy of a country. " * 10
    assert quality_check(english, q) == "not_urdu"


def test_a1_normaliser_maps_arabic_letter_variants():
    assert normalize("كتاب") == "کتاب"            # Arabic kaf -> Urdu kaf
    assert normalize("١٢٣ ۴۵") == "123 45"        # Arabic-Indic digits -> ASCII


# ---------------------------------------------------------------- minhash
def test_minhash_detects_near_duplicates_only():
    d = MinHashDeduplicator(threshold=0.8, seed=1)
    assert not d.is_duplicate(URDU_DOC)
    near = URDU_DOC.replace("سیاحوں میں بہت مقبول ہیں۔", "سیاحوں میں بہت زیادہ مقبول ہیں۔")
    assert d.is_duplicate(near)
    other = ("کرکٹ پاکستان کا سب سے مقبول کھیل ہے اور قومی ٹیم نے انیس سو بانوے میں عالمی کپ جیتا تھا۔ "
             "نوجوان کھلاڑی گلیوں اور میدانوں میں صبح شام کرکٹ کھیلتے نظر آتے ہیں اور بڑے مقابلے بڑے شوق سے دیکھے جاتے ہیں۔")
    assert not d.is_duplicate(other)
    assert len(d) == 2


def test_minhash_jaccard_estimate_is_reasonable():
    d = MinHashDeduplicator(num_perm=256, bands=32, seed=3)
    a = " ".join(f"w{i}" for i in range(200))
    b = " ".join(f"w{i}" for i in range(100, 300))
    true_j = 96 / 296  # shared 5-grams / union of 5-grams
    assert abs(d.jaccard(d.signature(a), d.signature(b)) - true_j) < 0.1


# ---------------------------------------------------------------- mixes
def test_water_fill_respects_weights_and_redistributes():
    q = water_fill(100, {"a": 0.5, "b": 0.5}, {"a": 1000, "b": 1000})
    assert q == pytest.approx({"a": 50, "b": 50})
    q = water_fill(100, {"a": 0.5, "b": 0.25, "c": 0.25}, {"a": 10, "b": 1000, "c": 1000})
    assert q["a"] == 10 and q["b"] == pytest.approx(45) and q["c"] == pytest.approx(45)
    with pytest.raises(ValueError):
        water_fill(100, {"a": 1.0}, {"a": 10})


def test_water_fill_is_monotone_so_mixes_are_nested():
    w, avail = {"a": 0.3, "b": 0.7}, {"a": 40, "b": 10_000}
    prev = None
    for target in (50, 100, 500, 1000):
        q = water_fill(target, w, avail)
        if prev:
            assert all(q[k] >= prev[k] - 1e-9 for k in q)
        prev = q


def test_take_prefix():
    docs = [{"n_tokens": 10}] * 10
    assert len(take_prefix(docs, 25)) == 3
    assert take_prefix(docs, 0) == []


# ---------------------------------------------------------------- decontamination
def test_decontaminator():
    d = Decontaminator(["The quick brown fox jumps over the lazy dog near the river bank"], n=8)
    assert d.is_contaminated("Story: the quick brown fox jumps over the lazy dog near a tree")
    assert not d.is_contaminated("A completely different sentence about cooking rice and lentils at home today")


def test_decontaminator_short_items_and_templates():
    from urdu_llm.data.decontaminate import eval_content

    rec = {"prompt": "اس اردو جملے کا انگریزی میں ترجمہ کریں: «بازار اتوار کو بند رہتا ہے۔»",
           "reference": "Honesty is the best policy.", "open": False}
    contents = eval_content(rec)
    assert "بازار اتوار کو بند رہتا ہے۔" in contents and "Honesty is the best policy." in contents
    assert not any("ترجمہ" in c for c in contents)          # the instruction wrapper is not indexed
    d = Decontaminator(contents, n=8)
    assert d.is_contaminated("Remember: honesty is the best policy, always.")   # short item, whole match
    # same instruction template, different sentence -> NOT contamination
    assert not d.is_contaminated("اس اردو جملے کا انگریزی میں ترجمہ کریں: «آج بارش ہو رہی ہے»")


def test_eval_prompts_file_is_well_formed():
    from urdu_llm.config import REPO_ROOT

    rows = [json.loads(l) for l in open(REPO_ROOT / "eval_prompts" / "bilingual_prompts.jsonl", encoding="utf-8")]
    assert len(rows) >= 50
    assert {r["task"] for r in rows} == {"qa", "summarization", "translation"}
    assert {r["expected_lang"] for r in rows} == {"ur", "en"}
    assert len({r["id"] for r in rows}) == len(rows)


# ---------------------------------------------------------------- source readers
def test_iter_documents_formats(tmp_path):
    (tmp_path / "a.jsonl").write_text(json.dumps({"title": "T", "text": "X"}) + "\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("l1\nl2\n\nl3\n", encoding="utf-8")
    (tmp_path / "c.txt").write_text("".join(f"s{i}\n" for i in range(5)), encoding="utf-8")
    assert list(iter_documents({"name": "a", "path": "a.jsonl", "format": "jsonl", "field": "title,text"},
                               tmp_path)) == ["T\nX"]
    assert list(iter_documents({"name": "b", "path": "b.txt", "format": "txt-blank"}, tmp_path)) == ["l1\nl2", "l3"]
    assert list(iter_documents({"name": "c", "path": "c.txt", "format": "txt-lines", "group_size": 2},
                               tmp_path)) == ["s0\ns1", "s2\ns3", "s4"]
