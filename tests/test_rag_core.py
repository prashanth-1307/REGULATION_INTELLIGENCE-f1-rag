"""Unit tests for app/rag_core.py — the shared cleaning/chunking/fusion core.

rag_core is generated from the notebooks (source of truth: notebooks 01 & 03)
and imports nothing but `re`, so these tests run in CI without torch/models.
Each test encodes a bug this project actually hit (see JOURNEY.md).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
from rag_core import (chunk_pages, check_citations, clean_page_text,
                      recursive_split, rrf_fuse, tokenize)


# ── cleaning: every entry here is a real landmine from the FIA PDFs ───────
def test_strips_fia_header_block():
    raw = ("SECTION B: SPORTING REGULATIONS \n \nB10 \n"
           "2026 Formula 1: Sporting Regulations \n"
           "©2026 Fédération Internationale de l'Automobile \n"
           "28 April 2026\nIssue 06\n"
           "Actual regulation content survives.")
    assert clean_page_text(raw) == "Actual regulation content survives."


def test_ligatures_normalised_for_bm25():
    # JOURNEY Entry 5: the PDFs encode "fi" as U+FB01 — BM25 would never match
    assert "fifteen" in clean_page_text("ﬁfteen (15) minutes")


def test_nbsp_and_unicode_hyphens_normalised():
    # JOURNEY Entries 13/16: PU Tech doc uses NBSP everywhere and U+2010 in "MGU‐K"
    cleaned = clean_page_text("Issue\xa07\xa0\nMGU‐K torque limit applies here always")
    assert "Issue" not in cleaned            # header matched despite NBSP
    assert "MGU-K" in cleaned                # ASCII hyphen restored


def test_version_watermark_and_provisions_title_stripped():
    raw = ("Version 1.0 WIP\n2026 Formula 1: General Regulatory Provisions\n"
           "Substantive text stays in place.")
    assert clean_page_text(raw) == "Substantive text stays in place."


# ── recursive chunking ─────────────────────────────────────────────────────
def test_split_respects_max_chars():
    text = "word " * 1000
    assert all(len(p) <= 100 for p in recursive_split(text, 100))


def test_split_prefers_paragraph_boundaries():
    text = "para one is here.\n\npara two is here.\n\npara three is here."
    pieces = recursive_split(text, 40)
    assert pieces[0].startswith("para one")
    assert not pieces[0].endswith("para")    # no mid-word cut when \n\n exists


def test_chunks_never_cross_pages_and_keep_page_numbers():
    pages = [{"source": "a.pdf", "page": 1, "text": "x" * 50},
             {"source": "a.pdf", "page": 2, "text": "y" * 50}]
    chunks = chunk_pages(pages, chunk_tokens=10, overlap_tokens=0)
    for c in chunks:                          # page attribution must be exact —
        assert set(c["text"]) <= {"x"} or set(c["text"]) <= {"y"}  # never mixed
    assert {c["page"] for c in chunks} == {1, 2}


def test_chunk_ids_continue_from_start_id():
    pages = [{"source": "a.pdf", "page": 1, "text": "hello world"}]
    assert chunk_pages(pages, 512, 64, start_id=100)[0]["chunk_id"] == 100


# ── tokeniser + RRF ────────────────────────────────────────────────────────
def test_tokenizer_keeps_article_numbers_whole():
    # the whole reason BM25 wins exact-identifier queries (notebook 03)
    assert "c8.5.4" in tokenize("as defined in Article C8.5.4 of the rules")


def test_rrf_rewards_agreement_between_rankers():
    # doc 3 is mid-ranked by BOTH lists → must beat docs each list ranks #1
    fused = rrf_fuse([[1, 3, 4], [2, 3, 5]], k=60)
    assert fused[0] == 3


# ── citation checking ──────────────────────────────────────────────────────
def test_citation_validity_catches_invented_pages():
    retrieved = [{"source": "fia_2026_sporting_regulations.pdf", "page": 10}]
    ok = "The limit is 80km/h [sporting_regulations, p.10]."
    fake = "The limit is 80km/h [sporting_regulations, p.99]."
    assert check_citations(ok, retrieved) == (1, 1)
    assert check_citations(fake, retrieved) == (0, 1)
