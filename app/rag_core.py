"""Core text-processing utilities for the F1 Regulations RAG system.

GENERATED FILE — source of truth: notebooks/01_ingestion.ipynb (cleaning &
chunking) and notebooks/03_hybrid_retrieval.ipynb (tokeniser, RRF) — every
function here is explained line-by-line in those notebooks.
"""
import re

# ── Cleaning (see notebook 01) ────────────────────────────────────────────
HEADER_PATTERNS = [
    re.compile(r"^SECTION [A-Z]\s*:.*$"),
    re.compile(r"^\d{4} Formula 1.*Regulat.*$"),
    re.compile(r"^©\s*\d{4} Fédération.*$"),
    re.compile(r"^\d{1,2} \w+ \d{4}\s*$"),
    re.compile(r"^Issue \d+\s*$"),
    re.compile(r"^Version \d+\.\d+.*$"),
    re.compile(r"^[A-Z]\d{1,3}\s*$"),
    re.compile(r"^\d{1,3}\s*$"),
    re.compile(r"^\d{1,2}(st|nd|rd|th)\s*$"),
    re.compile(r"^0\s*[A-Z]?\s*$"),
    re.compile(r"^[A-Z]\s*$"),
]

LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl",
                           "’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                           "‐": "-", "−": "-", "\xa0": " "})

def clean_page_text(raw: str) -> str:
    """Strip FIA boilerplate lines and normalise unicode for one page."""
    raw = raw.translate(LIGATURES)
    kept = []
    for line in raw.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if any(pat.match(stripped) for pat in HEADER_PATTERNS):
            continue
        kept.append(stripped)
    return re.sub(r"[ \t]{2,}", " ", "\n".join(kept))

# ── Recursive chunking (see notebook 01) ──────────────────────────────────
SEPARATORS = ["\n\n", "\n", ". ", " ", ""]

def recursive_split(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    for sep in SEPARATORS:
        if sep == "":
            return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]
        if sep not in text:
            continue
        parts = text.split(sep)
        if len(parts) == 1:
            continue
        pieces, buf = [], ""
        for part in parts:
            candidate = buf + sep + part if buf else part
            if len(candidate) <= max_chars:
                buf = candidate
            else:
                if buf:
                    pieces.append(buf)
                if len(part) > max_chars:
                    pieces.extend(recursive_split(part, max_chars))
                    buf = ""
                else:
                    buf = part
        if buf:
            pieces.append(buf)
        return [p for p in pieces if p.strip()]
    return [text]

def chunk_pages(pages: list[dict], chunk_tokens: int, overlap_tokens: int,
                start_id: int = 0) -> list[dict]:
    """Chunk page records ({source,page,text}) with intra-page overlap."""
    max_chars, overlap_chars = chunk_tokens * 4, overlap_tokens * 4
    chunks = []
    for rec in pages:
        prev_tail = ""
        for piece in recursive_split(rec["text"], max_chars):
            body = (prev_tail + " " + piece).strip() if prev_tail else piece
            chunks.append({"chunk_id": start_id + len(chunks),
                           "source": rec["source"], "page": rec["page"],
                           "text": body})
            prev_tail = piece[-overlap_chars:] if overlap_chars else ""
    return chunks

# ── Sparse tokeniser + RRF (see notebook 03) ─────────────────────────────
TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")

def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())

def rrf_fuse(result_lists: list[list[int]], k: int = 60) -> list[int]:
    scores = {}
    for lst in result_lists:
        for rank, cid in enumerate(lst):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return [cid for cid, _ in sorted(scores.items(), key=lambda x: -x[1])]

# ── Citations (see notebooks 05/07) ──────────────────────────────────────
CITE_RE = re.compile(r"\[([a-z_0-9]+),\s*p\.(\d+)\]")

def doc_tag(source: str) -> str:
    return source.replace("fia_2026_", "").replace(".pdf", "")

def check_citations(answer: str, retrieved: list[dict]) -> tuple[int, int]:
    """(valid, total) citations — valid = cited (doc, page) was retrieved."""
    given = {(doc_tag(c["source"]), c["page"]) for c in retrieved}
    cites = CITE_RE.findall(answer)
    return sum(1 for d, p in cites if (d, int(p)) in given), len(cites)
