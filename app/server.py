"""Flask REST API + web UI for the F1 Regulations RAG system.

GENERATED FILE — the source of truth is notebooks/09_flask_api.ipynb.
Run:  python app/server.py   (from the repo root)
"""
import json
import os
import re
import tempfile
import time
from pathlib import Path

import fitz                                            # PyMuPDF — used by /ingest
import requests                                        # Gemini REST calls
import torch
from flask import Flask, jsonify, request, send_from_directory
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct

# ── Configuration + secrets ───────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent          # repo root (app/..)
CONFIG = json.loads((ROOT / "config.json").read_text())

def load_env(path):
    """Tiny .env loader; real environment variables win over the file."""
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())

load_env(ROOT / ".env")
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
HAS_GEMINI = bool(os.environ.get("GOOGLE_API_KEY"))

# ── One-time startup: load models + indexes (NOT per request) ────────────
print(f"[startup] loading models on {DEVICE} …")
embedder = SentenceTransformer(CONFIG["embedding_model"], device=DEVICE)
reranker = CrossEncoder(CONFIG["reranker_model"], device=DEVICE, max_length=512)

QDRANT_URL = os.environ.get("QDRANT_URL")              # server mode in docker
qdrant = QdrantClient(url=QDRANT_URL) if QDRANT_URL else \
         QdrantClient(path=str(ROOT / CONFIG["qdrant_path"]))

CHUNKS_FILE = ROOT / CONFIG["processed_dir"] / "chunks_512.json"
chunks = json.loads(CHUNKS_FILE.read_text())
TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)*")
tokenize = lambda t: TOKEN_RE.findall(t.lower())
bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
SYSTEM_PROMPT = (ROOT / "app" / "system_prompt.txt").read_text()
print(f"[startup] ready: {len(chunks)} chunks, gemini={HAS_GEMINI}")

app = Flask(__name__, static_folder=str(ROOT / "app" / "static"))

# ── LLM provider: Gemini REST with retryDelay-aware fallback chain ────────
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

# Models that hit a persistent 429 (daily quota) are benched for a while so
# subsequent requests skip them instead of re-waiting a retryDelay every time.
# (flagship flashes only get ~20 free requests/day — once one is gone, it's
# gone until tomorrow, and probing it per request wasted ~40s/query.)
_benched: dict[str, float] = {}                        # model -> retry-after epoch
BENCH_SECONDS = 600                                    # re-probe after 10 min

def gemini_generate(system: str, user: str, max_tokens: int) -> tuple[str, str]:
    """Walk the model chain; on 429 honor the server's retryDelay once,
    then bench the model and fall to the next. Returns (text, model_used).

    Chain order is quota-driven (free tier): flagship flashes = 20 req/day,
    3.1-flash-lite = 500/day, gemma-4-31b-it = 1500/day."""
    last_err = None
    for model in CONFIG["gemini_models"]:
        if _benched.get(model, 0) > time.time():        # known-exhausted → skip
            continue
        # Gemma doesn't support system_instruction → prepend to user message.
        if model.startswith("gemma"):
            body = {"contents": [{"role": "user",
                                  "parts": [{"text": system + "\n\n" + user}]}]}
        else:
            body = {"system_instruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}]}
        body["generationConfig"] = {"maxOutputTokens": max_tokens, "temperature": 0.2}
        for attempt in (1, 2):
            resp = requests.post(GEMINI_URL.format(model=model),
                                 params={"key": os.environ["GOOGLE_API_KEY"]},
                                 json=body, timeout=120)
            if resp.status_code == 429:                 # per-minute bucket or daily quota
                last_err = f"{model}:429"
                if attempt == 1:
                    m = re.search(r'"retryDelay":\s*"(\d+)', resp.text)
                    time.sleep(min(int(m.group(1)) + 2 if m else 20, 60))
                    continue
                _benched[model] = time.time() + BENCH_SECONDS   # bench + next model
                break
            if resp.status_code in (500, 503):
                last_err = f"{model}:{resp.status_code}"
                break
            resp.raise_for_status()
            try:
                parts = resp.json()["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts).strip()
            except (KeyError, IndexError):
                last_err = f"{model}:empty"
                break
            if text:
                return text, model
            break
    raise RuntimeError(f"all models exhausted ({last_err})")

# ── Retrieval core (same logic as notebooks 03+04) ────────────────────────
def hybrid_search(query: str, top_k: int) -> list[dict]:
    qvec = embedder.encode(CONFIG["embedding_query_prefix"] + query,
                           normalize_embeddings=True)
    dense = [h.id for h in qdrant.query_points(collection_name=CONFIG["collection_name"],
                                               query=qvec.tolist(), limit=top_k * 2).points]
    s = bm25.get_scores(tokenize(query))
    sparse = [int(i) for i in s.argsort()[::-1][:top_k * 2] if s[i] > 0]
    fused = {}
    for lst in (dense, sparse):
        for rank, cid in enumerate(lst):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (CONFIG["rrf_k"] + rank + 1)
    return [chunks[cid] for cid in sorted(fused, key=lambda c: -fused[c])[:top_k]]

def rerank(query: str, cands: list[dict], top_n: int) -> list[dict]:
    scores = reranker.predict([(query, c["text"]) for c in cands])
    ranked = sorted(zip(cands, scores), key=lambda x: -x[1])[:top_n]
    return [{**c, "rerank_score": float(s)} for c, s in ranked]

def doc_tag(source: str) -> str:
    return source.replace("fia_2026_", "").replace(".pdf", "")

# ── Routes ────────────────────────────────────────────────────────────────
@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")

@app.get("/health")
def health():
    return jsonify({"status": "ok", "chunks": len(chunks),
                    "collection": CONFIG["collection_name"], "device": DEVICE,
                    "generation_enabled": HAS_GEMINI,
                    "models": CONFIG["gemini_models"]})

@app.post("/query")
def query():
    body = request.get_json(silent=True) or {}
    question = body.get("question", "").strip()
    if not question:
        return jsonify({"error": "body must include a non-empty 'question'"}), 400
    top_k = int(body.get("top_k", CONFIG["top_k_final"]))

    context = rerank(question, hybrid_search(question, CONFIG["top_k_retrieval"]), top_k)
    answer, model = None, None
    if HAS_GEMINI:
        blocks = [f"[{doc_tag(c['source'])}, p.{c['page']}]\n{c['text']}" for c in context]
        user = ("Regulation excerpts:\n\n" + "\n\n---\n\n".join(blocks)
                + f"\n\n---\n\nQuestion: {question}")
        try:
            answer, model = gemini_generate(SYSTEM_PROMPT, user, CONFIG["llm_max_tokens"])
        except RuntimeError as e:                       # every model exhausted
            answer, model = None, f"unavailable ({e})"
    return jsonify({"question": question, "answer": answer, "model": model,
                    "note": None if HAS_GEMINI else "set GOOGLE_API_KEY to enable generated answers",
                    "sources": [{"source": c["source"], "page": c["page"],
                                 "doc": doc_tag(c["source"]),
                                 "score": round(c["rerank_score"], 3),
                                 "text": c["text"][:400]} for c in context]})

@app.post("/ingest")
def ingest():
    global bm25
    if "file" not in request.files:
        return jsonify({"error": "upload a PDF as multipart field 'file'"}), 400
    f = request.files["file"]
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        f.save(tmp.name)
        doc = fitz.open(tmp.name)
        new_chunks, max_chars = [], CONFIG["chunk_size_tokens"] * 4
        for pno in range(len(doc)):
            text = re.sub(r"\s+", " ", doc[pno].get_text()).strip()
            for i in range(0, len(text), max_chars):
                piece = text[i:i + max_chars]
                if len(piece) > 40:
                    new_chunks.append({"chunk_id": len(chunks) + len(new_chunks),
                                       "source": f.filename, "page": pno + 1,
                                       "text": piece})
        doc.close()
    if not new_chunks:
        return jsonify({"error": "no extractable text found in that PDF"}), 422
    vectors = embedder.encode([c["text"] for c in new_chunks], normalize_embeddings=True)
    qdrant.upsert(collection_name=CONFIG["collection_name"],
                  points=[PointStruct(id=c["chunk_id"], vector=v.tolist(),
                                      payload={"source": c["source"], "page": c["page"],
                                               "text": c["text"]})
                          for c, v in zip(new_chunks, vectors)])
    chunks.extend(new_chunks)
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    CHUNKS_FILE.write_text(json.dumps(chunks, ensure_ascii=False))
    return jsonify({"ingested": f.filename, "new_chunks": len(new_chunks),
                    "total_chunks": len(chunks)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8008)), threaded=False)
