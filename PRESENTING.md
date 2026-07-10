# Running, Testing & Presenting This Project

A practical guide: how to start the system, how to prove it works, and how to
explain it to an interviewer, professor, or teammate in 30 seconds or 10 minutes.

---

## 1 · Run it

```bash
cd RAG
pip install -r requirements.txt          # first time only
python3 app/server.py                    # loads models ~20s
# → open http://localhost:8008
```

One process serves everything: the WebGL UI, the REST API, and Gemini
generation (key read from the gitignored `.env`).

**In the UI:**
- Type a question in the bottom dock → **RUN** (or Enter)
- Click any citation chip (`sporting_regulations · p.10`) → the exact
  regulation excerpt that backs the claim expands
- Drag **any PDF onto the page** → it's ingested into the live corpus;
  the header chunk-counter updates
- The **engine badge** shows which Gemini model answered — it changes as
  free-tier daily quotas run out and the fallback chain steps down

**Docker alternative:** `docker compose up --build` (real Qdrant server + API/UI).

## 2 · Test it (four layers, weakest to strongest)

**Layer 1 — smoke test (30 seconds).** Ask three questions in the UI:
1. `What is the minimum mass of the car during Qualifying?`
   → expect *726 kg plus the Nominal Tyre Mass* with `[technical_regulations, p.60]`
2. `What is defined in Article C8.5.4?`
   → exact-token query; BM25 is doing the work here, embeddings alone fail it
3. `How much does a Monaco GP ticket cost?`
   → expect an explicit **refusal** — the corpus doesn't cover it, and the
   system must say so instead of answering from the model's world knowledge

**Layer 2 — API test.**
```bash
curl -s localhost:8008/health
curl -s -X POST localhost:8008/query -H 'Content-Type: application/json' \
     -d '{"question":"What penalty does a driver get for a false start?"}'
```
Check the JSON: every source carries `source`, `page`, `score`; the answer's
citations must match retrieved pages.

**Layer 3 — the eval pipeline (one command, the real proof).**
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/07_evaluation.ipynb
```
Recomputes hit rate@5 and MRR@5 over all 78 page-verified questions, plus
faithfulness / relevance / refusal-accuracy / citation-validity on a seeded
20-question subset (set `RUN_GENERATION_SUBSET = None` inside for all 90).

**Layer 4 — the ablation (what each component is worth).**
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/08_experiments.ipynb
```
Regenerates the 6-configuration results table in `eval/results_table.md`.

## 3 · Explain it — the 30-second pitch

> "I built a question-answering system over the FIA 2026 Formula 1 rulebook —
> eight official documents, about 690 pages. You ask a question, it answers with
> page-level citations you can click and verify. The part that makes it
> different: I built an **evaluation pipeline with 78 machine-verified
> questions**, so I can tell you it retrieves the right page **96.2% of the
> time**, and show exactly what each component — BM25, embeddings, the
> reranker — contributes to that number. Most RAG demos can't answer
> 'how good is it?' with anything but vibes. Mine answers with a table."

## 4 · The 5-minute walkthrough (architecture + numbers)

Walk through the pipeline left to right; each stage is one notebook:

1. **Ingestion (nb 01)** — PyMuPDF parses PDFs *page by page* (page numbers are
   sacred — citations depend on them). Two real bugs found by looking at raw
   output: repeated page-header boilerplate, and Unicode ligatures (`ﬁfteen`)
   that silently break keyword search. Hand-rolled recursive chunker, ~40
   lines, no LangChain.
2. **Indexing (nb 02)** — bge embeddings into Qdrant (embedded mode; no Docker
   needed for dev). Model choice was a *hardware* story: bge-large thrashed an
   8 GB M3 into 5 GB of swap; bge-small embeds the corpus in under a minute.
3. **Hybrid retrieval (nb 03)** — dense vectors + BM25 fused with Reciprocal
   Rank Fusion. They fail in opposite places: embeddings understand
   *"how heavy must the car be"* → "minimum mass", but only BM25 finds
   `Article C8.5.4` (a rare exact token). Hybrid takes both wins.
4. **Reranking (nb 04)** — a cross-encoder reads the top-20 (query, chunk)
   pairs *together* and keeps the best 5. Cheap-fast-model-first, then
   expensive-accurate-model on the shortlist — the classic two-stage design.
5. **Generation (nb 05)** — Gemini via plain REST behind a quota-aware
   fallback chain. The prompt demands citations in the same `[doc, p.N]`
   format the excerpts are labelled with, and an exact refusal sentence when
   the context lacks the answer.
6. **Evaluation (nb 06–08)** — the differentiator. 78 questions written *from*
   the corpus, each carrying an exact quote + page that a script verifies
   against the document — no unverifiable gold answers. Plus 12 unanswerable
   traps. Results:

   | Configuration | Hit rate@5 | MRR@5 |
   |---|---|---|
   | dense-only | 87.2% | 0.667 |
   | hybrid (RRF) | 94.9% | 0.789 |
   | **hybrid + rerank** | **96.2%** | **0.827** |

   Hybrid = +7.7 points over dense-only. The reranker pushes evidence toward
   rank 1 (MRR), where the LLM actually pays attention. Candidate recall @20
   is 98.7% — the right page is almost always *somewhere* in the top 20.

7. **Serving (nb 09)** — Flask serves a REST API and a Three.js web UI from
   one process; drag-and-drop PDF ingestion grows the corpus at runtime.

## 5 · Questions people will ask (and honest answers)

**"Why are the scores so high?"** — The eval questions were written from the
corpus text (that's what makes them machine-verifiable). Natural user queries
would score lower in absolute terms. The *relative* comparison between
configurations — the point of the table — is unaffected. Say this before
they ask; honesty about it is more impressive than the number.

**"Why not LangChain / LlamaIndex?"** — The whole pipeline is ~300 lines of
explainable code. A framework would hide exactly the parts this project
exists to demonstrate (chunking, fusion, reranking). No dependency does
anything here that isn't visible on one screen.

**"Why BM25 in 2026?"** — Regulation text is full of rare exact tokens
(article numbers, acronyms) that embeddings blur. The ablation quantifies it:
+7.7 points of hit rate over dense-only.

**"What breaks it?"** — Multi-hop questions ("compare the 2026 and 2025 tyre
rules"), tables/diagrams in the PDFs (text-only extraction), and questions
whose answers span pages (chunks never cross page boundaries — a deliberate
trade for exact citations).

**"What was the hardest part?"** — Point at `JOURNEY.md`: Cloudflare-blocked
downloads, ligature bugs, an 8 GB laptop vs a 1.3 GB embedding model,
free-tier 429 semantics (per-minute vs daily), thinking models eating tiny
token budgets, and a PyPI package named `fitz` overwriting PyMuPDF. Real
engineering is the failure log, not the architecture diagram.

## 6 · What to show in a live demo (90 seconds)

1. Open `http://localhost:8008` — let the ice-core scene land for a beat.
2. Ask the **pit lane speed limit** question → cited answer appears, click a
   chip → show the regulation text backing the claim. *"Every claim is
   traceable to a page."*
3. Ask the **Monaco ticket price** → refusal. *"It knows what it doesn't
   know — 12 of my 90 eval questions test exactly this."*
4. Drag a PDF onto the page → corpus counter ticks up. *"Live ingestion."*
5. Open the README results table. *"And here's the part nobody else has —
   the numbers."*
