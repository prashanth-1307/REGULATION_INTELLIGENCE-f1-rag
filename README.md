# 🏎️ F1 Regulations RAG — Document Q&A with an Evaluation Pipeline

Ask questions about the **FIA 2026 Formula 1 regulations** — eight official
documents, ~690 pages: Sporting, Technical, Power Unit Sporting & Technical,
General Provisions, Operational, and both Financial Regulations (team and PU
cost caps) — and get answers with **page-level citations**, backed by an
evaluation pipeline that proves the system works with numbers, not vibes.

> *"What is the minimum mass of the car during Qualifying?"*
> → "726 kg plus the Nominal Tyre Mass **[technical_regulations, p.60]**"

---

## 📊 Results (the part almost nobody has)

Measured on **102 manually verified questions** with exact page-level ground
truth (a *hit* requires retrieving the right **page** of the right
**document**), plus 17 unanswerable trap questions — 119 in total, spanning
all 8 documents. Full methodology in
[notebook 06](notebooks/06_eval_dataset.ipynb) and
[notebook 08](notebooks/08_experiments.ipynb).

| Chunk size | Strategy | Hit rate@5 | MRR@5 |
|---|---|---|---|
| 256 tok | dense-only | 83.3% | 0.621 |
| 256 tok | hybrid (RRF) | 85.3% | 0.713 |
| 256 tok | **hybrid + rerank** *(default)* | **95.1%** | **0.795** |
| 512 tok | dense-only | 80.4% | 0.603 |
| 512 tok | hybrid (RRF) | 91.2% | 0.742 |
| 512 tok | hybrid + rerank | 92.2% | 0.791 |

**What the table says:**

- **Hybrid retrieval and the reranker together lift hit rate from ~82% to
  95%.** BM25 rescues exact-token queries (article numbers like `C8.5.4`,
  acronyms, verbatim phrases) that embeddings blur; the cross-encoder then
  pushes the right page toward rank 1.
- **The reranker earns its keep most at 256 tokens** — it lifts that config
  from 85.3% → 95.1% hit@5 (+9.8 points). Smaller chunks give the
  cross-encoder cleaner units to score, which is why 256+rerank is the default
  and beats 512+rerank (92.2%). On the earlier 3-document corpus 512 won; more
  documents flipped it — an argument for measuring, not assuming.
- **Candidate recall @20 is 99.0%** — the gold page is almost always
  *somewhere* in hybrid's top 20; ranking it into the top 5 is the reranker's job.

### Robustness: when users don't speak "regulation"

The eval questions were written *from* the corpus, so their wording overlaps
the source text — which flatters retrieval. To measure the effect, every
answerable question was LLM-paraphrased into casual fan-speak (*"What is the
minimum mass of the car during Qualifying?"* → *"how heavy does an f1 car have
to be in quali?"*) and retrieval was re-run:

| Question wording | Hit rate@5 | MRR@5 |
|---|---|---|
| Original (corpus-derived) | 95.1% | 0.795 |
| **Paraphrased (natural)** | **56.9%** | 0.355 |

That **38-point drop is the most honest number in this repo.** It's a *lower
bound* on real robustness (the paraphrases are aggressive and some drift in
meaning), but it quantifies what most RAG demos hide: scores measured on
corpus-derived questions overstate real-world performance. The paraphrases are
committed in `eval/paraphrases.json` for inspection.

**Generation quality** (Gemini, LLM-as-judge on a seeded 20-question subset —
15 answerable + 5 unanswerable traps; judge runs on a different model than the
answerer to avoid self-preference):

| Metric | Score | What it means |
|---|---|---|
| Faithfulness | **100%** | every claim in every answer was supported by the retrieved excerpts |
| Answer relevance | **100%** | every answer addressed the question asked |
| Refusal accuracy | **5/5** | all unanswerable trap questions produced an explicit refusal instead of a hallucination |
| Citation validity | **27/27** | every `[doc, p.N]` citation pointed at a page that was actually retrieved |

(`RUN_GENERATION_SUBSET = None` in notebook 07 runs the full 90-question set —
kept to a subset here because flagship Gemini free tiers allow ~20 requests/day.
**Caveats on these subset numbers**: n=15/5 is small — a 95% CI on 15/15 is
roughly [78%, 100%] — and quota fallback pushed the judge onto the same model
that wrote the answers. They were also measured against the original
3-document index. Treat them as a smoke test, not a benchmark; the retrieval
table above is the load-bearing evidence.)

Generation runs on **Gemini** (REST, no SDK) behind a free-tier-aware fallback
chain — `gemini-3.5-flash → 3.1-flash-lite → 2.5-flash → gemma-4-31b-it` — that
honors per-minute `retryDelay`s, benches a model on daily-quota 429s, and skips
model ids that 404. The chain order came from reading the actual quota
dashboard: flagship flashes get 20 requests/day free; the lite models get
500–1,500 (see [JOURNEY.md](JOURNEY.md), Entry 12).

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Ingestion["01–02 · Offline indexing"]
        PDF[FIA PDFs] --> Parse["PyMuPDF parse<br/>+ header/ligature cleaning<br/>(page numbers preserved)"]
        Parse --> Chunk["Recursive chunking<br/>256 tok / 32 overlap<br/>(configurable)"]
        Chunk --> Embed["bge embeddings"] --> Q[(Qdrant)]
        Chunk --> BM[(BM25 index)]
    end
    subgraph Query["03–05 · Query path"]
        U[Question] --> D["Dense search"] & S["Sparse BM25"]
        Q --> D
        BM --> S
        D & S --> RRF["Reciprocal Rank Fusion<br/>top 20"]
        RRF --> RR["Cross-encoder rerank<br/>top 5"]
        RR --> LLM["Gemini (fallback chain)<br/>+ citation rules + refusal instruction"]
        LLM --> A["Answer with [doc, p.N] citations"]
    end
    Eval["06–08 · Eval: 119 verified Qs<br/>hit@5, MRR, LLM-judge"] -.measures.-> Query
```

## Why this project stands out

1. **The results table above** — ablations over 6 configurations on a
   page-level-verified eval set.
2. **A machine-verified eval dataset** — all 102 answerable questions carry an
   exact quote + page that a checker asserts against the corpus
   ([eval/eval_set.json](eval/eval_set.json)). No unverifiable gold answers.
3. **Unanswerable-question handling** — 17 trap questions measure whether the
   "answer only from context" instruction survives temptation.
4. **Page-level citations** that are *checkable*: the eval regex-extracts every
   `[doc, p.N]` and verifies the cited page was actually retrieved.
5. **A written build journal** — [JOURNEY.md](JOURNEY.md) logs every decision,
   failure, and workaround (Cloudflare-blocked downloads, ligature bugs,
   an 8 GB laptop vs a 1.3 GB embedding model…).

## Repository layout

```
├── notebooks/                  ← ALL project code lives here, heavily commented
│   ├── 01_ingestion.ipynb      ← PDFs → cleaned, page-tagged chunks
│   ├── 02_indexing.ipynb       ← chunks → bge vectors → Qdrant
│   ├── 03_hybrid_retrieval.ipynb ← dense + BM25 + RRF
│   ├── 04_reranking.ipynb      ← cross-encoder top-20 → top-5
│   ├── 05_generation.ipynb     ← Gemini + citations + refusals
│   ├── 06_eval_dataset.ipynb   ← the 119-question eval set, verified
│   ├── 07_evaluation.ipynb     ← hit@5, MRR, LLM-judge (one command)
│   ├── 08_experiments.ipynb    ← the ablation table above
│   └── 09_flask_api.ipynb      ← writes+tests app/server.py & UI & Docker files
├── app/
│   ├── server.py               ← Flask REST API + UI host (generated by nb 09)
│   ├── static/index.html       ← the WebGL UI (generated by nb 09)
│   └── system_prompt.txt       ← the generation rules
├── eval/
│   ├── eval_set.json           ← 102 answerable + 17 unanswerable questions
│   ├── experiment_results.json / results_table.md
├── data/raw/                   ← download_regulations.sh (PDFs are © FIA, not committed)
├── data/processed/             ← pages.json, chunks_{512,256}.json
├── config.json                 ← every knob in one place
├── JOURNEY.md                  ← the build journal
├── Dockerfile / docker-compose.yml (generated by nb 09)
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt

# Build the pipeline (each notebook is also readable as a chapter):
bash data/raw/download_regulations.sh      # fetch the © FIA PDFs (notebook 01 only)
jupyter nbconvert --to notebook --execute --inplace notebooks/01_ingestion.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_indexing.ipynb

# Evaluate everything with ONE command:
jupyter nbconvert --to notebook --execute --inplace notebooks/07_evaluation.ipynb

# Run the ablation experiments:
jupyter nbconvert --to notebook --execute --inplace notebooks/08_experiments.ipynb

# Serve everything (API + web UI):
echo 'GOOGLE_API_KEY=…' > .env             # optional — retrieval works without
python app/server.py                        # → http://localhost:8008
```

The UI at `http://localhost:8008` is a single Formula-1-themed WebGL page:
a spinning carbon tyre and a speed-tunnel that accelerates while the pipeline
works, a five-light start gantry that goes "lights out" when the answer lands,
citation chips styled as tyre compounds, and a telemetry-style latency readout.
Ask in the dock, click a chip to see the regulation excerpt behind a claim, or
**drop any PDF onto the page** to ingest it live. Answers stream token-by-token,
and the engine badge shows which Gemini model responded as the chain falls back.

### REST API

```bash
curl -s localhost:8008/health
curl -s -X POST localhost:8008/query \
     -H 'Content-Type: application/json' \
     -d '{"question": "What is the pit lane speed limit?"}'
curl -s -X POST localhost:8008/ingest -F file=@some_regulations.pdf
```

### Docker

```bash
docker compose up --build
# Qdrant server + Flask API/UI (:8008)
```

For a free-tier cloud deploy (Hugging Face Spaces / Render), push this repo and
point the service at the Dockerfile; models (~250 MB in the default small-model
profile) download on first boot into the `hf_cache` volume.

## Configuration

Everything tunable lives in [config.json](config.json): chunk size/overlap,
embedding model (default `bge-small-en-v1.5` — see JOURNEY.md Entry 6 for why
the planned `bge-large` lost to an 8 GB laptop; swapping back is a two-line
change), reranker, RRF constant, top-k values, and the Gemini fallback chain
(`gemini_models`). Secrets live in a gitignored `.env` (`GOOGLE_API_KEY`).

## Honest limitations

- The eval questions were written *from* the corpus text, which flatters
  retrieval; the paraphrase robustness table above quantifies the gap (95% →
  57%). The trade for corpus-derived wording is exact, machine-verifiable
  page-level ground truth.
- Generation metrics are LLM-as-judge, not human-graded. The judge (Gemma)
  runs on a different model family than the answerer (Gemini) to avoid
  self-preference, and binomial metrics carry 95% confidence intervals — but
  an LLM judge is still a proxy for human judgment.
- The FIA International Sporting Code is deliberately excluded: the official
  PDF is bilingual (French/English side by side), which scrambles text
  extraction.
- Answers span a single page at most (chunks never cross page boundaries — a
  deliberate trade for exact citations), so genuinely multi-page or multi-hop
  questions are out of scope.
