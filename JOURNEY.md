# Build Journal — F1/FIA Regulations RAG

A running log of decisions, failures, and workarounds while building this project.
Newest entries at the bottom. Everything here actually happened — nothing is
reconstructed after the fact.

---

## Entry 1 — Framing the project

**Goal:** a RAG Q&A system trained on Formula 1 / FIA rules and regulations,
with page-level citations and an evaluation pipeline that proves quality with
numbers, not vibes.

**Constraints we chose (or were given):**

| Decision | Why |
|---|---|
| All code lives in `.ipynb` notebooks | Requirement — the notebooks *are* the deliverable. Each pipeline stage is one notebook, heavily commented, executable top-to-bottom. Shared artifacts (chunks, index) are persisted to disk so notebooks compose like pipeline stages. |
| Flask instead of FastAPI | Requirement. Costs us auto-generated OpenAPI docs and async, but for two endpoints (`/ingest`, `/query`) it makes zero practical difference. The Flask app source is written *from* a notebook via `%%writefile` so the "all code in notebooks" rule still holds. |
| Qdrant in **embedded local mode** (`QdrantClient(path=...)`), not Docker | You can run Qdrant as a server in Docker, but for a dev loop inside notebooks the embedded mode is one less moving part: no container, no ports, same API. The docker-compose file still ships a real Qdrant server for deployment. Trade-off: embedded mode allows only one client at a time (file lock), which bit us later — see Entry 13. |
| Recursive character chunking (hand-rolled, ~40 lines) | We could import LangChain's `RecursiveCharacterTextSplitter`, but pulling in all of LangChain for one function is exactly the kind of dependency bloat this project avoids. Writing it ourselves also means we can explain every line — which is the point. |

## Entry 2 — Getting the FIA PDFs (first failure of the project)

Plan: download the 2026 F1 regulations straight from fia.com with `curl`.

**Failure #1:** `https://www.fia.com/regulation/category/110` → **HTTP 403**.
The FIA website sits behind Cloudflare bot protection. Browser user-agent
headers don't help; the direct PDF URLs on `www.fia.com` 403 as well — the
"PDF" we downloaded was actually a 13 KB Cloudflare challenge HTML page.
Lesson: always `file *.pdf` after downloading — a 200-looking file can be an
HTML error page in disguise.

**Workaround that worked:** two of them, actually.

1. **`api.fia.com`** hosts the same documents *without* the Cloudflare wall.
   `https://api.fia.com/system/files/documents/...` returned real PDFs.
2. **statsf1.com** mirrors the current regulations at stable URLs
   (`/reglement/sportif.pdf`, `/reglement/technique.pdf`).

**Unexpected win:** the statsf1 mirror had a *newer* issue of the Sporting
Regulations (Issue 06, 28 April 2026) than api.fia.com (Issue 03, 31 July
2025). We kept the newer one and deleted the older one — keeping both would
put two near-identical copies of every article in the index, and retrieval
would happily return both, wasting reranker slots on duplicates.

**Final corpus (~370 pages):**

| File | Pages | What it is |
|---|---|---|
| `fia_2026_sporting_regulations.pdf` | 94 | 2026 F1 Sporting Regulations, Issue 06 |
| `fia_2026_technical_regulations.pdf` | 260 | 2026 F1 Technical Regulations, Issue 17 |
| `fia_2026_power_unit_sporting_regulations.pdf` | 16 | 2026 F1 Power Unit Sporting Regulations, Issue 5 |

(The 2026 Financial Regulations 404'd on the mirror — noted as a future
addition, not a blocker.)

## Entry 3 — No LLM API key in the build environment

Before writing any generation code we tested whether the Anthropic SDK could
authenticate: it can't — no `ANTHROPIC_API_KEY`, no auth token, no stored
profile. Rather than fake the outputs, we split the project into two zones:

- **Runs end-to-end right now (no LLM needed):** ingestion, indexing, hybrid
  retrieval, reranking, retrieval evaluation (hit rate@5, MRR), all retrieval
  experiments, and the Flask API's retrieval path.
- **Fully coded but gated on a key:** answer generation, unanswerable-question
  handling tests, and LLM-as-judge faithfulness/relevance scoring. Each of
  these notebooks checks for the key and prints exactly what to do to enable
  the cells.

This is honestly a healthy constraint: it forces the *retrieval* quality story
(the part almost nobody measures) to stand on its own.

## Entry 4 — Dropping RAGAS for a hand-rolled LLM-as-judge

The original plan said "RAGAS or your own LLM-as-judge". We went with our own,
for three reasons:

1. RAGAS pulls in LangChain + LangChain-community as dependencies — a huge
   surface area for two numbers (faithfulness, answer relevance).
2. RAGAS defaults to OpenAI models and needs adapter shims to run on Claude.
3. The actual metrics are ~30 lines of prompting each: faithfulness = "is
   every claim in the answer supported by the retrieved context?", relevance =
   "does the answer address the question?". Writing them ourselves means we
   can show the judge prompts in the repo and explain them line by line —
   which a black-box import can't do.

## Entry 5 — Two dirt problems in the extracted text

Printed a raw page before writing any cleaning code and found:

1. **Repeated page headers** — every page carries an 8-line boilerplate block
   (section title, copyright, issue date, a page label like `B10`). Left in,
   it wastes embedding capacity and wrecks BM25 term statistics.
2. **Unicode ligatures** — the PDFs encode `fi` as the single glyph `ﬁ`
   (U+FB01), so the raw text says `ﬁfteen`. Embeddings partially survive
   this; **BM25 does not** — a user typing "fifteen" would never match. One
   `str.translate` table fixes ligatures and smart quotes in one pass.

Both fixes live in notebook 01. The lesson is old but evergreen: *look at
your data before processing it.*

## Entry 6 — bge-large vs an 8 GB MacBook (second failure)

Chosen on paper: `bge-large-en-v1.5` embeddings + `bge-reranker-v2-m3`
reranker (both downloaded fine, ~3.5 GB total). Reality: the build machine is
an **Apple M3 with 8 GB of unified memory**. Embedding 634 chunks ran 10+
minutes at ~11% CPU with **5.3 GB of swap in use** — the model didn't fit,
so macOS thrashed pages instead of computing. And the reranker is *bigger*,
and evaluation runs it on thousands of (query, chunk) pairs.

Killed the run. Switched `config.json` to `bge-small-en-v1.5` (133 MB,
384-dim) + `ms-marco-MiniLM-L-6-v2` (22 M params) — the full corpus now
embeds in under a minute and a reranked query takes well under a second.
The big models remain a two-line config change for machines with ≥16 GB.

**Lesson:** model choice is a *hardware* decision, not just a leaderboard
decision. A config-driven pipeline turns "we picked the wrong model" from a
refactor into a two-line edit. (And retrieval quality is measured, not
assumed — the eval in notebooks 07–08 scores whatever models the config
names.)

## Entry 7 — No API key → a better eval set than planned

The standard recipe for a RAG eval set is "LLM-generate candidate Q/A pairs,
manually verify." With no key available, we mined facts directly from the
parsed corpus (~70 targeted searches: mass limits, penalties, qualifying
formats, tyre rules, PU allocation…), wrote each question *from the actual
passage*, and attached a `verify_substring` — an exact quote — plus source
and page to every entry. A checker asserts the quote appears on the cited
page; entries that fail cannot ship. All 78 answerable entries verified on
the first run, and 12 unanswerable traps round out the set of 90.

Why this is better than the LLM recipe: gold answers can't inherit
plausible-but-stale pre-training knowledge. Example that would have bitten
us: general F1 knowledge says minimum mass is 798 kg — the 2026 regulations
say **724/726 kg + Nominal Tyre Mass**. A memory-written gold answer would
have been confidently wrong.

## Entry 8 — A cleaning bug caught by reading the output

The indexing smoke test printed a retrieved chunk that began
`© 2023 Fédération Internationale…` — the copyright line was supposed to be
stripped. Cause: the Power Unit regulations write it as `© 2023` (with a
space) while the other two documents write `©2026`; the regex `^©\d{4}`
missed the spaced variant. One `\s*` fixed it, re-ran ingestion → eval-set
re-verification → re-indexing (the whole chain takes ~90 seconds with the
small models — fast pipelines get re-run, slow ones accumulate rot).

Also in this episode: a compound shell command silently no-op'd because it
ran `jupyter nbconvert notebooks/…` from the wrong working directory, so for
a while we were verifying the eval set against a *stale* `pages.json`.
Everything got re-run from the repo root and re-verified. Lesson: when a
pipeline step is cheap, re-run it end-to-end rather than reasoning about
whether the stale artifact is "probably fine".

## Entry 9 — The numbers are in

Full pipeline (hybrid + rerank, 512-token chunks) on 78 page-verified
questions: **hit rate@5 = 97.4%, MRR@5 = 0.849**, and hybrid's top-20
candidate recall is **100%** — when the system misses, the evidence was in
the candidate set and ranked 6th–20th, so further gains live entirely in
reranking, not retrieval.

The ablation (notebook 08):

| Chunk | Strategy | Hit@5 | MRR@5 |
|---|---|---|---|
| 512 | dense-only | 91.0% | 0.721 |
| 512 | hybrid | 97.4% | 0.815 |
| 512 | hybrid+rerank | 97.4% | 0.849 |
| 256 | dense-only | 88.5% | 0.714 |
| 256 | hybrid | 92.3% | 0.799 |
| 256 | hybrid+rerank | 96.2% | 0.847 |

Three take-aways:

1. **Hybrid is the big lift** (+6.4 pts at 512): the probe queries in
   notebook 03 showed why — dense retrieval never found `Article C8.5.4` in
   its top 3; BM25 nailed it at rank 1.
2. **The reranker's value is rank quality, not just membership** — at 512 it
   didn't change hit@5 but moved MRR 0.815 → 0.849; at 256 it also rescued
   +3.9 pts of hit rate. With the *small* MiniLM reranker, at that — the
   config-swap to bge-reranker-v2-m3 on bigger hardware should only widen this.
3. **Bigger chunks won here** (97.4 vs 96.2). Plausible mechanism: regulation
   articles are long; 256-token chunks split the article number from the
   provision text, so the page-exact match gets harder.

Honesty note for anyone comparing numbers: our questions were written *from*
the corpus (that's what made them verifiable), which inflates absolute scores
versus fully-natural user queries. The *relative* comparison between
configurations — the actual point of the table — is unaffected.

## Entry 10 — Serving it, and the one compromise in `/ingest`

Notebook 09 boots the real Flask server as a subprocess and integration-tests
it over HTTP: `/health` reports 634 chunks on MPS, `/query` returns reranked
sources with scores in ~1 s, an empty question returns a clean 400. The
`%%writefile` pattern kept the "all code in notebooks" rule intact — the
notebook *generates* `app/server.py`, `app/streamlit_app.py`, `Dockerfile`
and `docker-compose.yml`.

One deliberate compromise: `/ingest` chunks uploaded PDFs with simple fixed
windows instead of notebook 01's full pipeline, because the header-cleaning
regexes are FIA-layout-specific and would silently mangle arbitrary PDFs.
Generic-looking code that does corpus-specific cleaning is a trap for the
next user; better an honest simple path plus a documented curated path.

## Entry 11 — A Google API key arrives; the provider layer earns its keep

No Anthropic key ever materialised, but a **Google API key** did. Changes:

- Generation now runs on **Gemini via plain REST** (`requests.post`, no SDK —
  every parameter visible, no dependency added).
- **Free-tier fallback chain** in `config.json`:
  `gemini-3.5-flash → 2.5-flash → 2.5-flash-lite → 2.0-flash`. When a model
  is exhausted, the next one answers; the UI shows which model actually
  responded, per question.
- Anthropic remains a coded secondary (used only if its key appears).

**Failure #3 of the project — two free-tier lessons, learned live:**

1. **HTTP 429 means two different things.** Probing with curl showed the
   free tier returns 429 both for *per-minute token buckets*
   (`…InputTokensPerModelPerMinute-FreeTier`, with an explicit
   `retryDelay: "45s"` in the body) and for daily quota. Naively treating
   every 429 as "model exhausted" made the chain burn through all four
   models in seconds. Fix: honor the server's `retryDelay` and retry the
   *same* model once; only a persistent 429 falls down the chain.
2. **Thinking models eat small token budgets.** The relevance judge asks for
   a one-word verdict, so we gave it `maxOutputTokens: 20`. Gemini ≥2.5 are
   thinking models — they spend invisible "thought" tokens *first*, hit the
   cap, and return an **empty candidate**. The empty response then triggered
   pointless fallback, burning more quota. Fix: a real budget (512) even for
   one-word answers, and an 8-second pace between eval questions.

The first live run of notebook 05 was flawless, though: correct cited answers
(726 kg + Nominal Tyre Mass, `[technical_regulations, p.60]`) and an exact
refusal on the Monaco-ticket trap — all from `gemini-3.5-flash`.

## Entry 12 — The UI grows up (design brief: igloo.inc)

The Streamlit client is gone. The new front end is **one static HTML file**
served by Flask itself: a Three.js scene — wireframe "ice core" icosahedron
in a drifting particle field, mouse-parallax camera, film-grain vignette —
behind a terminal-style Q&A overlay. Questions type their answers out,
citations render as chips that expand into the underlying excerpt, the header
shows the live corpus size and which Gemini model answered, and **dropping a
PDF anywhere on the page ingests it** into the running index.

Why this beats the Streamlit version beyond looks: one process now serves
API + UI (docker-compose drops from 3 services to 2), the page has zero build
step and one CDN dependency (three.js), and the API remains the single
integration point — the UI consumes exactly the same `/query` JSON any other
client would. The `%%writefile` pattern keeps the "all code in notebooks"
rule: notebook 09 *generates* the HTML.

## Entry 13 — Two interruption-shaped failures, and the `fitz` landmine

A session interruption between builds surfaced problems a clean run would
never show:

1. **Stale Qdrant lock.** A kernel killed mid-run left `qdrant_storage/.lock`
   sitting there; the next notebook to open the embedded store failed with
   `RuntimeError: Storage folder ... is already accessed by another instance`
   even though no process actually held it. Embedded-mode locks don't always
   self-heal after an unclean shutdown — worth checking `lsof`/re-opening the
   client once before assuming real contention.
2. **A rebuilt notebook that was never executed.** Notebook 09's builder
   script was updated with the Gemini + WebGL-UI rewrite, but the interrupted
   session ended before `jupyter nbconvert --execute` actually ran it — so
   `app/server.py` on disk was still the *old* Anthropic/no-UI version, and
   `app/static/index.html` didn't exist at all. Lesson: a notebook file being
   "written" and a notebook being "executed" are different facts; check
   both, not just file presence.
3. **The `fitz` PyPI landmine.** Starting the server crashed on
   `ModuleNotFoundError: No module named 'frontend'` inside
   `site-packages/fitz/__init__.py`. Cause: PyPI has two unrelated packages
   that both install as the importable name `fitz` — **PyMuPDF** (the PDF
   library this project uses) and a completely unrelated neuroimaging
   workflow tool literally named `fitz` (0.0.1.dev2, by Erik Kastman). Some
   earlier `pip install` (likely a transitive or accidental install) pulled
   in the wrong one and it physically overwrote PyMuPDF's files in
   site-packages. Fix: `pip uninstall fitz` then
   `pip install --force-reinstall --no-deps PyMuPDF`. Nothing in this
   project's own code was wrong — the environment had a landmine in it.
   `requirements.txt` already pins `PyMuPDF>=1.24`, not `fitz`, which is the
   correct defense; the fix here was cleaning up an environment that had
   drifted from that.

## Entry 14 — Generation numbers land (and the benching fix that made it possible)

After the dead-model benching fix (a persistent 429 benches a model for the
rest of the run instead of re-probing it with a ~40s retryDelay wait on every
single call), the generation eval went from "crawling for 20+ minutes and
getting interrupted" to **finishing in a few minutes**. The subset results
(15 answerable + 5 traps, judged by a different model than the answerer):

| Metric | Score |
|---|---|
| Faithfulness | 1.00 |
| Answer relevance | 1.00 |
| Refusal accuracy | 5/5 |
| Citation validity | 27/27 |

All 20 questions were answered by `gemini-3.1-flash-lite` — the benching
worked exactly as intended: the exhausted flagship was skipped instantly
rather than paid for in retry waits. Perfect subset scores deserve the same
honesty note as the retrieval numbers: questions written from the corpus +
a retrieval stage that finds the right page 97% of the time make the
generator's job easy. The trap questions (refusals) and citation validity
are the numbers that would expose a broken system first.

## Entry 15 — The corpus doubles (3 → 8 documents, 364 → 690 pages)

Three documents felt thin, so we went back to the well. `api.fia.com` (the
Cloudflare-free host from Entry 2) yielded five more official 2026 documents:
General Regulatory Provisions (84p), Financial Regulations for F1 Teams
(72p — the team Cost Cap, finally), Financial Regulations for PU
Manufacturers (57p), Operational Regulations (31p), and the PU Technical
Regulations (88p). A useful trick: `www.fia.com` PDF URLs that 403 usually
work verbatim with the host swapped to `api.fia.com`.

**Deliberately excluded:** the FIA International Sporting Code. The official
PDF is bilingual, French and English side by side on every page — the two
columns interleave during text extraction and would poison every chunk.

**New cleaning landmine (the third one):** the PU Technical Regulations PDF
uses **non-breaking spaces (U+00A0) for every space**. Regexes with literal
spaces (`^Issue \d+`) silently stop matching, so all the header boilerplate
leaked through. One `"\xa0": " "` entry in the translation table fixed it.
Also new: the General doc titles itself "…Regulatory Provisions" (pattern
said "Regulations"), and the Operational doc stamps "Version 1.0 WIP" on
every page. Every new document family found a new way to be dirty.

**Honest consequence — the headline numbers dropped.** Same 78 questions,
twice the distractor chunks (634 → 1,210):

| Config (512t) | 3-doc corpus | 8-doc corpus |
|---|---|---|
| dense-only | 91.0% | 87.2% |
| hybrid | 97.4% | 94.9% |
| hybrid + rerank | **97.4%** | **96.2%** |

The full pipeline lost ~1 point; dense-only lost ~4. That's the strongest
argument for the hybrid+rerank architecture yet: **its advantage grows with
corpus size**. The README now shows the 8-doc numbers with the 3-doc numbers
as a footnote — reporting the easier number as the headline would be exactly
the kind of vibes-driven evaluation this project exists to avoid.

## Entry 16 — Productionization pass: git, tests, streaming, and a real UI

A batch of "make it a real project, not a notebook dump":

- **Version control.** `git init`; the first `git add -A` tried to stage the
  36,856-file `.venv/` — caught it, added `.venv/` to `.gitignore`, and
  committed 38 real files. `.env` was already ignored (verified nothing
  secret was staged before committing).
- **A shared core + tests.** The chunker, RRF, tokeniser and citation checker
  moved into `app/rag_core.py` — one module, imported by both the Flask server
  and an 11-case `pytest` suite, so `/ingest` now runs the *real* cleaning +
  recursive chunking instead of the fixed-window compromise from Entry 10. A
  GitHub Actions workflow runs the tests plus an eval-set integrity check
  (every gold quote still on its cited page) on every push — and needs no
  models, because `rag_core` imports only `re`.
- **Server v3.** Token streaming over SSE (`/query/stream` emits the sources
  immediately, then streams answer tokens), multi-turn follow-up condensation
  (rewrites "and during a sprint?" into a standalone question before
  retrieval), an answer cache (context-free asks only — a cached answer must
  never leak into a different follow-up), and per-stage timing telemetry.
- **The UI goes full Formula 1.** The igloo aesthetic became a proper racing
  HUD: a spinning carbon-fibre tyre and a speed-tunnel that accelerates while
  the pipeline works, a **five-light start gantry** that illuminates one lamp
  at a time then goes "lights out" when the answer lands, citation chips
  styled as tyre compounds, and a telemetry-style latency readout.

## Entry 17 — Eval hardening (the user pushed back on "100%")

Shown the perfect subset numbers (faithfulness 1.0, refusals 5/5), the user
asked: *"don't you think these values are a bit sketchy?"* They were right, and
this entry is the fix:

- **The eval set grew to cover the whole corpus.** The original 78 questions
  only touched 3 of the 8 documents. Added 24 new questions mined from the
  five newer docs (team & PU cost caps — US$215M, breach sanctions, engine
  specs like the 16.0 compression ratio and 500 Nm MGU-K limit) plus 5
  corpus-themed traps → **119 questions (102 answerable + 17 unanswerable)**,
  all still machine-verified against their cited page.
- **A paraphrase robustness test.** Every answerable question was
  LLM-paraphrased into natural fan-speak; retrieval on that phrasing scores
  **56.9% vs 95.1%** — a brutal, honest 38-point gap that quantifies how much
  corpus-derived wording flatters the headline number. (The generator that
  paraphrased them, gemma, kept echoing its own reasoning — switched to
  gemini-3.1-flash-lite and kept only the final question line.)
- **The judge moved to a different model family.** The v1 "judge one model
  down the chain" collapsed under quota fallback — answerer and judge ended up
  the *same* model, grading its own homework. Now Gemma judges, Gemini
  answers; unparseable judge output is tracked, never silently scored 0.
- **False refusals are now a metric.** A model that refuses an answerable
  question scores *perfectly* on naive faithfulness — we'd seen exactly that
  live in the UI. Refusals of answerable questions are excluded from the
  quality means and reported as their own rate.
- **Confidence intervals.** Every binomial metric now carries a
  Clopper-Pearson 95% CI, so "5/5" reads as its true [48%, 100%], not "100%".
- **A model-id 404 bug.** The fallback chain listed `gemini-3-flash`, which
  404s (the real id is `gemini-3-flash-preview`) — and a 404 is a hard error
  the 429/500/503 fallback didn't catch, so it crashed the whole eval. Fixed
  the chain to confirmed-live ids and made the provider treat 404 as
  skip-to-next-model.

## Entry 18 — "Generation seems very slow" — a latency autopsy

The user was right: end-to-end answers took ~9 s. The timing telemetry
pinpointed it — retrieval 0.5 s, rerank 0.3 s, **generation 8.2 s**. Three
compounding causes, three fixes:

1. **The server slept out retryDelays mid-request.** On a 429 from the
   quota-dead flagship, the interactive path waited up to 60 s before falling
   back. For a waiting user the fallback chain IS the retry — now a 429
   benches the model instantly (for the server-advertised delay) and the next
   model answers. Worst case today: one ~0.5 s failed probe.
2. **Thinking tokens.** `gemini-3.5-flash` spent **241 invisible reasoning
   tokens (~6 s)** on a one-sentence cited answer. Measured head-to-head, its
   answer with `thinkingBudget: 0` was equally correct — thinking is now
   disabled for the 2.5/3.5 families in the chat path.
3. **The flagship was slow even without thinking** (~6 s vs 0.8 s), while our
   own eval had graded `gemini-3.1-flash-lite` at faithfulness 1.0 with
   perfect citations. Paying 7× latency for unmeasurable quality gain is a
   bad trade — the chain is now **lite-first**, flagship as fallback.

Result: **9.0 s → 2.1 s** end-to-end (cache hits: 0.01 s), same cited answer.
The general lesson: measure per-stage before optimizing — every instinct says
"the vector search must be slow", and it was 5% of the problem.

## Entry 19 — What's still open

- **Live deployment.** Dockerfile + compose + a self-bootstrapping index
  (builds from the shipped chunk file at startup) + `DEPLOY.md` are all ready.
  The HF token provided was read-only (empty permission scopes) and belongs to
  a different account, so the actual Space push is a manual step for the user
  under their own write-scoped token.
- **Human-graded generation spot-check.** The LLM-as-judge is a proxy; a
  small hand-graded sample would calibrate it.
- **Big-model profile** (bge-large + bge-reranker-v2-m3) untested end-to-end
  on capable hardware — two config lines and a re-run of notebooks 02/07/08.
- **Multi-hop / cross-page questions** remain out of scope (chunks never cross
  page boundaries, by design, for citation exactness).
