---
title: F1 2026 Regulations RAG
emoji: 🏎️
colorFrom: red
colorTo: gray
sdk: docker
app_port: 8008
pinned: false
license: mit
---

# 🏎️ F1 2026 Regulations RAG

Ask questions about the FIA 2026 Formula 1 regulations (8 official documents,
~690 pages) and get answers with page-level citations. Hybrid retrieval
(dense + BM25 + RRF) → cross-encoder reranking → Gemini generation, with a
Formula-1-themed WebGL front end.

**Set the `GOOGLE_API_KEY` secret** (Settings → Variables and secrets) to
enable generated answers; without it the Space still runs full retrieval and
returns cited sources. The vector index self-builds from the shipped chunk
file on first boot (~1 min on CPU).

Source & build journal: see the linked GitHub repository.
