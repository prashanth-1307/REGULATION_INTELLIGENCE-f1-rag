| Chunk size | Strategy | Hit rate@5 | MRR@5 |
|---|---|---|---|
| 512 tok | dense-only | 80.4% | 0.603 |
| 512 tok | hybrid (RRF) | 91.2% | 0.742 |
| 512 tok | hybrid + rerank | 92.2% | 0.791 |
| 256 tok | dense-only | 83.3% | 0.621 |
| 256 tok | hybrid (RRF) | 85.3% | 0.713 |
| 256 tok | hybrid + rerank | 95.1% | 0.795 |
| 256 tok | hybrid + rerank (paraphrased Qs) | 56.9% | 0.355 |

**Robustness (hybrid + rerank, 256 tok):** original wording 95.1% hit@5 vs LLM-paraphrased fan-speak 56.9% (MRR 0.795 vs 0.355).
