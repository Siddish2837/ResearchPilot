# Fixed Test Topics

Rerun these after every stage. Write down what came back, so you can show progress with numbers.

| # | Topic (type exactly this) | What a good result looks like |
|---|---|---|
| 1 | Research the latest developments in Retrieval-Augmented Generation | RAG surveys and RAG evaluation papers |
| 2 | Hallucination detection in large language models | Detection and benchmark papers, not general LLM papers |
| 3 | Federated learning for IoT devices | Federated learning + IoT/edge papers |
| 4 | Explainable AI for medical image diagnosis | XAI methods applied to medical imaging |
| 5 | Vision transformers for small datasets | ViT data-efficiency papers |

## Results log

| Date | Stage | Topic # | Papers returned | Relevant (your judgement) | Notes |
|---|---|---|---|---|---|
| 2026-12-13 | 1B (keywords) | 1 | 10 | 8 | ✏️ e.g. 2 papers only mention RAG briefly |
| 2026-12-13 | 1B (keywords) | 2 | ✏️ | ✏️ | ✏️ |
| 2026-12-13 | 1B (keywords) | 3 | ✏️ | ✏️ | ✏️ |
| 2026-12-13 | 1B (keywords) | 4 | ✏️ | ✏️ | ✏️ |
| 2026-12-13 | 1B (keywords) | 5 | ✏️ | ✏️ | ✏️ |


| 2026-12-13 | 1C (LLM keywords) | 1 | 4 | 4 | keywords: retrieval augmented generation · sorted by relevance, not newest |
| 2026-12-13 | 1C (LLM keywords) | 2 | 4 | 4 | keywords: hallucination detection, large language models |
| 2026-12-13 | 1C (LLM keywords) | 3 | 4 | 3 | keywords: federated learning, IoT · 1 general FL paper, not IoT-specific |
| 2026-12-13 | 1C (LLM keywords) | 4 | 3 | 3 | keywords: explainable AI, medical imaging diagnosis |
| 2026-12-13 | 1C (LLM keywords) | 5 | 4 | 4 | keywords: vision transformers, small datasets |

| 2026-12-13 | 4 (Stage 4 multi-source) | 8 | 8 | 0 | 3 | ✏️ | PASS; 3 journal papers (P2, P4, P7) not on arXiv; 5/8 are reviews → findings vaguer |

| 2026-12-13 | 4 (Stage 5 ranked) | 8 | 8 | 0 | 3 | ✏️ | PASS; 3 reviews (cap) + 5 studies; concrete results back; fusion review dropped; P4 cited for "regulatory" claim that is in P7 (misattribution); P1 mislabelled review |

| 2026-12-13 | 1 (Stage 5 ranked) | 8 | 8 | 0 | 3 | ✏️ | all papers 2024+ (auto-recent works); agentic + graph RAG trends found; concrete numbers verified; P6 misattributed for "memory"; ZWSP checker bug found and fixed |

| 2026-12-13 | 1 (Stage 5 + checker v3) | 8 | 8 | 0 | 4 | 2 full, 2 partial | all 2024+; checker now sees bullet citations; 2 uncited Overview sentences flagged; "governance" from P1 attributed to P4 |

| 2026-12-13 | 1 (Stage 6 v1) | 8 | 8 | 0 | 5 | 5 | 7 items, 0 dropped: high precision, low recall; false inference from missing card data |
| 2026-12-13 | 4 (Stage 6 v1) | 8 | 8 | 0 | 5 | 5 | 12 items; "no gaps stated" wrong: field problems filed under "problem" |


| 2026-12-13 | 4 (Stage 6 v2) | 8 | 8 | 0 | 5 | 4–5 | 27 items (was 12); 8 stated field problems, all correctly attributed; inferences sound |
| 2026-12-13 | 1 (Stage 6 v2) | 8 | 8 | 0 | 5 | 4 | 11 items; 0 misattributed gaps; writer added "reducing hallucinations" (not in card); P1 review extracted as all "Not stated"; different paper set than v1 |


| 2026-12-13 | 1 (Stage 7-8 v1) | 8 | 8 | 0 | — | — | full text 8/8 (6 arXiv PDF, 2 open-access PDF); 599 chunks; 21 items (≈ same as abstract-only); no own limitations in report; 51 s; impact unclear → added diagnostics |