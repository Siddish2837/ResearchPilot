# ResearchPilot Roadmap (fresh start)

Approach: get a **thin version working end to end first**, then make each part better.
After every stage there is a working system that produces output.

| Stage | Work | Done when… | Status |
|---|---|---|---|
| 0 | Foundation: folder, git, Langflow project, free LLM key, hello-world flow | Chat Input → LLM → Chat Output answers in Playground; flow exported | ⬜ |
| 1 | arXiv retrieval: custom component, then an LLM step that turns the topic into keywords | A natural-language topic returns relevant papers 3 times in a row | ⬜ |
| 2 | **MVP report:** LLM writes a short report from the abstracts, citing arXiv IDs | Report generated; every cited ID exists in the retrieved list | ⬜ |
| 3 | Citation checker in code: reject or flag IDs that were not retrieved | Checker catches a deliberately fake ID | ⬜ |
| 4 | More sources: Semantic Scholar, OpenAlex; remove duplicates | Same topic returns merged, de-duplicated papers | ⬜ |
| 5 | Filter and rank: relevance, recency, citations (adjusted for paper age) | Top-N list is clearly better than the raw list on the test topics | ⬜ |
| 6 | Structured extraction: per-paper JSON (problem, method, dataset, metrics, results, limitations) | Comparison table is generated automatically | ⬜ |
| 7 | RAG over abstracts: embeddings plus a vector store (Chroma/FAISS) | Follow-up questions are answered with citations | ⬜ |
| 8 | Full text: arXiv HTML / open-access PDFs, then chunking | Report uses details found only in paper bodies | ⬜ |
| 9 | Agent loop: planner, sub-questions, "search again if evidence is thin" | Agent runs several searches by itself and stops sensibly | ⬜ |
| 10 | Full report format: lit review, comparison, candidate gaps, references | Report matches the template, with every claim cited | ⬜ |
| 11 | Streamlit interface calling the Langflow API | Topic, date range, paper count, report download | ⬜ |
| 12 | Evaluation on `tests/test_topics.md` and final polish | Metrics recorded in README | ⬜ |

Decisions:
- Google Scholar: **dropped**. It has no official API, and scraping breaks its terms.
- Crossref replaced by **OpenAlex** (free, no key, broader coverage).
- LLM: **Gemini free tier** (main), **Groq free tier** (backup). Both are rate-limited, so keep LLM calls few.
