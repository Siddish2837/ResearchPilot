# ResearchPilot: an autonomous AI research agent

ResearchPilot turns a research topic into a **cited literature review** in a few minutes.

It works like a junior researcher. It splits the topic into research questions and searches three academic
databases. Then it reads the most relevant papers, keeps only the findings it can match to a paper's own words,
and writes a structured review in which every claim points to its source. Rules that must always hold
(valid citations, verified quotes, exact references) are enforced **in code**, not left to the language model.

**Live demo:** https://researchpilot-sid.streamlit.app
Sign in with Google to get 1 free review per day, or add your own free Groq key for more.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Langflow](https://img.shields.io/badge/Built%20with-Langflow-7B61FF)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Groq%20(free%20tier)-F55036)
![Cost](https://img.shields.io/badge/Running%20cost-%E2%82%B90-2E7D32)

---

## Contents
1. [What it does](#1-what-it-does)
2. [Key features](#2-key-features)
3. [How it works](#3-how-it-works)
4. [The pipeline, step by step](#4-the-pipeline-step-by-step)
5. [How the output is verified](#5-how-the-output-is-verified)
6. [What a report looks like](#6-what-a-report-looks-like)
7. [Example results](#7-example-results)
8. [Tech stack](#8-tech-stack)
9. [Project structure](#9-project-structure)
10. [Getting started](#10-getting-started)
11. [Configuration reference](#11-configuration-reference)
12. [Deployment](#12-deployment)
13. [Designing for free-tier APIs](#13-designing-for-free-tier-apis)
14. [Limitations](#14-limitations)
15. [Development journey](#15-development-journey)
16. [Lessons learned](#16-lessons-learned)
17. [Security and privacy](#17-security-and-privacy)
18. [Roadmap](#18-roadmap)
19. [Acknowledgements](#19-acknowledgements)
20. [Author](#20-author)

---

## 1. What it does

| You give it | You get back |
|---|---|
| A research topic in plain English, e.g. *"Research the latest developments in Retrieval-Augmented Generation"* | A literature review in Markdown with an abstract, introduction, methodology, a literature review per research question, a comparison table, research gaps, limitations, a conclusion and exact references |

Every sentence that states a finding cites a paper ID such as `[P3]`, and every ID links to a real paper in the
reference list. In the web app you can hover over any citation to see the paper's title, authors and year.

It is built for students and researchers who need a **trustworthy first map of a field**: which directions exist,
which papers matter, what they found, and what is still open. It does not replace reading the papers.

---

## 2. Key features

**Research**
- **Plans before it searches.** A quick scoping scan shows what the field is actually working on, then the agent
  writes 2–5 specific research questions (technique families such as *"corrective retrieval"*, not generic headings).
- **Searches three databases**: arXiv, Semantic Scholar and OpenAlex, then merges duplicates by DOI, arXiv ID or title.
- **Searches again when evidence is thin.** If a question has too few relevant papers, the agent rewrites its search
  phrases and tries another round.
- **Reads full texts**, not only abstracts: arXiv HTML first, then arXiv PDF, then open-access PDFs.
- **Finds the right passages** with BM25 search, preferring Results and Limitations sections over the Abstract and Related Work.

**Trust**
- **Quote-checked findings.** Every extracted finding must come with a quote that really appears in the paper text.
  Findings without a matching quote are dropped.
- **Number-checked findings.** Numbers in a finding must appear in its quote.
- **Citation checking in code.** Invented paper IDs are marked `⚠️ NOT IN SOURCES` and fail the check. Uncited claims are flagged.
- **References built from metadata**, so the language model never writes the reference list.
- **An honest Methodology and Limitations section**, generated from the run's own logs (e.g. which papers were read
  only as abstracts).

**Web app**
- Google sign-in, 1 free review per day, or use your own free Groq key, which is never saved.
- Live progress showing what the agent is doing right now.
- Example topics, simple options (depth, publication years, relevance filter).
- Highlighted citations with hover cards, a Sources tab with links, a Quality-check tab.
- Downloads: review (`.md`) and source list (`.csv`). Past reviews are kept per user.

**Cost:** ₹0. Only free tiers and free hosting are used.

---

## 3. How it works

```mermaid
flowchart LR
    A[Topic] --> B[Research Agent<br/>scope · plan · search · rate · refine · select]
    B -->|selected papers| C[Full-Text Retriever<br/>arXiv HTML / PDF · BM25 passages]
    C -->|abstract + passages| D[Paper Extractor<br/>evidence cards with verified quotes]
    D -->|evidence cards| E[Report Writer<br/>gpt-oss-120b]
    B -->|research plan| E
    E -->|draft| F[Citation Checker<br/>code, no LLM]
    F -->|checked draft| G[Report Assembler<br/>methodology · limitations · references]
    B -->|log| G
    C -->|retrieval report| G
    D -->|extraction report| G
    G --> H[Final review]
```

The pipeline was **designed and built in Langflow** as a visual flow of custom Python components.
The same component files run in two ways:

| Mode | Where | How the pipeline runs |
|---|---|---|
| **Langflow** | Your PC | The Streamlit app sends the topic to the Langflow flow through the Langflow API |
| **Direct** | Online (Streamlit Community Cloud) | `app/pipeline.py` loads the same `components/*.py` files and calls them in the same order, with no Langflow server needed |

Langflow can't be hosted for free, so the direct mode lets the online demo run the exact same code.

---

## 4. The pipeline, step by step

### 4.1 Research Agent (`components/research_agent.py`)
The agent loop runs inside one component, because Langflow flows cannot loop between nodes.

1. **Year filter.** If the topic says "latest" or "recent", only papers from the last 2 years are searched.
2. **Scoping scan.** A quick arXiv search on the core topic returns paper titles that show the real directions in the field.
3. **Planning.** The LLM writes the research questions, grounded in those titles. Rules: each question is a technique
   family supported by at least 2 titles; no generic categories; never one paper's name; 2 search phrases of at most 3 words each.
4. **Search rounds.** Each question is searched on arXiv, Semantic Scholar and OpenAlex, with the year filter applied at
   search time. Results are merged and de-duplicated.
5. **Rating.** The LLM rates each paper's relevance (0–10) to its best-matching question, in batches of 20, and marks
   surveys as reviews. Papers that fit the general area but not the specific technique get a low score.
6. **Coverage check and refinement.** If a question has too few relevant papers, the agent writes new search phrases and
   runs another round (up to 2 rounds).
7. **Selection.** Papers are picked round-robin across questions, with at most 1 review per question, so every question
   is covered.

Outputs: the selected papers (table), the research plan (*Q1: question → papers P1, P2*), and a readable agent log.

### 4.2 Full-Text Retriever (`components/fulltext_retriever.py`)
1. Tries **arXiv HTML** first, parsed with Python's standard HTML parser. It skips the bibliography, authors, appendix,
   navigation, tables and figures, and keeps math as text.
2. Falls back to the **arXiv PDF**, then to an **open-access PDF** (via `pypdf`), detecting section headings and dropping
   front matter and references.
3. Splits the text into passages of about 120 words.
4. Ranks passages with **BM25** (implemented in pure Python) for three intents: *results*, *limitations* and *method*.
   Section weighting prefers Results and Limitations sections (×1.6) and down-weights the Abstract, Introduction and
   Related Work (×0.4).
5. Keeps the best passages per paper (2 by default) and reports which papers were read in full.

### 4.3 Paper Extractor (`components/paper_extractor.py`)
The LLM turns each paper's text (abstract plus passages) into an **evidence card**:

| Field | Meaning |
|---|---|
| problem | the problem the paper addresses |
| method | what it proposes or does |
| data | datasets, benchmarks or study setting |
| results | every distinct finding, each with an exact quote (5–25 words) |
| field_problems | open problems in the field that the paper names |
| stated_gaps | the paper's own limitations or future work, each with a quote |

Then **code checks every item** (see [section 5](#5-how-the-output-is-verified)). Papers are processed in small batches
(2 per call). If a reply is cut off, every complete paper in it is recovered, and only the missing ones are retried
in smaller batches.

### 4.4 Report Writer (`components/groq_chat.py` + `prompts/report_prompt.txt`)
`openai/gpt-oss-120b` (temperature 0.2, up to 8,000 output tokens) writes **only** these sections: Abstract, Introduction,
Literature Review (one subsection per question, in prose), Comparative Analysis (table plus within-question comparison),
Research Gaps (stated gaps first, then at most 2 clearly marked "Inferred:" gaps), and Conclusion.
The prompt requires a citation on every claim, exact numbers, and comparisons only between results on the same metric and dataset.

### 4.5 Citation Checker (`components/citation_checker.py`), no LLM
- Removes invisible characters and normalises unusual brackets such as `【P1】`.
- Expands ranges (`[P5-P8]` becomes P5, P6, P7, P8).
- Marks any ID that is not in the source list as `⚠️ NOT IN SOURCES`, and the check fails.
- Flags uncited bullets and sentences, while skipping label-like bullets.
- Adds missing citations to sentences that name a method from a source title (e.g. *"KiRAG"* adds the KiRAG paper's ID).

### 4.6 Report Assembler (`components/report_assembler.py`), no LLM
- Builds the **Methodology** from the run logs: scoping, research questions, year filter, rounds, papers screened,
  full-text rate, extraction statistics and verification status.
- Builds **Limitations of This Review**: which papers were read only as abstracts, failed extractions, BM25 limits and LLM caveats.
- Builds **References** from paper metadata (authors, year, title, venue, DOI or link).
- Orders and numbers all sections and moves the checker's summary to an *Automated Verification* appendix.

---

## 5. How the output is verified

| Check | Done by | What happens if it fails |
|---|---|---|
| Every finding has a quote that appears in the paper text (exact after normalising, or ≥ 90 % word overlap) | Code (Extractor) | The finding is dropped |
| Every number in a finding appears in its quote | Code (Extractor) | The finding is dropped |
| Every cited ID exists in the source list | Code (Checker) | Marked `⚠️ NOT IN SOURCES`; status **FAIL** |
| Every claim has a citation | Code (Checker) | Listed in the verification appendix |
| References match the real papers | Code (Assembler) | Generated from metadata, never written by the LLM |
| Methodology and limitations are true for this run | Code (Assembler) | Generated from the run's own logs |

What is **not** verified yet: whether the writer paraphrased a finding correctly (for example, a reversed sign).
An LLM judge for this is planned in Stage 12.

---

## 6. What a report looks like

```
# <Topic>: A Literature Review
*Generated by ResearchPilot on <date> · 8 papers · 3 sub-questions*

## Abstract
## 1. Introduction
## 2. Methodology                  ← generated from the run logs
## 3. Literature Review
### Q1: …   ### Q2: …   ### Q3: …
## 4. Comparative Analysis         ← table: Paper | Sub-question | Problem | Method | Key result
## 5. Research Gaps                ← stated gaps, then up to 2 "Inferred:" gaps
## 6. Limitations of This Review   ← generated from the run logs
## 7. Conclusion
## References                      ← generated from paper metadata
## Appendix: Automated Verification
```

---

## 7. Example results

Topic: *"Research the latest developments in Retrieval-Augmented Generation"*, with default settings.

| Run | Research questions found | Papers | Verified findings | Citation check | Time |
|---|---|---|---|---|---|
| Langflow flow (Stage 10) | Iterative, corrective and graph-based retrieval | 8 (all 8 extracted) | 37 (17 from full text) | ✅ PASS | 73 s |
| Web app (Stage 11) | 3 questions | 8 | 39 | ✅ PASS | 79 s |

A full evaluation on the 5 test topics in `tests/test_topics.md` is the next stage (see [Roadmap](#18-roadmap)).

---

## 8. Tech stack

| Part | Technology | Why |
|---|---|---|
| Pipeline design | **Langflow Desktop**, custom Python components | Visual flow, each step testable on its own |
| Language model | **Groq** API: `openai/gpt-oss-20b` (planning, rating, extraction), `openai/gpt-oss-120b` (writing) | Free tier, fast |
| Paper search | **arXiv API**, **Semantic Scholar Graph API**, **OpenAlex API** | Free, broad coverage |
| Full text | arXiv HTML/PDF, open-access PDFs, `pypdf` | Free, legal access |
| Passage search | BM25, pure Python | No model downloads, works offline |
| Web app | **Streamlit**, Google sign-in (OpenID Connect) | Fast to build, free hosting |
| Hosting | **Streamlit Community Cloud** | Free |

Google Scholar is not used: it has no official API, and scraping it breaks its terms.

---

## 9. Project structure

```
ResearchPilot/
├── app/
│   ├── app.py                  Streamlit web app (both modes, sign-in, keys, progress, results)
│   ├── pipeline.py             Runs the components without Langflow (online mode)
│   └── requirements.txt
├── components/                 Custom Langflow components, also used directly online
│   ├── research_agent.py       Plan, search, rate, refine, select
│   ├── fulltext_retriever.py   Full text + BM25 passages
│   ├── paper_extractor.py      Evidence cards with verified quotes
│   ├── groq_chat.py            Groq LLM node (report writer)
│   ├── citation_checker.py     Citation rules in code
│   ├── report_assembler.py     Methodology, limitations, references, final layout
│   └── (arxiv_search.py, multi_source_search.py, paper_ranker.py: earlier stages, no longer in the flow)
├── prompts/
│   └── report_prompt.txt       The report writer's prompt (same as the Langflow prompt node)
├── flows/                      Exported Langflow flows (no API keys)
├── docs/
│   ├── roadmap.md              Stage plan
│   ├── devlog.md               What was built, what broke, what was learned
│   └── deployment.md           Step-by-step online deployment
├── tests/
│   └── test_topics.md          5 fixed topics used to compare stages
├── runs/                       Saved runs (JSON), used for evaluation
├── .streamlit/
│   ├── config.toml             Theme
│   └── secrets.toml.example    Template for online secrets (the real file is never committed)
├── .env.example                Template for local settings (the real .env is never committed)
└── README.md
```

---

## 10. Getting started

### 10.1 Use it online
Open the live demo, sign in with Google, type a topic and click **Start the review**.
After your free daily review, add your own Groq key. It's free at [console.groq.com/keys](https://console.groq.com/keys).

### 10.2 Run it on your PC

**You need:** Windows, macOS or Linux; Python 3.10+; Git; free API keys from
[Groq](https://console.groq.com/keys) and [OpenAlex](https://openalex.org). A
[Semantic Scholar](https://www.semanticscholar.org/product/api) key is optional.

```bash
git clone https://github.com/Siddish2837/ResearchPilot.git
cd ResearchPilot
python -m venv .venv
# Windows:  .venv\Scripts\python -m pip install -r app\requirements.txt
# macOS/Linux: .venv/bin/python -m pip install -r app/requirements.txt
```

Copy `.env.example` to `.env` and fill in your keys (see [section 11](#11-configuration-reference)).

#### Option A: without Langflow (quickest)
```powershell
# Windows PowerShell
$env:RESEARCHPILOT_BACKEND="direct"; $env:OWNER_MODE="1"
.venv\Scripts\python -m streamlit run app\app.py
```
The app opens at http://localhost:8501 and uses the Groq and OpenAlex keys from your `.env`.

#### Option B: with Langflow (the visual flow)
1. Install **Langflow Desktop** and open it.
2. In **Settings → Global Variables**, add `GROQ_API_KEY`, `OPENALEX_API_KEY` and, optionally, `S2_API_KEY` as Credentials.
3. Import the flow from `flows/` (or build it: add each file in `components/` as a custom component, add a Prompt
   Template with the text of `prompts/report_prompt.txt`, and connect them as in the diagram in [section 3](#3-how-it-works)).
4. Test it in the Playground.
5. Create a Langflow API key (**Settings → Langflow API Keys**), then copy the URL and flow ID from the flow's
   **API access** panel into `.env`:
   ```
   LANGFLOW_URL=http://localhost:7860
   LANGFLOW_FLOW_ID=<your flow id>
   LANGFLOW_API_KEY=<your Langflow API key>
   ```
6. With Langflow open, run `.venv\Scripts\python -m streamlit run app\app.py`.

---

## 11. Configuration reference

Settings come from `.env` (local) or the app's **Secrets** (online). The app never displays them.

| Setting | Used for | Default |
|---|---|---|
| `GROQ_API_KEY` | Local direct mode; online, the free daily reviews | – |
| `OPENALEX_API_KEY` | OpenAlex search | – |
| `S2_API_KEY` | Semantic Scholar search (works without it, but rate-limits more) | – |
| `LANGFLOW_URL`, `LANGFLOW_FLOW_ID`, `LANGFLOW_API_KEY` | Langflow mode | `http://localhost:7860` |
| `RESEARCHPILOT_BACKEND` | Force `langflow` or `direct` | `langflow` if the Langflow settings exist, otherwise `direct` |
| `FREE_REVIEWS_PER_USER_PER_DAY` | Free reviews per signed-in user | 1 |
| `FREE_REVIEWS_TOTAL_PER_DAY` | Cap on free reviews across all users | 20 |
| `MAX_PARALLEL_REVIEWS` | Reviews that may run at the same time | 2 |
| `[auth]` section | Google sign-in (online) | – |
| `OWNER_MODE` | **Local only.** Use your key without signing in | off |
| `RESEARCHPILOT_DEV` | Show technical logs and raw errors | off |

**Review options in the app**

| Option | Choices | What it changes |
|---|---|---|
| Depth | Quick / Standard / Deep | 2 / 3 / 4 research questions, 6 / 8 / 12 papers |
| Publication years | Automatic / Last 2 years / Last 5 years / Any year | Year filter at search time |
| Relevance filter | Broad / Balanced / Strict | Minimum relevance score 4 / 5 / 7 |

---

## 12. Deployment

The online version runs free on **Streamlit Community Cloud** with Google sign-in.
Full step-by-step instructions are in **[`docs/deployment.md`](docs/deployment.md)**. In short:

1. Push the repository to GitHub (without `.env` or `secrets.toml`).
2. Create a Google OAuth client (Web application) with redirect URIs for localhost and your app.
3. Create the app on share.streamlit.io with main file `app/app.py` and Python 3.12, and paste the secrets.
4. Add your app's `/oauth2callback` address to the Google client, test, then publish the sign-in screen.

How it behaves online:
- Everyone signs in with Google, and each person sees only their own past reviews.
- Each user gets 1 free review per day on the owner's key (capped across all users). After that, users add their own key,
  which is kept only for their browser tab.
- At most 2 reviews run at once; others wait their turn.
- Past reviews and free-review counts reset when the app restarts, so download the reviews you want to keep.

---

## 13. Designing for free-tier APIs

Free tiers have per-minute and per-day limits, so they shaped the design:

- **Few, batched LLM calls.** Relevance is rated 20 papers per call, and extraction handles 2 papers per call.
- **Load spread across models.** The small model does the many short tasks, and the large model writes once.
- **Rate-limit aware retries.** Groq's 429 messages are parsed for the limit type and wait time.
  A per-minute limit is waited out. A daily limit stops with a clear message instead of retrying forever.
- **Polite search.** The app waits about 3 seconds between arXiv requests, and retries Semantic Scholar once after a 429.
- **Recovering partial replies.** If the LLM's JSON is cut off, the complete parts are kept and only the rest is retried.

---

## 14. Limitations

- **Abstract-only papers.** Papers without accessible full text are judged from their abstracts, and the report says which ones.
- **Lexical passage search.** BM25 matches words, not meaning, so it can miss a relevant passage that uses different wording.
- **Paraphrasing errors.** The writer can still restate a verified finding incorrectly (e.g. flip a sign). Quotes and
  numbers are verified at extraction, but the writer's sentences are not yet checked against them.
- **Comparability.** Results from different papers often use different metrics or datasets. The prompt forbids direct
  comparisons in that case, but this isn't enforced in code.
- **Run-to-run variation.** The research plan can differ between runs of the same topic.
- **Coverage.** Only arXiv, Semantic Scholar and OpenAlex are searched. Paywalled full texts aren't read.
- **Free-tier limits.** Heavy use can hit Groq's daily limits, and Semantic Scholar rate-limits without a key.
- **Not a substitute for reading.** Treat the review as a well-sourced starting point and check the key papers yourself.

---

## 15. Development journey

The project was built in small stages, and each stage had to work end to end before the next one started.

| Stage | What was added |
|---|---|
| 0 | Project setup, Langflow, Groq hello-world flow |
| 1 | arXiv search component; the LLM turns a topic into keywords |
| 2 | First report written from abstracts, with citations |
| 3 | Citation checker in code |
| 4 | Semantic Scholar and OpenAlex; merging and de-duplication |
| 5 | Ranking by relevance, recency and impact (later folded into the agent) |
| 6 | Structured extraction into evidence cards with verified quotes |
| 7–8 | Full-text retrieval and BM25 passage search with section weighting |
| 9 | Research agent: scoping scan, planning, search rounds, coverage check, refinement |
| 10 | Full report format; Report Assembler with generated methodology, limitations and references |
| 11 | Streamlit app, redesigned UI, Google sign-in, user keys, online deployment |
| 12 | Evaluation and polish (next) |

Details of every stage, including what broke and how it was fixed, are in [`docs/devlog.md`](docs/devlog.md).

---

## 16. Lessons learned

- **Rules that must always hold belong in code, not in prompts.** Prompts reduce mistakes, and code catches the rest.
- **Normalise before validating.** Invisible characters and unusual brackets hid citations from the checker until text was normalised.
- **An agent is only as good as its plan.** Generic plans gave generic reviews, and grounding the plan in a scoping scan fixed it.
- **Rate limits are a design constraint**, not an error to retry blindly.
- **Number-level checks are not claim-level checks.** A correct number in a wrong sentence still slips through, which is why an LLM judge is next.
- **Precision vs recall.** Stricter checks drop more false findings but also some true ones, so thresholds were tuned on real runs.
- **Small parser details matter.** Matching a CSS class as a substring (`ltx_authors` inside `ltx_authors_1line`)
  once skipped whole articles.

---

## 17. Security and privacy

- API keys live only in Langflow Global Variables, `.env` or the app's Secrets, never in the repository or in exported flows.
- Users' own Groq keys are kept only in their browser session. They aren't written to disk, logs or saved runs.
- Signed-in users' reviews are stored in a separate folder per user, named by a hash of their email.
- Before every commit: `git status` must not list `.env` or `secrets.toml`, and `git grep "gsk_"` must show only placeholders.

---

## 18. Roadmap

- [x] Stages 0–11: pipeline, agent, verification, report format, web app, online deployment
- [ ] **Stage 12, evaluation:** run the 5 test topics, record metrics (papers, full-text rate, verified findings,
      citation status, time) in this README
- [ ] LLM judge that checks each report sentence against its evidence card (catches reversed signs and wrong paraphrases)
- [ ] Let the agent choose how many research questions a topic needs
- [ ] Better survey detection and limitations passages
- [ ] Optional: export the review as PDF or Word

---

## 19. Acknowledgements

- Thank you to **arXiv** for use of its open access interoperability.
- **Semantic Scholar** (Allen Institute for AI) and **OpenAlex** (OurResearch) for free scholarly APIs.
- **Groq** for free LLM inference, **Langflow** for the visual pipeline builder, and **Streamlit** for the app framework and free hosting.

---

## 20. Author

**Kolloju Siddish**, B.Tech CSE (IoT)

If you use or build on this project, please credit it and link back to this repository.
