# Dev Log

Add an entry at the end of every session. This becomes your project report and interview material.

\---

## YYYY-MM-DD – Stage 0: Foundation

**Goal:
What I did:
What broke and how I fixed it:
What I learned:
Flow exported as:
Next session starts with:

# Dev Log**



**---**



**## 2026-12-13 – Stage 0: Foundation**



**\*\*Goal:\*\* Clean project setup, with a working free LLM inside Langflow.**



**\*\*What I did:\*\***

**- Created the project folder outside OneDrive, with flows/, components/, docs/, tests/ and app/**

**- Initialised git and made the first commit**

**- Created a new "ResearchPilot" project in Langflow Desktop**

**- Chose Groq (free tier) as the LLM provider**

**- Stored the API key as a Langflow Global Variable (GROQ\_API\_KEY, type Credential)**

**- Built the "00 Hello LLM" flow: Chat Input → Groq Chat → Chat Output**



**\*\*What broke and how I fixed it:\*\***

**- Global Variables were hard to find → they're under profile icon → Settings → Global Variables**

**- Groq component: 404 model\_not\_found for "gpt-oss-120b" → Groq needs the full ID with prefix: "openai/gpt-oss-120b"**

**- 404 for "llama-3.3-70b-versatile" → my Groq account doesn't have Llama models**

&#x20; **(checked under Groq console → Model Permissions)**

**- OpenAI component pointed at the Groq base URL failed too → its dropdown also drops the "openai/" prefix**

**- Fix: wrote a custom component (components/groq\_chat.py) with Model ID as a free-text field**



**\*\*What I learned:\*\***

**- A 401 means a bad key; a 404 model\_not\_found means a wrong model ID or no access to that model**

**- Built-in components can carry out-of-date model lists; custom components give full control**

**- Keep API keys in Global Variables so exported flows never contain them**



**\*\*Models available on my Groq account:\*\* openai/gpt-oss-120b, openai/gpt-oss-20b, qwen/qwen3.8-27b**



**\*\*Flow exported as:\*\* flows/00\_hello-llm\_v1.json**



**---**



**## 2026-12-13 – Stage 1: arXiv retrieval (Checkpoints A + B)**



**\*\*Goal:\*\* Search arXiv from the Playground and get clean paper records.**



**\*\*What I did:\*\***

**- Added the custom component components/arxiv\_search.py (calls the arXiv API, parses XML in Python)**

**- Checkpoint A: ran the component on its own and got real papers**

**- Checkpoint B: Chat Input → arXiv Search → Chat Output; searched from the Playground**



**\*\*What broke and how I fixed it:\*\***

**- ✏️ (write "nothing" if it all worked, or note any error you hit)**



**\*\*What I learned:\*\***

**- arXiv returns Atom XML. Parsing it in code is more reliable than asking an LLM to read it.**

**- All keywords are combined with AND, so fewer, broader keywords return more papers**



**\*\*Flow exported as:\*\* flows/01\_arxiv-retrieval\_v1.json**



**\*\*Next session starts with:\*\* Checkpoint C. Groq turns a natural-language topic into keywords.**

