# ResearchPilot – Autonomous AI Research Agent

ResearchPilot takes a research topic, finds relevant academic papers, compares
their findings and writes a structured report in which every claim cites its paper.

Built with **Langflow Desktop** (Windows), Python custom components and a free LLM API.

## Folder layout

| Folder | What goes in it |
|---|---|
| `flows/` | Exported Langflow flows (JSON). One export for each working checkpoint. |
| `components/` | Python code for custom Langflow components (kept here so it is version-controlled). |
| `docs/` | Roadmap, dev log and design decisions. |
| `tests/` | Fixed test topics, rerun after every phase. |
| `app/` | Streamlit interface (Phase 8). |

## Current status

See `docs/roadmap.md`. Current stage: **Stage 0: Foundation**.

## Rules we follow

1. Every stage must work before we start the next one.
2. Export the flow to `flows/` after every working checkpoint, then commit.
3. API keys live only in Langflow Global Variables or `.env`, never in exported flows or git.
4. Every claim in a report must trace back to a retrieved paper ID.
