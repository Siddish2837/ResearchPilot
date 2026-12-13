import datetime
import json
import math
import re
import time
import urllib.error
import urllib.request

from lfx.custom.custom_component.component import Component
from lfx.io import BoolInput, DataFrameInput, IntInput, MessageTextInput, Output, SecretStrInput, StrInput
from lfx.schema import DataFrame
from lfx.schema.message import Message

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
REVIEW_WORDS = re.compile(r"\b(survey|review|overview|systematic|meta-analysis|tutorial|perspective)\b", re.I)
RECENT_WORDS = re.compile(r"\b(latest|recent|recently|emerging|current|state[- ]of[- ]the[- ]art|new|newest)\b", re.I)

RATING_PROMPT = """You are screening papers for a literature review.

RESEARCH TOPIC: {topic}

For each paper below, give:
- "relevance": an integer 0-10. 10 = directly about the topic; 5 = partly related; 0 = unrelated.
  Judge only from the title and abstract excerpt.
- "type": "review" if it is a survey, review, overview or perspective; otherwise "study".

PAPERS:
{papers}

Reply with ONLY a JSON object in this exact form, one entry per paper:
{{"papers": [{{"id": "C1", "relevance": 8, "type": "study"}}]}}"""


def _num(x, default=None):
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return default
        return float(x)
    except (TypeError, ValueError):
        return default


class PaperRankerRP(Component):
    display_name = "Paper Ranker (ResearchPilot)"
    description = ("Filters papers by year, rates relevance with a small LLM in one call, balances reviews "
                   "and primary studies, and keeps the best N. Relabels the kept papers P1, P2, ….")
    icon = "list-ordered"
    name = "PaperRankerRP"

    inputs = [
        MessageTextInput(name="topic", display_name="Topic", info="Connect Chat Input (the user's original topic)."),
        DataFrameInput(name="candidates", display_name="Candidate papers",
                       info="Connect Multi-Source Search → Papers (table)."),
        SecretStrInput(name="api_key", display_name="Groq API Key", required=True),
        StrInput(name="model", display_name="Rating model", value="openai/gpt-oss-20b"),
        IntInput(name="keep", display_name="Papers to keep", value=8),
        IntInput(name="max_reviews", display_name="Max reviews/surveys", value=3),
        IntInput(name="min_relevance", display_name="Min relevance (0-10)", value=5),
        IntInput(name="year_from", display_name="Only papers from year (0 = any)", value=0),
        BoolInput(name="auto_recent", display_name="Auto-recent", value=True,
                  info="If the topic says 'latest', 'recent', etc. and no year is set, keep papers from the last 3 years."),
    ]

    outputs = [
        Output(name="papers_context", display_name="Ranked Papers (for LLM)", method="papers_context", group_outputs=True),
        Output(name="ranking_report", display_name="Ranking Report", method="ranking_report", group_outputs=True),
        Output(name="papers_table", display_name="Ranked Papers (table)", method="papers_table", group_outputs=True),
    ]

    # ------------------------------------------------------------------ LLM rating
    def _rate(self, topic: str, papers: list[dict]) -> tuple[dict, str]:
        lines = []
        for p in papers:
            excerpt = p["abstract"][:400].rsplit(" ", 1)[0] if len(p["abstract"]) > 400 else p["abstract"]
            lines.append(f"[{p['cid']}] {p['title']}\n{excerpt}")
        prompt = RATING_PROMPT.format(topic=topic, papers="\n\n".join(lines))
        payload = {
            "model": str(self.model or "openai/gpt-oss-20b").strip(),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_completion_tokens": 3000,
            "response_format": {"type": "json_object"},
        }
        if payload["model"].startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"

        def call(body):
            req = urllib.request.Request(
                GROQ_URL, data=json.dumps(body).encode("utf-8"), method="POST",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                         "User-Agent": "ResearchPilot/0.3"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read())["choices"][0]["message"].get("content") or ""

        try:
            text = None
            for attempt in range(3):
                try:
                    text = call(payload)
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 400 and "response_format" in payload:
                        payload.pop("response_format")  # model without JSON mode: ask plainly
                        continue
                    if e.code == 429 and attempt < 2:
                        time.sleep(min(60, int(float(e.headers.get("retry-after", "20") or 20)) + 1))
                        continue
                    raise
            match = re.search(r"\{.*\}", text, re.S)
            items = json.loads(match.group(0))["papers"] if match else []
            ratings = {}
            for it in items:
                cid = str(it.get("id", "")).strip("[] ")
                ratings[cid] = {"relevance": max(0, min(10, int(_num(it.get("relevance"), 0)))),
                                "type": "review" if str(it.get("type", "")).lower().startswith("rev") else "study"}
            if not ratings:
                return {}, "LLM reply had no ratings; used keyword fallback"
            return ratings, ""
        except Exception as e:  # never lose the whole run because rating failed
            return {}, f"LLM rating failed ({e}); used keyword fallback"

    @staticmethod
    def _keyword_relevance(topic: str, p: dict) -> int:
        words = {w for w in re.findall(r"[a-z]{4,}", topic.lower())} - {"research", "latest", "developments", "recent"}
        if not words:
            return 5
        text = (p["title"] + " " + p["abstract"]).lower()
        return round(10 * sum(w in text for w in words) / len(words))

    # ------------------------------------------------------------------ main
    def _run(self) -> dict:
        cached = getattr(self, "_result", None)
        if cached is not None:
            return cached

        topic = str(self.topic or "").strip()
        df = self.candidates
        if df is None or len(df) == 0:
            raise ValueError("No candidate papers. Connect Multi-Source Search → Papers (table).")
        papers = []
        for i, row in enumerate(df.to_dict("records"), 1):
            papers.append({
                "cid": f"C{i}", "title": str(row.get("title") or ""), "authors": str(row.get("authors") or ""),
                "year": int(_num(row.get("year"), 0) or 0), "venue": str(row.get("venue") or ""),
                "sources": str(row.get("sources") or ""), "citations": _num(row.get("citations")),
                "url": str(row.get("url") or ""), "abstract": str(row.get("abstract") or ""),
                "doi": str(row.get("doi") or ""), "arxiv_id": str(row.get("arxiv_id") or ""),
                "pdf_url": str(row.get("pdf_url") or ""),
            })
        n_in = len(papers)
        this_year = datetime.date.today().year
        notes = []

        # 1. Year filter
        year_from = int(self.year_from or 0)
        if not year_from and self.auto_recent and RECENT_WORDS.search(topic):
            year_from = this_year - 2
            notes.append(f"Topic asks for recent work → auto year filter: {year_from}+")
        if year_from:
            before = len(papers)
            papers = [p for p in papers if p["year"] >= year_from]
            notes.append(f"Year filter {year_from}+: {before} → {len(papers)} papers")

        # 2. Relevance + type (one LLM call)
        ratings, problem = self._rate(topic, papers) if papers else ({}, "")
        if problem:
            notes.append("⚠️ " + problem)
        for p in papers:
            r = ratings.get(p["cid"])
            p["relevance"] = r["relevance"] if r else self._keyword_relevance(topic, p)
            llm_type = r["type"] if r else "study"
            p["type"] = "review" if (REVIEW_WORDS.search(p["title"]) or llm_type == "review") else "study"

            # 3. Score = relevance (0-10) + recency (0-1) + impact (0-1) + found-in-several-sources (0.5)
            age = max(1, this_year - p["year"] + 1) if p["year"] else 10
            p["recency"] = 1.0 if age <= 2 else 0.5 if age <= 4 else 0.0
            cpy = (p["citations"] or 0) / age
            p["impact"] = round(min(1.0, math.log10(1 + cpy) / 2), 2)  # ~100 citations/year → 1.0
            p["multi"] = 0.5 if "," in p["sources"] else 0.0
            p["score"] = round(p["relevance"] + p["recency"] + p["impact"] + p["multi"], 2)

        # 4. Drop weakly related papers
        min_rel = int(self.min_relevance or 0)
        dropped = [p for p in papers if p["relevance"] < min_rel]
        papers = [p for p in papers if p["relevance"] >= min_rel]

        # 5. Pick the best, with a cap on reviews
        papers.sort(key=lambda p: -p["score"])
        keep, max_rev = int(self.keep or 8), int(self.max_reviews or 0)
        chosen, n_rev, skipped_reviews = [], 0, 0
        for p in papers:
            if len(chosen) >= keep:
                break
            if p["type"] == "review":
                if n_rev >= max_rev:
                    skipped_reviews += 1
                    continue
                n_rev += 1
            chosen.append(p)
        for i, p in enumerate(chosen, 1):
            p["cite_id"] = f"P{i}"

        notes.append(f"Dropped for low relevance (<{min_rel}): {len(dropped)}")
        if skipped_reviews:
            notes.append(f"Reviews skipped by the cap of {max_rev}: {skipped_reviews}")
        if len(chosen) < 4:
            notes.append("⚠️ Fewer than 4 papers kept: broaden the keywords or lower the filters")

        self.status = (f"{n_in} candidates → {len(chosen)} kept "
                       f"({n_rev} reviews, {len(chosen) - n_rev} studies)")
        result = {"chosen": chosen, "dropped": dropped, "notes": notes, "n_in": n_in}
        self._result = result
        return result

    # ------------------------------------------------------------------ outputs
    def papers_context(self) -> Message:
        chosen = self._run()["chosen"]
        if not chosen:
            return Message(text="NO PAPERS FOUND.")
        return Message(text="\n\n".join(
            f"[{p['cite_id']}] {p['title']}\n"
            f"Authors: {p['authors'] or 'n/a'}\n"
            f"Year: {p['year'] or 'n/a'} | Venue: {p['venue'] or 'n/a'} | Type: {p['type']}\n"
            f"URL: {p['url']}\n"
            f"Abstract: {p['abstract']}" for p in chosen))

    def ranking_report(self) -> Message:
        r = self._run()
        rows = ["| ID | Score | Rel | Recency | Impact | Multi | Type | Year | Title |",
                "|---|---|---|---|---|---|---|---|---|"]
        for p in r["chosen"]:
            rows.append(f"| {p['cite_id']} | {p['score']} | {p['relevance']} | {p['recency']} | {p['impact']} | "
                        f"{p['multi']} | {p['type']} | {p['year'] or '?'} | {p['title'][:70]} |")
        dropped = "".join(f"\n- (rel {p['relevance']}) {p['title'][:80]}" for p in r["dropped"][:8])
        text = (f"### Ranking\n{r['n_in']} candidates → {len(r['chosen'])} kept\n\n"
                + "\n".join(f"- {n}" for n in r["notes"]) + "\n\n" + "\n".join(rows)
                + (f"\n\n**Dropped as weakly related:**{dropped}" if dropped else ""))
        return Message(text=text)

    def papers_table(self) -> DataFrame:
        cols = ["cite_id", "score", "relevance", "recency", "impact", "multi", "type", "year", "title",
                "authors", "venue", "sources", "citations", "url", "doi", "arxiv_id", "pdf_url", "abstract"]
        return DataFrame([{c: p.get(c) for c in cols} for p in self._run()["chosen"]])
