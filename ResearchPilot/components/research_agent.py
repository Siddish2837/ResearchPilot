import datetime
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from lfx.custom.custom_component.component import Component
from lfx.io import BoolInput, IntInput, MessageTextInput, Output, SecretStrInput, StrInput
from lfx.schema import DataFrame
from lfx.schema.message import Message

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
ATOM = {"a": "http://www.w3.org/2005/Atom"}
UA = {"User-Agent": "ResearchPilot/0.6 (student research project)"}
REVIEW_WORDS = re.compile(r"\b(survey|review|overview|systematic|meta-analysis|tutorial|perspective)\b", re.I)
FILLER = {"research", "researching", "developments", "development", "advances", "about", "the", "in", "on", "of", "for",
          "and", "a", "an", "to", "with", "what", "how", "are", "is", "study", "studies", "papers", "review"}
RECENT_WORDS = re.compile(r"\b(latest|recent|recently|emerging|current|state[- ]of[- ]the[- ]art|newest)\b", re.I)

PLAN_PROMPT = """You plan a literature search.

RESEARCH TOPIC: {topic}

A first scan of the literature found these paper titles:
{titles}

Identify the {n} most important DISTINCT research directions visible in these titles that answer the topic,
and turn each into a sub-question.
Rules:
- Choose directions that are CENTRAL to the topic as a researcher would understand it, and that are supported by
  at least 2 of the titles. Ignore titles that only share words with the topic but belong to another field
  (e.g. for a topic about RAG for language models, skip image-generation or decoding-speed papers).
- Each sub-question must name a SPECIFIC direction, technique or problem
  (good: "How does graph-based retrieval improve multi-hop question answering in RAG?").
- Do NOT use generic categories such as "main approaches", "applications", "use cases", "challenges",
  "architectures" or "evaluation metrics" on their own.
- Describe each direction as a TECHNIQUE FAMILY or problem area that several papers share
  (e.g. "iterative retrieval", "corrective retrieval", "graph-based retrieval"). Never build a sub-question
  around one paper, and never copy a paper's title words or method name into the sub-question or search phrases.
- The sub-questions must not overlap.
For each sub-question give exactly 2 search phrases:
- phrase 1: the main subject of the topic (1-3 words, standard terminology, acronyms expanded)
- phrase 2: the specific direction of this sub-question (1-3 words, the term papers would use)

Reply with ONLY JSON:
{{"subquestions": [{{"id": "Q1", "question": "...", "keywords": ["phrase 1", "phrase 2"]}}]}}"""

RATE_PROMPT = """You screen papers for a literature review on: {topic}

SUB-QUESTIONS:
{subqs}

For EACH paper, pick the ONE sub-question it answers best and rate relevance 0-10
(10 = directly answers it, 5 = partly, 0 = unrelated). Also give "type": "review" for surveys/reviews/overviews,
otherwise "study". Judge only from the title and excerpt.
Be strict about the SPECIFIC technique or direction named in the sub-question: a paper that fits the general area
but not that specific direction (e.g. a multi-hop method that is not graph-based, for a graph-based sub-question)
gets at most 4.

PAPERS:
{papers}

Reply with ONLY JSON: {{"papers": [{{"id": "C1", "sq": "Q1", "relevance": 7, "type": "study"}}]}}"""

REFINE_PROMPT = """A literature search on "{topic}" found too little evidence for these sub-questions:

{thin}

For each, propose 2 NEW search phrases (1-3 words each) using different wording or synonyms than the phrases
already tried. Keep the main subject of the topic as one phrase.

Reply with ONLY JSON: {{"refined": [{{"id": "Q1", "keywords": ["phrase 1", "phrase 2"]}}]}}"""


def _groq_limit(body: str) -> tuple[bool, float, str]:
    """Parse Groq's 429 message → (is_daily_limit, seconds_to_wait, short description)."""
    kind = re.search(r"on (tokens|requests) per (minute|day)(?: \((\w+)\))?", body or "")
    wait = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", body or "")
    secs = 0.0
    if wait:
        secs = int(wait.group(1) or 0) * 3600 + int(wait.group(2) or 0) * 60 + float(wait.group(3))
    desc = f"{kind.group(1)} per {kind.group(2)}" if kind else "rate limit"
    return bool(kind and kind.group(2) == "day"), secs, desc


def _clean(s) -> str:
    return " ".join(str(s or "").split())


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


class ResearchAgentRP(Component):
    display_name = "Research Agent (ResearchPilot)"
    description = ("Agent loop: plans sub-questions, searches arXiv / Semantic Scholar / OpenAlex for each, rates "
                   "relevance, checks coverage, re-searches thin sub-questions with new keywords, then selects a "
                   "balanced set of papers. Replaces the keyword prompt, Multi-Source Search and Paper Ranker.")
    icon = "bot"
    name = "ResearchAgentRP"

    inputs = [
        MessageTextInput(name="topic", display_name="Topic", info="Connect Chat Input."),
        SecretStrInput(name="api_key", display_name="Groq API Key", required=True),
        StrInput(name="model", display_name="Agent model", value="openai/gpt-oss-20b"),
        SecretStrInput(name="openalex_key", display_name="OpenAlex API Key", required=False),
        SecretStrInput(name="s2_key", display_name="Semantic Scholar API Key (optional)", required=False),
        IntInput(name="n_subquestions", display_name="Sub-questions", value=3),
        IntInput(name="per_source", display_name="Results per source per search", value=4),
        IntInput(name="keep", display_name="Papers to keep", value=8),
        IntInput(name="min_per_sq", display_name="Min relevant papers per sub-question", value=2),
        IntInput(name="max_rounds", display_name="Max search rounds", value=2,
                 info="Round 1 = planned searches. Later rounds re-search only thin sub-questions."),
        IntInput(name="max_reviews", display_name="Max reviews/surveys", value=3),
        IntInput(name="min_relevance", display_name="Min relevance (0-10)", value=5),
        IntInput(name="year_from", display_name="Only papers from year (0 = any)", value=0),
        BoolInput(name="auto_recent", display_name="Auto-recent", value=True,
                  info="If the topic says 'latest', 'recent', etc. and no year is set, keep the last 3 years."),
    ]

    outputs = [
        Output(name="papers_table", display_name="Selected Papers (table)", method="papers_table", group_outputs=True),
        Output(name="plan_text", display_name="Research Plan (for LLM)", method="plan_text", group_outputs=True),
        Output(name="agent_log", display_name="Agent Log", method="agent_log", group_outputs=True),
    ]

    # ================================================================== LLM
    def _llm_json(self, prompt: str, max_tokens: int = 3000) -> dict:
        body = {"model": str(self.model or "openai/gpt-oss-20b").strip(),
                "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                "max_completion_tokens": max_tokens, "response_format": {"type": "json_object"}}
        if body["model"].startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
        for attempt in range(6):
            req = urllib.request.Request(
                GROQ_URL, data=json.dumps(body).encode("utf-8"), method="POST",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json", **UA})
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    text = json.loads(resp.read())["choices"][0]["message"].get("content") or ""
                self._calls += 1
                m = re.search(r"[\[{].*[\]}]", text, re.S)
                data = json.loads(m.group(0)) if m else {}
                if isinstance(data, list):  # model returned a bare list: accept it under any expected key
                    data = {"subquestions": data, "papers": data, "refined": data}
                if not isinstance(data, dict):
                    return {}
                for key in ("subquestions", "papers", "refined"):  # drop malformed entries (e.g. strings)
                    if isinstance(data.get(key), list):
                        data[key] = [x for x in data[key] if isinstance(x, dict)]
                return data
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")
                if e.code == 400 and "response_format" in body:
                    body.pop("response_format")
                    continue
                if e.code == 429:
                    daily, secs, desc = _groq_limit(detail)
                    if daily:
                        raise ValueError(f"DAILY limit ({desc}) reached for {body['model']}; resets in about "
                                         f"{int(secs // 60)} min. Switch 'Agent model' or wait.") from e
                    if attempt < 5:
                        time.sleep(min(90.0, max(secs, float(e.headers.get("retry-after", "10") or 10)) + 2))
                        continue
                raise ValueError(f"Groq HTTP {e.code}: {detail[:300]}") from e
        raise ValueError("Groq: too many retries")

    # ================================================================== search (3 sources)
    def _get_json(self, url: str, headers: dict | None = None) -> dict:
        req = urllib.request.Request(url, headers={**UA, **(headers or {})})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())

    def _rec(self, **kw) -> dict:
        base = {"source": "", "title": "", "authors": "", "year": 0, "venue": "", "url": "", "pdf_url": "",
                "doi": "", "arxiv_id": "", "citations": None, "abstract": "", "rank": 99}
        base.update(kw)
        return base

    def _arxiv(self, kw: list[str], n: int) -> list[dict]:
        wait = 3.0 - (time.time() - getattr(self, "_last_arxiv", 0))
        if wait > 0:
            time.sleep(wait)  # arXiv asks for ~3 s between requests
        self._last_arxiv = time.time()
        q = " AND ".join(f'all:"{t}"' if " " in t else f"all:{t}" for t in kw)
        if self._year_from:  # keep relevance ranking, but only papers submitted since year_from
            q += f" AND submittedDate:[{self._year_from}01010000 TO {self._year + 1}01010000]"
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {"search_query": q, "start": 0, "max_results": n, "sortBy": "relevance", "sortOrder": "descending"})
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as resp:
            root = ET.fromstring(resp.read())
        out = []
        for i, e in enumerate(root.findall("a:entry", ATOM)):
            title = _clean(e.findtext("a:title", namespaces=ATOM))
            if title == "Error":
                continue
            link = (e.findtext("a:id", namespaces=ATOM) or "").replace("http://", "https://")
            out.append(self._rec(
                source="arXiv", title=title, rank=i, url=link, venue="arXiv preprint",
                authors=", ".join(_clean(a.findtext("a:name", namespaces=ATOM)) for a in e.findall("a:author", ATOM)),
                year=int((e.findtext("a:published", namespaces=ATOM) or "0")[:4] or 0),
                arxiv_id=re.sub(r"v\d+$", "", link.rsplit("/abs/", 1)[-1]),
                abstract=_clean(e.findtext("a:summary", namespaces=ATOM))))
        return out

    def _s2(self, kw: list[str], n: int) -> list[dict]:
        url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(
            {"query": " ".join(kw), "limit": n,
             "fields": "title,abstract,authors,year,venue,externalIds,url,citationCount,openAccessPdf",
             **({"year": f"{self._year_from}-"} if self._year_from else {})})
        headers = {"x-api-key": str(self.s2_key)} if str(self.s2_key or "").strip() else {}
        try:
            data = self._get_json(url, headers)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(3)
            data = self._get_json(url, headers)
        out = []
        for i, p in enumerate(data.get("data") or []):
            ext = p.get("externalIds") or {}
            out.append(self._rec(
                source="Semantic Scholar", title=_clean(p.get("title")), rank=i, year=int(p.get("year") or 0),
                authors=", ".join(_clean(a.get("name")) for a in (p.get("authors") or [])),
                venue=_clean(p.get("venue")), url=p.get("url") or "",
                pdf_url=(p.get("openAccessPdf") or {}).get("url") or "",
                doi=(ext.get("DOI") or "").lower(), arxiv_id=ext.get("ArXiv") or "",
                citations=p.get("citationCount"), abstract=_clean(p.get("abstract"))))
        return out

    def _openalex(self, kw: list[str], n: int) -> list[dict]:
        params = {"search": " ".join(kw), "per_page": n,
                  "filter": "has_abstract:true" + (f",publication_year:>{self._year_from - 1}" if self._year_from else ""),
                  "select": "id,doi,title,publication_year,authorships,abstract_inverted_index,cited_by_count,primary_location"}
        if str(self.openalex_key or "").strip():
            params["api_key"] = str(self.openalex_key).strip()
        data = self._get_json("https://api.openalex.org/works?" + urllib.parse.urlencode(params))
        out = []
        for i, w in enumerate(data.get("results") or []):
            inv = w.get("abstract_inverted_index") or {}
            words = sorted((pos, word) for word, poss in inv.items() for pos in poss)
            doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
            loc = w.get("primary_location") or {}
            out.append(self._rec(
                source="OpenAlex", title=_clean(w.get("title")), rank=i, year=int(w.get("publication_year") or 0),
                authors=", ".join(_clean((a.get("author") or {}).get("display_name")) for a in (w.get("authorships") or [])),
                venue=_clean((loc.get("source") or {}).get("display_name")),
                url=f"https://doi.org/{doi}" if doi else (w.get("id") or ""), pdf_url=loc.get("pdf_url") or "",
                doi=doi, arxiv_id=doi.split("arxiv.", 1)[1] if doi.startswith("10.48550/arxiv.") else "",
                citations=w.get("cited_by_count"), abstract=" ".join(x for _, x in words)))
        return out

    def _search(self, kw: list[str], n: int | None = None, arxiv_kw: list[str] | None = None) -> tuple[list[dict], list[str]]:
        n, recs, problems = n or max(1, int(self.per_source or 5)), [], []
        for label, fn in (("arXiv", self._arxiv), ("Semantic Scholar", self._s2), ("OpenAlex", self._openalex)):
            try:
                recs += fn(arxiv_kw if (label == "arXiv" and arxiv_kw) else kw, n)
            except urllib.error.HTTPError as e:
                problems.append(f"{label} HTTP {e.code}")
            except Exception as e:
                problems.append(f"{label} {type(e).__name__}")
        return recs, problems

    # ================================================================== merging
    @staticmethod
    def _keys(r: dict) -> list[str]:
        k = []
        if r["doi"]:
            k.append("doi:" + r["doi"])
        if r["arxiv_id"]:
            k.append("arxiv:" + re.sub(r"v\d+$", "", r["arxiv_id"]))
        if r["title"]:
            k.append("title:" + _norm_title(r["title"]))
        return k

    def _add(self, recs: list[dict], sq_id: str) -> int:
        """Merge new records into the pool; returns how many genuinely new papers were added."""
        new = 0
        for r in recs:
            if len(r["abstract"]) < 50:
                continue
            hit = next((self._index[k] for k in self._keys(r) if k in self._index), None)
            if hit is None:
                r = {**r, "sources": [r["source"]], "found_for": [sq_id], "cid": f"C{len(self._pool) + 1}"}
                self._pool.append(r)
                hit, new = len(self._pool) - 1, new + 1
            else:
                m = self._pool[hit]
                if r["source"] not in m["sources"]:
                    m["sources"].append(r["source"])
                if sq_id not in m["found_for"]:
                    m["found_for"].append(sq_id)
                for f in ("authors", "year", "pdf_url", "doi", "arxiv_id"):
                    if not m[f] and r[f]:
                        m[f] = r[f]
                if len(r["abstract"]) > len(m["abstract"]):
                    m["abstract"] = r["abstract"]
                if r["citations"] is not None:
                    m["citations"] = max(m["citations"] or 0, r["citations"])
                if m["venue"] in ("", "arXiv preprint") and r["venue"]:
                    m["venue"] = r["venue"]
            for k in self._keys(self._pool[hit]):
                self._index[k] = hit
        return new

    # ================================================================== rating + scoring
    def _rate(self, topic: str, plan: list[dict], papers: list[dict]) -> None:
        if not papers:
            return
        subqs = "\n".join(f"{q['id']}: {q['question']}" for q in plan)
        items = []
        for i in range(0, len(papers), 20):
            listing = "\n\n".join(
                f"[{p['cid']}] {p['title']}\n{p['abstract'][:300].rsplit(' ', 1)[0]}" for p in papers[i:i + 20])
            try:
                items += self._llm_json(RATE_PROMPT.format(topic=topic, subqs=subqs, papers=listing)).get("papers", [])
            except Exception as e:
                self._log.append(f"⚠️ Rating call failed ({str(e)[:220]}); keyword fallback used for that batch")
        got = {str(it.get("id", "")).strip("[] "): it for it in items}
        valid = {q["id"] for q in plan}
        for p in papers:
            it = got.get(p["cid"])
            if it:
                p["relevance"] = max(0, min(10, int(float(it.get("relevance") or 0))))
                p["sq"] = it.get("sq") if it.get("sq") in valid else next(
                    (f for f in p["found_for"] if f in valid), plan[0]["id"])
                llm_type = "review" if str(it.get("type", "")).lower().startswith("rev") else "study"
            else:  # fallback: word overlap with the sub-question it was found for
                q = next((x for x in plan if x["id"] in p["found_for"]), plan[0])
                words = set(re.findall(r"[a-z]{4,}", q["question"].lower()))
                text = (p["title"] + " " + p["abstract"]).lower()
                p["relevance"] = round(10 * sum(w in text for w in words) / max(1, len(words)))
                p["sq"], llm_type = q["id"], "study"
            p["type"] = "review" if (REVIEW_WORDS.search(p["title"]) or llm_type == "review") else "study"
            age = max(1, self._year - p["year"] + 1) if p["year"] else 10
            recency = 1.0 if age <= 2 else 0.5 if age <= 4 else 0.0
            impact = min(1.0, math.log10(1 + (p["citations"] or 0) / age) / 2)
            multi = 0.5 if len(p["sources"]) > 1 else 0.0
            p["score"] = round(p["relevance"] + recency + impact + multi, 2)

    def _eligible(self, p: dict) -> bool:
        return p.get("relevance", 0) >= int(self.min_relevance or 0) and (not self._year_from or p["year"] >= self._year_from)

    def _coverage(self, plan: list[dict]) -> dict:
        return {q["id"]: sum(1 for p in self._pool if p.get("sq") == q["id"] and self._eligible(p)) for q in plan}

    # ================================================================== main loop
    def _run(self) -> dict:
        cached = getattr(self, "_result", None)
        if cached is not None:
            return cached
        topic = _clean(self.topic)
        if not topic:
            raise ValueError("No topic. Connect Chat Input → Topic.")
        self._calls, self._pool, self._index, self._log = 0, [], {}, []
        self._last_arxiv = 0
        self._year = datetime.date.today().year
        self._year_from = int(self.year_from or 0)
        if not self._year_from and self.auto_recent and RECENT_WORDS.search(topic):
            self._year_from = self._year - 2
            self._log.append(f"Topic asks for recent work → year filter {self._year_from}+")
        n_sq = max(1, min(5, int(self.n_subquestions or 3)))

        # ---- 0. SCOPE: a quick broad search so the plan is based on what the literature actually contains
        core = " ".join(w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]*", topic)
                        if w.lower() not in FILLER and not RECENT_WORDS.fullmatch(w))
        arxiv_terms = [w for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]{2,}", core) if w.lower() not in FILLER][:5]
        scope_recs, problems = self._search([core or topic], n=max(4, int(self.per_source or 5)) + 2, arxiv_kw=arxiv_terms)
        self._add(scope_recs, "Q0")
        self._log.append(f"**Scoping scan** [{core}]: {len(self._pool)} papers"
                         + (f" · ⚠️ {'; '.join(problems)}" if problems else ""))
        titles = "\n".join(f"- {p['title']} ({p['year'] or 'n.d.'})" for p in self._pool[:25]) or "(no titles found)"

        # ---- 1. PLAN
        plan = []
        try:
            for i, q in enumerate(self._llm_json(PLAN_PROMPT.format(topic=topic, n=n_sq, titles=titles)).get("subquestions", [])[:n_sq], 1):
                kws = [" ".join(_clean(k).split()[:3]) for k in (q.get("keywords") or []) if _clean(k)][:2]
                if q.get("question") and kws:
                    plan.append({"id": f"Q{i}", "question": _clean(q["question"]), "keywords": kws, "tried": [kws]})
        except Exception as e:
            self._log.append(f"⚠️ Planning failed ({str(e)[:220]})")
        if not plan:  # fallback: one sub-question = the topic itself
            words = [w for w in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", topic)
                     if not RECENT_WORDS.match(w) and w.lower() not in {"research", "developments", "about"}]
            plan = [{"id": "Q1", "question": topic, "keywords": [" ".join(words[:4]) or topic], "tried": []}]
            plan[0]["tried"].append(plan[0]["keywords"])
            self._log.append("Plan fallback: searching the topic as a single question")
        self._plan = plan
        self._log.append("**Plan**")
        self._log += [f"- {q['id']}: {q['question']}  ·  search: {', '.join(q['keywords'])}" for q in plan]

        # ---- 2. SEARCH → RATE → CHECK COVERAGE → RE-SEARCH (loop)
        need = max(1, int(self.min_per_sq or 2))
        targets = plan
        scoped = list(self._pool)  # scoping papers get rated in round 1
        for rnd in range(1, max(1, int(self.max_rounds or 2)) + 1):
            self._log.append(f"**Round {rnd}**")
            new_papers = scoped if rnd == 1 else []
            for q in targets:
                recs, problems = self._search(q["keywords"])
                before = len(self._pool)
                added = self._add(recs, q["id"])
                new_papers += self._pool[before:]
                self._log.append(f"- {q['id']} search [{', '.join(q['keywords'])}]: {len(recs)} results, {added} new papers"
                                 + (f" · ⚠️ {'; '.join(problems)}" if problems else ""))
            self._rate(topic, plan, new_papers)
            cov = self._coverage(plan)
            self._log.append("- Coverage (relevant papers per sub-question): "
                             + ", ".join(f"{k}={v}" + (" ✅" if v >= need else " ⚠️ thin") for k, v in cov.items()))
            thin = [q for q in plan if cov[q["id"]] < need]
            if not thin:
                self._log.append("- Every sub-question has enough evidence → stop searching")
                break
            if rnd == int(self.max_rounds or 2):
                self._log.append(f"- Still thin after {rnd} rounds: {', '.join(q['id'] for q in thin)} → continuing with what was found")
                break
            # REFINE keywords for thin sub-questions only
            desc = "\n".join(f"{q['id']}: {q['question']} (phrases already tried: "
                             f"{'; '.join(', '.join(t) for t in q['tried'])})" for q in thin)
            try:
                refined = {r.get("id"): r for r in self._llm_json(REFINE_PROMPT.format(topic=topic, thin=desc)).get("refined", [])}
            except Exception as e:
                refined = {}
                self._log.append(f"⚠️ Refinement failed ({str(e)[:100]})")
            targets = []
            for q in thin:
                kws = [_clean(k) for k in ((refined.get(q["id"]) or {}).get("keywords") or []) if _clean(k)][:2]
                if kws and kws not in q["tried"]:
                    q["keywords"] = kws
                    q["tried"].append(kws)
                    targets.append(q)
                    self._log.append(f"- Refining {q['id']} → new search: {', '.join(kws)}")
            if not targets:
                self._log.append("- No new search phrases available → stop")
                break

        # ---- 3. SELECT a balanced set (round-robin across sub-questions, best score first, review cap)
        keep, max_rev = max(1, int(self.keep or 8)), int(self.max_reviews or 0)
        queues = {q["id"]: sorted([p for p in self._pool if p.get("sq") == q["id"] and self._eligible(p)],
                                  key=lambda p: -p["score"]) for q in plan}
        chosen, n_rev = [], 0
        rev_in_sq = {q["id"]: 0 for q in plan}  # at most 1 review per sub-question, so each has primary studies
        while len(chosen) < keep and any(queues.values()):
            for q in plan:
                while queues[q["id"]]:
                    p = queues[q["id"]].pop(0)
                    if p["type"] == "review" and (n_rev >= max_rev or rev_in_sq[q["id"]] >= 1):
                        continue
                    n_rev += p["type"] == "review"
                    rev_in_sq[q["id"]] += p["type"] == "review"
                    chosen.append(p)
                    break
                if len(chosen) >= keep:
                    break
        order = {q["id"]: i for i, q in enumerate(plan)}
        chosen.sort(key=lambda p: (order[p["sq"]], -p["score"]))
        for i, p in enumerate(chosen, 1):
            p["cite_id"] = f"P{i}"

        per_sq = {q["id"]: [p["cite_id"] for p in chosen if p["sq"] == q["id"]] for q in plan}
        self._log.append("**Selection**")
        self._log += [f"- {q['id']}: {', '.join(per_sq[q['id']]) or '(no papers)'}" for q in plan]
        self._log.append(f"- {len(self._pool)} unique papers seen · {len(chosen)} kept "
                         f"({n_rev} reviews) · {self._calls} LLM calls")
        self.status = f"{len(plan)} sub-questions · {len(self._pool)} papers seen · {len(chosen)} kept · {self._calls} LLM calls"
        if not chosen:
            raise ValueError("No relevant papers found. Lower 'Min relevance' or broaden the topic.\n" + "\n".join(self._log))
        result = {"plan": plan, "chosen": chosen, "per_sq": per_sq}
        self._result = result
        return result

    # ================================================================== outputs
    def papers_table(self) -> DataFrame:
        r = self._run()
        qtext = {q["id"]: q["question"] for q in r["plan"]}
        cols = ["cite_id", "sq", "score", "relevance", "type", "year", "title", "authors", "venue", "citations",
                "url", "doi", "arxiv_id", "pdf_url", "abstract"]
        rows = []
        for p in r["chosen"]:
            row = {c: p.get(c) for c in cols}
            row["sources"] = ", ".join(p["sources"])
            row["subquestion"] = qtext[p["sq"]]
            rows.append(row)
        return DataFrame(rows)

    def plan_text(self) -> Message:
        r = self._run()
        return Message(text="\n".join(
            f"{q['id']}: {q['question']}  →  papers: {', '.join(r['per_sq'][q['id']]) or 'none found'}"
            for q in r["plan"]))

    def agent_log(self) -> Message:
        self._run()
        return Message(text="### Research agent log\n" + "\n".join(self._log))