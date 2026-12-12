import json
import re
import time
import urllib.error
import urllib.request

from lfx.custom.custom_component.component import Component
from lfx.io import DataFrameInput, IntInput, Output, SecretStrInput, StrInput
from lfx.schema import DataFrame
from lfx.schema.message import Message

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

EXTRACT_PROMPT = """You extract facts from paper abstracts for a literature review.
Use ONLY what each abstract explicitly says. Never add outside knowledge.

For EACH paper return:
- "id": the paper ID exactly as given (e.g. "P1")
- "problem": the problem it addresses (one short sentence, or "Not stated")
- "method": what it proposes or does (one short sentence, or "Not stated")
- "data": datasets, benchmarks or study setting named in the abstract (or "Not stated")
- "results": EVERY distinct finding the abstract reports (main result, numbers, secondary discoveries;
  usually 2-4 for a study, often 0 for a review). Each item: {{"text": short finding, "evidence": exact quote}}
- "field_problems": shortcomings of EXISTING work or open problems in the field that the abstract says
  motivate the paper (e.g. "X is scarce", "current methods lack Y"). Each item: {{"text": ..., "evidence": exact quote}}
- "stated_gaps": limitations of THIS paper or future work it explicitly mentions.
  Each item: {{"text": short description, "evidence": exact quote}}. Empty list if none are stated.

EVIDENCE RULES (strict):
- "evidence" must be copied word-for-word from that paper's abstract, 5-25 words.
- Keep every number exactly as written in the abstract.
- If you cannot quote evidence for an item, leave the item out.

PAPERS:
{papers}

Reply with ONLY a JSON object: {{"papers": [ ... one object per paper ... ]}}"""


def _norm(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[‐-―−]", "-", s)          # all dashes → -
    s = re.sub(r"[‘’“”\"'`]", "", s)    # drop quote marks
    s = re.sub(r"[​-‏⁠﻿]", "", s)       # invisible chars
    s = re.sub(r"[^a-z0-9%.\- ]+", " ", s)
    return " ".join(s.split())


def _grounded(evidence: str, abstract: str) -> bool:
    """True if the evidence quote really appears in the abstract (exact, or ≥90% of its words in order-insensitive match)."""
    ev, ab = _norm(evidence), _norm(abstract)
    if len(ev) < 12:
        return False
    if ev in ab:
        return True
    words = ev.split()
    ab_words = set(ab.split())
    return len(words) >= 5 and sum(w in ab_words for w in words) / len(words) >= 0.9


def _numbers(s: str) -> set:
    return {n.rstrip(".") for n in re.findall(r"\d+(?:[.,]\d+)?", s or "")}


class PaperExtractorRP(Component):
    display_name = "Paper Extractor (ResearchPilot)"
    description = ("Turns each ranked paper into an evidence card (problem, method, data, results, stated gaps). "
                   "Every result and gap must quote the abstract word-for-word; code verifies each quote and "
                   "drops anything it cannot find.")
    icon = "file-search"
    name = "PaperExtractorRP"

    inputs = [
        DataFrameInput(name="papers", display_name="Ranked papers", info="Connect Paper Ranker → Ranked Papers (table)."),
        SecretStrInput(name="api_key", display_name="Groq API Key", required=True),
        StrInput(name="model", display_name="Extraction model", value="openai/gpt-oss-20b"),
        IntInput(name="max_tokens", display_name="Max tokens", value=5000),
    ]

    outputs = [
        Output(name="cards", display_name="Evidence Cards (for LLM)", method="cards", group_outputs=True),
        Output(name="extraction_report", display_name="Extraction Report", method="extraction_report", group_outputs=True),
        Output(name="table", display_name="Extracted (table)", method="table", group_outputs=True),
    ]

    # ------------------------------------------------------------------ LLM call with 429 handling
    def _call(self, prompt: str) -> str:
        body = {
            "model": str(self.model or "openai/gpt-oss-20b").strip(),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_completion_tokens": int(self.max_tokens or 5000),
            "response_format": {"type": "json_object"},
        }
        if body["model"].startswith("openai/gpt-oss"):
            body["reasoning_effort"] = "low"
        for attempt in range(3):
            req = urllib.request.Request(
                GROQ_URL, data=json.dumps(body).encode("utf-8"), method="POST",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                         "User-Agent": "ResearchPilot/0.4"})
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    return json.loads(resp.read())["choices"][0]["message"].get("content") or ""
            except urllib.error.HTTPError as e:
                if e.code == 400 and "response_format" in body:
                    body.pop("response_format")
                    continue
                if e.code == 429 and attempt < 2:
                    wait = min(60, int(float(e.headers.get("retry-after", "20") or 20)) + 1)
                    self.log(f"Groq rate limit: waiting {wait}s")
                    time.sleep(wait)
                    continue
                raise ValueError(f"Groq HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}") from e
        raise ValueError("Groq: too many retries")

    # ------------------------------------------------------------------ main
    def _run(self) -> dict:
        cached = getattr(self, "_result", None)
        if cached is not None:
            return cached
        df = self.papers
        if df is None or len(df) == 0:
            raise ValueError("No papers. Connect Paper Ranker → Ranked Papers (table).")
        papers = [{k: ("" if v is None else v) for k, v in row.items()} for row in df.to_dict("records")]
        by_id = {str(p.get("cite_id")): p for p in papers}

        listing = "\n\n".join(f"[{p['cite_id']}] {p['title']}\nAbstract: {p['abstract']}" for p in papers)
        notes, extracted = [], {}
        try:
            text = self._call(EXTRACT_PROMPT.format(papers=listing))
            match = re.search(r"\{.*\}", text, re.S)
            for item in (json.loads(match.group(0)).get("papers", []) if match else []):
                pid = str(item.get("id", "")).strip("[] ")
                if pid in by_id:
                    extracted[pid] = item
            if not extracted:
                notes.append("⚠️ Extractor returned no usable JSON; cards fall back to raw abstracts")
        except Exception as e:  # pipeline must keep working
            notes.append(f"⚠️ Extraction failed ({e}); cards fall back to raw abstracts")

        kept_total = dropped_total = 0
        dropped_items = []
        cards = []
        for p in papers:
            pid, abstract = str(p["cite_id"]), str(p["abstract"])
            item = extracted.get(pid)
            card = {"cite_id": pid, "title": p["title"], "year": p.get("year"), "type": p.get("type", ""),
                    "url": p.get("url", ""), "authors": p.get("authors", ""), "extracted": bool(item),
                    "problem": "", "method": "", "data": "", "results": [], "field_problems": [], "stated_gaps": [],
                    "abstract": abstract}
            if item:
                for f in ("problem", "method", "data"):
                    card[f] = str(item.get(f) or "Not stated").strip()
                abstract_numbers = _numbers(abstract)
                for field in ("results", "field_problems", "stated_gaps"):
                    for x in item.get(field) or []:
                        if not isinstance(x, dict):
                            continue
                        claim, ev = str(x.get("text", "")).strip(), str(x.get("evidence", "")).strip()
                        reason = None
                        if not _grounded(ev, abstract):
                            reason = "quote not found in abstract"
                        elif not _numbers(claim) <= abstract_numbers:
                            reason = f"number(s) {sorted(_numbers(claim) - abstract_numbers)} not in abstract"
                        if reason:
                            dropped_total += 1
                            dropped_items.append(f"{pid} {field}: {claim[:70]} ({reason})")
                        else:
                            kept_total += 1
                            card[field].append({"text": claim, "evidence": ev})
            cards.append(card)

        n_ok = sum(c["extracted"] for c in cards)
        notes.insert(0, f"Papers extracted: {n_ok} of {len(cards)}")
        notes.append(f"Verified items kept: {kept_total} · dropped as ungrounded: {dropped_total}")
        self.status = f"{n_ok}/{len(cards)} extracted · {kept_total} verified items · {dropped_total} dropped"
        result = {"cards": cards, "notes": notes, "dropped": dropped_items}
        self._result = result
        return result

    # ------------------------------------------------------------------ outputs
    def cards(self) -> Message:
        blocks = []
        for c in self._run()["cards"]:
            head = (f"[{c['cite_id']}] {c['title']}\nAuthors: {c['authors'] or 'n/a'}\n"
                    f"Year: {c['year'] or 'n/a'} | Type: {c['type'] or 'n/a'} | URL: {c['url']}")
            if not c["extracted"]:
                blocks.append(f"{head}\nAbstract: {c['abstract']}")
                continue
            res = "\n".join(f"  - {r['text']}" for r in c["results"]) or "  - (no verified results)"
            fp = "\n".join(f"  - {g['text']}" for g in c["field_problems"]) or "  - (none stated in abstract)"
            gaps = "\n".join(f"  - {g['text']}" for g in c["stated_gaps"]) or "  - (none stated in abstract)"
            blocks.append(f"{head}\nProblem: {c['problem']}\nMethod: {c['method']}\nData: {c['data']}\n"
                          f"Verified results:\n{res}\nOpen problems in the field (stated):\n{fp}\n"
                          f"Own limitations/future work (stated):\n{gaps}")
        return Message(text="\n\n".join(blocks))

    def extraction_report(self) -> Message:
        r = self._run()
        text = "### Extraction\n" + "\n".join(f"- {n}" for n in r["notes"])
        if r["dropped"]:
            text += "\n\n**Dropped (could not be verified against the abstract):**\n" + "\n".join(f"- {d}" for d in r["dropped"])
        return Message(text=text)

    def table(self) -> DataFrame:
        return DataFrame([{
            "cite_id": c["cite_id"], "title": c["title"], "year": c["year"], "type": c["type"],
            "problem": c["problem"], "method": c["method"], "data": c["data"],
            "results": " | ".join(r["text"] for r in c["results"]),
            "field_problems": " | ".join(g["text"] for g in c["field_problems"]),
            "stated_gaps": " | ".join(g["text"] for g in c["stated_gaps"]),
        } for c in self._run()["cards"]])