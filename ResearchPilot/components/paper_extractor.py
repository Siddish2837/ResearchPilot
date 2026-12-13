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

EXTRACT_PROMPT = """You extract facts from research papers for a literature review.
Each paper's TEXT is its abstract, sometimes followed by passages from the full paper marked [Full text · section].
Use ONLY what the TEXT explicitly says. Never add outside knowledge.

For EACH paper return:
- "id": the paper ID exactly as given (e.g. "P1")
- "problem": the problem it addresses (one short sentence, or "Not stated")
- "method": what it proposes or does (one short sentence, or "Not stated")
- "data": datasets, benchmarks or study setting named in the text (or "Not stated")
- "results": EVERY distinct finding the text reports (main result, numbers, secondary discoveries;
  usually 2-4 for a study, often 0 for a review). Each item: {{"text": short finding, "evidence": exact quote}}
- "field_problems": shortcomings of EXISTING work or open problems in the field that the abstract says
  motivate the paper (e.g. "X is scarce", "current methods lack Y"). Each item: {{"text": ..., "evidence": exact quote}}
- "stated_gaps": limitations of THIS paper or future work it explicitly mentions (full-text passages often contain these).
  Each item: {{"text": short description, "evidence": exact quote}}. Empty list if none are stated.

EVIDENCE RULES (strict):
- "evidence" must be copied word-for-word from that paper's TEXT, 5-25 words.
- Keep every number exactly as written in the TEXT.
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


def _groq_limit(body: str) -> tuple[bool, float, str]:
    """Parse Groq's 429 message → (is_daily_limit, seconds_to_wait, short description)."""
    kind = re.search(r"on (tokens|requests) per (minute|day)(?: \((\w+)\))?", body or "")
    wait = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", body or "")
    secs = 0.0
    if wait:
        secs = int(wait.group(1) or 0) * 3600 + int(wait.group(2) or 0) * 60 + float(wait.group(3))
    desc = f"{kind.group(1)} per {kind.group(2)}" if kind else "rate limit"
    return bool(kind and kind.group(2) == "day"), secs, desc


def _parse_papers(text: str) -> list[dict]:
    """Parse the extractor's JSON; if it is broken or cut off, salvage every complete paper object."""
    m = re.search(r"[\[{].*[\]}]", text or "", re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            items = data.get("papers", []) if isinstance(data, dict) else data if isinstance(data, list) else []
            return [x for x in items if isinstance(x, dict)]
        except ValueError:
            pass
    dec, items = json.JSONDecoder(), []
    for mm in re.finditer(r'\{\s*"id"\s*:', text or ""):
        try:
            obj, _ = dec.raw_decode(text, mm.start())
            if isinstance(obj, dict):
                items.append(obj)
        except ValueError:
            continue
    return items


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
        IntInput(name="batch_size", display_name="Papers per call", value=4,
                 info="Smaller batches = more reliable extraction (and fewer mixed-up papers), but more calls."),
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
        for attempt in range(6):
            req = urllib.request.Request(
                GROQ_URL, data=json.dumps(body).encode("utf-8"), method="POST",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                         "User-Agent": "ResearchPilot/0.4"})
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    choice = json.loads(resp.read())["choices"][0]
                self._truncated = choice.get("finish_reason") == "length"
                return choice["message"].get("content") or ""
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")
                if e.code == 400 and "response_format" in body:
                    body.pop("response_format")
                    continue
                if e.code == 429:
                    daily, secs, desc = _groq_limit(detail)
                    if daily:
                        raise ValueError(f"DAILY limit ({desc}) reached for {body['model']}; resets in about "
                                         f"{int(secs // 60)} min. Switch this node's model (each Groq model has its "
                                         f"own daily limit) or wait.") from e
                    if attempt < 5:
                        wait = min(90.0, max(secs, float(e.headers.get("retry-after", "10") or 10)) + 2)
                        self.log(f"Groq {desc} limit: waiting {wait:.0f}s")
                        time.sleep(wait)
                        continue
                raise ValueError(f"Groq HTTP {e.code}: {detail[:300]}") from e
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

        for p in papers:
            p["text"] = str(p.get("source_text") or p.get("abstract") or "")
        notes, extracted, calls = [], {}, 0

        def run_batch(batch: list[dict]) -> None:
            nonlocal calls
            listing = "\n\n".join(f"[{p['cite_id']}] {p['title']}\nTEXT: {p['text']}" for p in batch)
            allowed = {str(p["cite_id"]) for p in batch}
            calls += 1
            self._truncated = False
            text = self._call(EXTRACT_PROMPT.format(papers=listing))
            got = 0
            for item in _parse_papers(text):
                pid = str(item.get("id", "")).strip("[] ")
                if pid in allowed:  # only accept papers that were actually in this batch
                    extracted[pid] = item
                    got += 1
            if self._truncated:
                notes.append(f"⚠️ Output cut off at Max tokens ({len(batch)} papers in the call; {got} salvaged). "
                             f"Raise Max tokens or lower Papers per call.")

        size = max(1, int(self.batch_size or 4))
        for i in range(0, len(papers), size):
            try:
                run_batch(papers[i:i + size])
            except Exception as e:  # one failed batch must not stop the others
                notes.append(f"⚠️ Batch {i // size + 1} failed ({str(e)[:220]})")
        # Retry missing papers in SMALLER batches (never repeat the identical request)
        retry_size = size
        while retry_size > 1 and not any("DAILY limit" in n for n in notes):
            missing = [p for p in papers if str(p["cite_id"]) not in extracted]
            if not missing:
                break
            retry_size = max(1, retry_size // 2)
            for i in range(0, len(missing), retry_size):
                try:
                    run_batch(missing[i:i + retry_size])
                except Exception as e:
                    notes.append(f"⚠️ Retry ({retry_size} per call) failed ({str(e)[:220]})")
        still = [str(p["cite_id"]) for p in papers if str(p["cite_id"]) not in extracted]
        if still:
            notes.append(f"⚠️ Not extracted (card shows raw text instead): {', '.join(still)}")

        kept_total = dropped_total = kept_fulltext = 0
        dropped_items = []
        cards = []
        for p in papers:
            pid, abstract = str(p["cite_id"]), p["text"]  # verify against everything the model was shown
            item = extracted.get(pid)
            card = {"cite_id": pid, "title": p["title"], "year": p.get("year"), "type": p.get("type", ""),
                    "url": p.get("url", ""), "authors": p.get("authors", ""), "extracted": bool(item),
                    "fulltext": "[Full text" in abstract,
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
                            reason = "quote not found in source text"
                        elif not _numbers(claim) <= abstract_numbers:
                            reason = f"number(s) {sorted(_numbers(claim) - abstract_numbers)} not in source text"
                        if reason:
                            dropped_total += 1
                            dropped_items.append(f"{pid} {field}: {claim[:70]} ({reason})")
                        else:
                            kept_total += 1
                            from_full = not _grounded(ev, str(p.get("abstract") or ""))
                            kept_fulltext += from_full
                            card[field].append({"text": claim, "evidence": ev, "from_full_text": from_full})
            cards.append(card)

        n_ok = sum(c["extracted"] for c in cards)
        notes.insert(0, f"Papers extracted: {n_ok} of {len(cards)} ({calls} LLM calls, {size} papers per call)")
        notes.append(f"Verified items kept: {kept_total} · dropped as ungrounded: {dropped_total}")
        n_ft = sum(1 for p in papers if "[Full text" in p["text"])
        notes.append(f"Papers with full-text passages: {n_ft} · items whose evidence came from full text: {kept_fulltext}")
        self.status = f"{n_ok}/{len(cards)} extracted · {kept_total} verified items · {dropped_total} dropped"
        result = {"cards": cards, "notes": notes, "dropped": dropped_items}
        self._result = result
        return result

    # ------------------------------------------------------------------ outputs
    def cards(self) -> Message:
        blocks = []
        for c in self._run()["cards"]:
            head = (f"[{c['cite_id']}] {c['title']}\nAuthors: {c['authors'] or 'n/a'}\n"
                    f"Year: {c['year'] or 'n/a'} | Type: {c['type'] or 'n/a'} | "
                    f"Read: {'abstract + full-text passages' if c['fulltext'] else 'abstract only'} | URL: {c['url']}")
            if not c["extracted"]:
                blocks.append(f"{head}\nText: {c['abstract']}")
                continue
            tag = lambda x: " (full text)" if x.get("from_full_text") else ""
            res = "\n".join(f"  - {r['text']}{tag(r)}" for r in c["results"]) or "  - (no verified results)"
            fp = "\n".join(f"  - {g['text']}{tag(g)}" for g in c["field_problems"]) or "  - (none stated)"
            gaps = "\n".join(f"  - {g['text']}{tag(g)}" for g in c["stated_gaps"]) or "  - (none stated)"
            blocks.append(f"{head}\nProblem: {c['problem']}\nMethod: {c['method']}\nData: {c['data']}\n"
                          f"Verified results:\n{res}\nOpen problems in the field (stated):\n{fp}\n"
                          f"Own limitations/future work (stated):\n{gaps}")
        return Message(text="\n\n".join(blocks))

    def extraction_report(self) -> Message:
        r = self._run()
        text = "### Extraction\n" + "\n".join(f"- {n}" for n in r["notes"])
        if r["dropped"]:
            text += "\n\n**Dropped (could not be verified against the source text):**\n" + "\n".join(f"- {d}" for d in r["dropped"])
        return Message(text=text)

    def table(self) -> DataFrame:
        return DataFrame([{
            "cite_id": c["cite_id"], "title": c["title"], "year": c["year"], "type": c["type"],
            "problem": c["problem"], "method": c["method"], "data": c["data"],
            "results": " | ".join(r["text"] for r in c["results"]),
            "field_problems": " | ".join(g["text"] for g in c["field_problems"]),
            "stated_gaps": " | ".join(g["text"] for g in c["stated_gaps"]),
        } for c in self._run()["cards"]])