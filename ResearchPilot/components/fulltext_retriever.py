import io
import math
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from html.parser import HTMLParser

from lfx.custom.custom_component.component import Component
from lfx.io import DataFrameInput, IntInput, MessageTextInput, Output
from lfx.schema import DataFrame
from lfx.schema.message import Message

UA = {"User-Agent": "ResearchPilot/0.5 (student research project)"}
STOP = set("""a an the and or of to in on for with by from as at is are was were be been being this that these those it its
we our us they their them which who whom what when where how why can could may might will would should do does did done
not no than then also into over under between about via such using use used based new paper study approach method methods
propose proposed show shows shown results result research latest recent developments development""".split())
END_SECTION = re.compile(r"^\s*(\d+[\.\s]*)?(references|bibliography|acknowledg|appendix|supplementary)", re.I)
SECTION_PREF = {
    "results": re.compile(r"result|experiment|evaluation|empirical|analysis|performance|ablation|benchmark|finding", re.I),
    "limitations": re.compile(r"limitation|discussion|conclusion|future|challenge|open (problem|question)|threat", re.I),
    "method": re.compile(r"method|approach|framework|architecture|model|design|proposed|system", re.I),
}
SECTION_AVOID = re.compile(r"^\s*(\d+(\.\d+)*\.?\s*)?(abstract|related work|background|preliminar|introduction|"
                           r"literature review|prior work)", re.I)


def _section_weight(intent: str, section: str) -> float:
    if SECTION_AVOID.match(section or ""):
        return 0.4
    if SECTION_PREF[intent].search(section or ""):
        return 1.6
    return 1.0


INTENTS = {
    "results": "results outperforms improvement improves accuracy achieves performance experiments baseline evaluation",
    "limitations": "limitation limitations future work challenge challenges however fails drawback remains open",
    "method": "method architecture framework approach model propose design",
}


# ---------------------------------------------------------------- HTML → sections (arXiv HTML / LaTeXML)
class _ArxivHTML(HTMLParser):
    SKIP = {"script", "style", "nav", "footer", "header", "table", "figure", "button", "svg"}
    BLOCK = {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "figcaption"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.skip_depth, self.in_math, self.buf, self.blocks = 0, 0, [], []
        self.heading, self.stop = "", False
        self._tag_stack = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        classes = set((a.get("class") or "").split())  # exact class names: "ltx_authors_1line" must NOT match "ltx_authors"
        skip = tag in self.SKIP or bool(classes & {"ltx_bibliography", "ltx_abstract", "ltx_authors", "ltx_appendix"})
        self._tag_stack.append((tag, skip))
        if skip:
            self.skip_depth += 1
        if tag == "math":
            self.in_math += 1
            if not self.skip_depth and a.get("alttext"):
                self.buf.append(" " + a["alttext"] + " ")

    def handle_endtag(self, tag):
        while self._tag_stack:
            t, skip = self._tag_stack.pop()
            if skip:
                self.skip_depth -= 1
            if t == "math":
                self.in_math -= 1
            if t == tag:
                break
        if tag in self.BLOCK and not self.skip_depth:
            text = " ".join("".join(self.buf).split())
            self.buf = []
            if not text or self.stop:
                return
            if tag.startswith("h"):
                if END_SECTION.match(text):
                    self.stop = True
                else:
                    self.heading = text[:80]
            else:
                self.blocks.append((self.heading, text))

    def handle_data(self, data):
        if not self.skip_depth and not self.in_math and not self.stop:
            self.buf.append(data)


def _html_blocks(html: str) -> list[tuple[str, str]]:
    p = _ArxivHTML()
    p.feed(html)
    return p.blocks


HEADING = re.compile(
    r"^(?:(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+([A-Z][A-Za-z0-9&,:\-\s]{2,70})"
    r"|(Abstract|Introduction|Related Work|Background|Methods?|Methodology|Approach|Experiments?|"
    r"Experimental Setup|Results(?: and Discussion)?|Evaluation|Discussion|Limitations?|"
    r"Conclusions?(?: and Future Work)?|Future Work|References|Bibliography|Acknowledge?ments?|Appendix\b.*))\s*$")


def _pdf_blocks(data: bytes, max_pages: int = 20) -> list[tuple[str, str]]:
    from pypdf import PdfReader  # ships with Langflow; imported lazily so missing pypdf only disables PDFs
    reader = PdfReader(io.BytesIO(data))
    text = "\n".join((page.extract_text() or "") for page in reader.pages[:max_pages])
    text = re.sub(r"-\n(\w)", r"\1", text)  # re-join hyphenated line breaks
    blocks, heading, buf = [], "", []

    def flush():
        para = " ".join(" ".join(buf).split())
        if len(para) > 80:
            blocks.append((heading, para))
        buf.clear()

    total, seen = max(1, len(text)), 0
    for line in text.splitlines():
        seen += len(line) + 1
        ln = line.strip()
        words = ln.split()
        if 0 < len(words) <= 9 and HEADING.match(ln) and not ln.endswith((".", ",")):
            if END_SECTION.match(ln) and seen > 0.4 * total:  # ignore early mentions (e.g. a contents list)
                flush()
                break  # stop at References / Acknowledgements / Appendix
            flush()
            heading = ln[:80]
            continue
        if not ln:
            flush()
        else:
            buf.append(ln)
            if len(buf) > 12:  # PDFs often lack blank lines: cut long runs into paragraphs
                flush()
    flush()
    if any(h for h, _ in blocks):  # headings detected → drop front matter and the repeated abstract
        blocks = [(h, t) for h, t in blocks if h and not re.match(r"abstract\b", h, re.I)]
    return blocks


# ---------------------------------------------------------------- BM25
def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()) if t not in STOP and len(t) > 1]


class _BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.docs, self.k1, self.b = docs, k1, b
        self.avgdl = sum(map(len, docs)) / max(1, len(docs))
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in docs]

    def score(self, query: list[str], i: int) -> float:
        tf, dl, s = self.tf[i], len(self.docs[i]), 0.0
        for t in set(query):
            if t in tf:
                f = tf[t]
                s += self.idf.get(t, 0) * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s


class FullTextRetrieverRP(Component):
    display_name = "Full-Text Retriever (ResearchPilot)"
    description = ("Fetches full text for each ranked paper (arXiv HTML, then PDF), splits it into chunks, and uses "
                   "BM25 keyword search to pick the most relevant passages per paper. No API key or extra install needed.")
    icon = "file-text"
    name = "FullTextRetrieverRP"

    inputs = [
        MessageTextInput(name="topic", display_name="Topic", info="Connect Chat Input."),
        DataFrameInput(name="papers", display_name="Ranked papers", info="Connect Paper Ranker → Ranked Papers (table)."),
        IntInput(name="passages_per_paper", display_name="Passages per paper", value=2,
                 info="1 = results only, 2 = results + limitations, 3 = + method. More passages = more tokens."),
        IntInput(name="chunk_words", display_name="Words per passage", value=120),
    ]

    outputs = [
        Output(name="papers_fulltext", display_name="Papers + Passages (table)", method="papers_fulltext", group_outputs=True),
        Output(name="retrieval_report", display_name="Retrieval Report", method="retrieval_report", group_outputs=True),
    ]

    # ------------------------------------------------------------ fetching
    def _get(self, url: str, max_bytes: int = 15_000_000) -> tuple[bytes, str]:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.read(max_bytes), (resp.headers.get("Content-Type") or "").lower()

    def _fetch_blocks(self, p: dict) -> tuple[list, str]:
        arxiv_id = re.sub(r"v\d+$", "", str(p.get("arxiv_id") or "").strip())
        if not arxiv_id:  # fall back to the URL or DOI, e.g. arxiv.org/abs/2510.22344v1 or 10.48550/arXiv.2510.22344
            m = re.search(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", str(p.get("url") or "")) or \
                re.search(r"10\.48550/arxiv\.(\d{4}\.\d{4,5})", str(p.get("doi") or ""), re.I)
            arxiv_id = m.group(1) if m else ""
        tries = []
        if arxiv_id:
            tries.append(("arXiv HTML", f"https://arxiv.org/html/{arxiv_id}"))
            tries.append(("arXiv PDF", f"https://arxiv.org/pdf/{arxiv_id}"))
        if p.get("pdf_url") and "arxiv.org" not in str(p["pdf_url"]):
            tries.append(("open-access PDF", str(p["pdf_url"])))
        reasons = []
        for label, url in tries:
            try:
                data, ctype = self._get(url)
                time.sleep(1)  # be polite to arXiv
                if "html" in ctype:
                    blocks = _html_blocks(data.decode("utf-8", "replace"))
                elif "pdf" in ctype or data[:4] == b"%PDF":
                    blocks = _pdf_blocks(data)
                else:
                    reasons.append(f"{label}: unexpected content")
                    continue
                n_words = sum(len(t.split()) for _, t in blocks)
                if n_words > 300:
                    return blocks, label + (f" [{'; '.join(reasons)}]" if reasons else "")
                detail = f"{n_words} words"
                if "html" in ctype:
                    m = re.search(rb"<title[^>]*>(.*?)</title>", data[:20000], re.I | re.S)
                    title = " ".join((m.group(1).decode("utf-8", "replace") if m else "").split())[:50]
                    detail += f", {len(data) // 1024} KB, title '{title}'"
                reasons.append(f"{label}: too little text ({detail})")
            except ImportError:
                reasons.append(f"{label}: PDF reader not available")
            except urllib.error.HTTPError as e:
                reasons.append(f"{label}: HTTP {e.code}")
            except Exception as e:
                reasons.append(f"{label}: {type(e).__name__}")
        return [], "; ".join(reasons) or "no arXiv ID or open-access PDF"

    def _chunk(self, blocks: list, size: int) -> list[dict]:
        chunks, overlap = [], max(10, size // 4)
        by_section: dict[str, list[str]] = {}
        for heading, text in blocks:
            by_section.setdefault(heading, []).append(text)
        for heading, paras in by_section.items():
            words = " ".join(paras).split()
            step = max(1, size - overlap)
            for start in range(0, max(1, len(words) - overlap), step):
                piece = words[start: start + size]
                if len(piece) >= 30:
                    chunks.append({"section": heading or "Body", "text": " ".join(piece)})
        return chunks

    # ------------------------------------------------------------ main
    def _run(self) -> dict:
        cached = getattr(self, "_result", None)
        if cached is not None:
            return cached
        df = self.papers
        if df is None or len(df) == 0:
            raise ValueError("No papers. Connect Paper Ranker → Ranked Papers (table).")
        papers = [{k: ("" if v is None or (isinstance(v, float) and math.isnan(v)) else v) for k, v in r.items()}
                  for r in df.to_dict("records")]
        missing_cols = [c for c in ("arxiv_id", "pdf_url") if c not in df.columns]
        size = max(60, int(self.chunk_words or 120))
        k = max(1, min(3, int(self.passages_per_paper or 2)))
        intents = ["results", "limitations", "method"][:k]

        # 1. Fetch + chunk every paper
        all_chunks = []
        for p in papers:
            blocks, how = self._fetch_blocks(p)
            p["chunks"] = self._chunk(blocks, size) if blocks else []
            p["fulltext_status"] = f"✅ {how} ({len(p['chunks'])} chunks)" if p["chunks"] else f"— abstract only ({how})"
            for c in p["chunks"]:
                c["paper"] = p["cite_id"]
                all_chunks.append(c)

        # 2. BM25 over all chunks of all papers (IDF is shared, so rare words matter across the whole collection)
        topic_terms = _tokens(str(self.topic or ""))
        bm25 = _BM25([_tokens(c["section"] + " " + c["text"]) for c in all_chunks]) if all_chunks else None
        index = {id(c): i for i, c in enumerate(all_chunks)}

        for p in papers:
            p["passages"] = []
            if not p["chunks"] or bm25 is None:
                continue
            used = set()
            for intent in intents:
                query = topic_terms + _tokens(INTENTS[intent])
                scored = sorted(((bm25.score(query, index[id(c)]) * _section_weight(intent, c["section"]), j)
                                 for j, c in enumerate(p["chunks"]) if j not in used), reverse=True)
                if scored and scored[0][0] > 0:
                    s, j = scored[0]
                    used.add(j)
                    c = p["chunks"][j]
                    p["passages"].append({"intent": intent, "section": c["section"], "score": round(s, 2), "text": c["text"]})

            extra = "\n\n".join(f"[Full text · {x['section']}] {x['text']}" for x in p["passages"])
            p["source_text"] = str(p.get("abstract", "")) + ("\n\n" + extra if extra else "")

        for p in papers:
            p.setdefault("source_text", str(p.get("abstract", "")))
        n_full = sum(1 for p in papers if p["chunks"])
        self.status = f"Full text for {n_full}/{len(papers)} papers · {len(all_chunks)} chunks indexed (BM25)"
        result = {"papers": papers, "n_chunks": len(all_chunks), "n_full": n_full, "missing_cols": missing_cols}
        self._result = result
        return result

    # ------------------------------------------------------------ outputs
    def papers_fulltext(self) -> DataFrame:
        rows = []
        for p in self._run()["papers"]:
            row = {k: v for k, v in p.items() if k not in ("chunks", "passages")}
            row["passages"] = " || ".join(f"({x['intent']}, {x['section']}) {x['text']}" for x in p["passages"])
            rows.append(row)
        return DataFrame(rows)

    def retrieval_report(self) -> Message:
        r = self._run()
        lines = [f"### Full-text retrieval (BM25)",
                 f"Full text found for **{r['n_full']} of {len(r['papers'])}** papers · {r['n_chunks']} chunks indexed", "",
                 "| ID | Full text | Passages picked (intent · section · BM25 score) |", "|---|---|---|"]
        if r["missing_cols"]:
            lines.insert(2, f"⚠️ The input table has no {' / '.join(r['missing_cols'])} column. Update the **Paper Ranker** "
                            "code to the latest paper_ranker.py so paper links are passed through.\n")
        for p in r["papers"]:
            picked = "; ".join(f"{x['intent']} · {x['section'][:35]} · {x['score']}" for x in p["passages"]) or "—"
            lines.append(f"| {p['cite_id']} | {p['fulltext_status']} | {picked} |")
        snippets = []
        for p in r["papers"]:
            for x in p["passages"]:
                snippets.append(f"- **{p['cite_id']} · {x['intent']} · {x['section'][:40] or 'Body'}:** "
                                f"\"{x['text'][:160]}…\"")
        if snippets:
            lines += ["", "**Passages picked (first 160 characters):**"] + snippets
        return Message(text="\n".join(lines))