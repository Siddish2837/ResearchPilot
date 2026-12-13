import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from lfx.custom.custom_component.component import Component
from lfx.io import DropdownInput, IntInput, MessageTextInput, Output
from lfx.schema import DataFrame
from lfx.schema.message import Message

ATOM = {"a": "http://www.w3.org/2005/Atom"}
ARXIV_URL = "https://export.arxiv.org/api/query"


class ArxivSearchRP(Component):
    display_name = "arXiv Search (ResearchPilot)"
    description = "Searches arXiv and returns clean paper records (title, authors, date, links, abstract)."
    icon = "book-open"
    name = "ArxivSearchRP"

    inputs = [
        MessageTextInput(
            name="keywords",
            display_name="Keywords",
            info="Comma-separated, e.g.: retrieval augmented generation, evaluation",
        ),
        IntInput(name="max_results", display_name="Max results", value=10),
        DropdownInput(
            name="sort_by",
            display_name="Sort by",
            options=["relevance", "submittedDate"],
            value="relevance",
        ),
    ]

    outputs = [
        Output(name="papers_text", display_name="Papers (text)", method="papers_text", group_outputs=True),
        Output(name="papers_table", display_name="Papers (table)", method="papers_table", group_outputs=True),
        Output(name="papers_context", display_name="Papers (for LLM)", method="papers_context", group_outputs=True),
    ]

    # ---------- helpers ----------
    def _build_query(self) -> str:
        raw = str(self.keywords or "")
        terms = [t.strip().strip('"') for t in raw.replace("\n", ",").split(",") if t.strip()]
        if not terms:
            raise ValueError("No keywords given. Example: retrieval augmented generation, evaluation")
        # Multi-word terms become exact phrases; all terms must match (AND).
        return " AND ".join(f'all:"{t}"' if " " in t else f"all:{t}" for t in terms)

    def _fetch(self) -> list[dict]:
        cached = getattr(self, "_papers_cache", None)
        if cached is not None:
            return cached

        query = self._build_query()
        params = urllib.parse.urlencode({
            "search_query": query,
            "start": 0,
            "max_results": int(self.max_results or 10),
            "sortBy": self.sort_by or "relevance",
            "sortOrder": "descending",
        })
        req = urllib.request.Request(
            f"{ARXIV_URL}?{params}",
            headers={"User-Agent": "ResearchPilot/0.1 (student project)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                root = ET.fromstring(resp.read())
        except urllib.error.URLError as e:
            raise ValueError(f"Could not reach arXiv: {e}") from e

        def clean(s):
            return " ".join((s or "").split())

        papers = []
        for entry in root.findall("a:entry", ATOM):
            title = clean(entry.findtext("a:title", namespaces=ATOM))
            if title == "Error":  # arXiv reports bad queries as an 'Error' entry
                raise ValueError(f"arXiv rejected the query: {clean(entry.findtext('a:summary', namespaces=ATOM))}")
            abs_url = (entry.findtext("a:id", namespaces=ATOM) or "").replace("http://", "https://")
            pdf_url = ""
            for link in entry.findall("a:link", ATOM):
                if link.get("title") == "pdf":
                    pdf_url = link.get("href", "").replace("http://", "https://")
            full_id = abs_url.rsplit("/abs/", 1)[-1]
            papers.append({
                "arxiv_id": full_id,
                "cite_id": re.sub(r"v\d+$", "", full_id),
                "title": title,
                "authors": ", ".join(clean(a.findtext("a:name", namespaces=ATOM)) for a in entry.findall("a:author", ATOM)),
                "published": (entry.findtext("a:published", namespaces=ATOM) or "")[:10],
                "url": abs_url,
                "pdf_url": pdf_url,
                "abstract": clean(entry.findtext("a:summary", namespaces=ATOM)),
            })

        self._papers_cache = papers
        self.status = f"{len(papers)} papers for: {query}"
        return papers

    # ---------- outputs ----------
    def papers_table(self) -> DataFrame:
        return DataFrame(self._fetch())

    def papers_text(self) -> Message:
        papers = self._fetch()
        if not papers:
            return Message(text="No papers found. Try fewer or broader keywords.")
        blocks = []
        for i, p in enumerate(papers, 1):
            abstract = p["abstract"] if len(p["abstract"]) <= 400 else p["abstract"][:400].rsplit(" ", 1)[0] + "…"
            blocks.append(
                f"### {i}. {p['title']}\n"
                f"**Authors:** {p['authors']}  \n"
                f"**Published:** {p['published']} · [arXiv:{p['arxiv_id']}]({p['url']}) · [PDF]({p['pdf_url']})\n\n"
                f"{abstract}"
            )
        return Message(text="\n\n---\n\n".join(blocks))

    def papers_context(self) -> Message:
        """Full abstracts in a compact format for an LLM. Each paper is labelled with its citation ID."""
        papers = self._fetch()
        if not papers:
            return Message(text="NO PAPERS FOUND.")
        blocks = []
        for p in papers:
            blocks.append(
                f"[{p['cite_id']}] {p['title']}\n"
                f"Authors: {p['authors']}\n"
                f"Year: {p['published'][:4]}\n"
                f"URL: {p['url']}\n"
                f"Abstract: {p['abstract']}"
            )
        return Message(text="\n\n".join(blocks))
