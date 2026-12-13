import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from lfx.custom.custom_component.component import Component
from lfx.io import BoolInput, IntInput, MessageTextInput, Output, SecretStrInput
from lfx.schema import DataFrame
from lfx.schema.message import Message

ATOM = {"a": "http://www.w3.org/2005/Atom"}
UA = {"User-Agent": "ResearchPilot/0.2 (student research project)"}


def _clean(s) -> str:
    return " ".join(str(s or "").split())


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


def _get_json(url: str, headers: dict | None = None, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers={**UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


class MultiSourceSearchRP(Component):
    display_name = "Multi-Source Search (ResearchPilot)"
    description = "Searches arXiv, Semantic Scholar and OpenAlex, merges duplicates, and labels papers P1, P2, … for citation."
    icon = "library"
    name = "MultiSourceSearchRP"

    inputs = [
        MessageTextInput(name="keywords", display_name="Keywords", info="Comma-separated, e.g.: explainable AI, medical imaging"),
        IntInput(name="per_source", display_name="Results per source", value=6),
        IntInput(name="max_total", display_name="Max papers after merging", value=8,
                 info="Caps what is sent to the LLM. Keep it around 8 for Groq's free token limits."),
        BoolInput(name="use_arxiv", display_name="Use arXiv", value=True),
        BoolInput(name="use_s2", display_name="Use Semantic Scholar", value=True),
        BoolInput(name="use_openalex", display_name="Use OpenAlex", value=True),
        SecretStrInput(name="openalex_key", display_name="OpenAlex API Key", required=False),
        SecretStrInput(name="s2_key", display_name="Semantic Scholar API Key (optional)", required=False),
        BoolInput(name="require_abstract", display_name="Only papers with abstracts", value=True,
                  info="Papers without an abstract can't support cited claims."),
    ]

    outputs = [
        Output(name="papers_text", display_name="Papers (text)", method="papers_text", group_outputs=True),
        Output(name="papers_table", display_name="Papers (table)", method="papers_table", group_outputs=True),
        Output(name="papers_context", display_name="Papers (for LLM)", method="papers_context", group_outputs=True),
    ]

    # ------------------------------------------------------------------ helpers
    def _terms(self) -> list[str]:
        raw = str(self.keywords or "")
        terms = [t.strip().strip('"') for t in raw.replace("\n", ",").split(",") if t.strip()]
        if not terms:
            raise ValueError("No keywords given. Example: explainable AI, medical imaging")
        return terms

    def _record(self, **kw) -> dict:
        base = {"source": "", "title": "", "authors": "", "year": "", "venue": "", "url": "",
                "pdf_url": "", "doi": "", "arxiv_id": "", "citations": None, "abstract": "", "rank": 99}
        base.update(kw)
        return base

    # ------------------------------------------------------------------ sources
    def _search_arxiv(self, terms: list[str], n: int) -> list[dict]:
        query = " AND ".join(f'all:"{t}"' if " " in t else f"all:{t}" for t in terms)
        params = urllib.parse.urlencode({"search_query": query, "start": 0, "max_results": n,
                                         "sortBy": "relevance", "sortOrder": "descending"})
        req = urllib.request.Request(f"https://export.arxiv.org/api/query?{params}", headers=UA)
        with urllib.request.urlopen(req, timeout=30) as resp:
            root = ET.fromstring(resp.read())
        out = []
        for i, e in enumerate(root.findall("a:entry", ATOM)):
            title = _clean(e.findtext("a:title", namespaces=ATOM))
            if title == "Error":
                raise ValueError(_clean(e.findtext("a:summary", namespaces=ATOM)))
            url = (e.findtext("a:id", namespaces=ATOM) or "").replace("http://", "https://")
            pdf = next((l.get("href", "") for l in e.findall("a:link", ATOM) if l.get("title") == "pdf"), "")
            doi = _clean(e.findtext("{http://arxiv.org/schemas/atom}doi"))
            out.append(self._record(
                source="arXiv", title=title, rank=i,
                authors=", ".join(_clean(a.findtext("a:name", namespaces=ATOM)) for a in e.findall("a:author", ATOM)),
                year=(e.findtext("a:published", namespaces=ATOM) or "")[:4], venue="arXiv preprint",
                url=url, pdf_url=pdf.replace("http://", "https://"), doi=doi.lower(),
                arxiv_id=re.sub(r"v\d+$", "", url.rsplit("/abs/", 1)[-1]),
                abstract=_clean(e.findtext("a:summary", namespaces=ATOM)),
            ))
        return out

    def _search_s2(self, terms: list[str], n: int) -> list[dict]:
        params = urllib.parse.urlencode({
            "query": " ".join(terms), "limit": n,
            "fields": "title,abstract,authors,year,venue,externalIds,url,citationCount,openAccessPdf",
        })
        headers = {"x-api-key": str(self.s2_key)} if str(self.s2_key or "").strip() else {}
        url = f"https://api.semanticscholar.org/graph/v1/paper/search?{params}"
        try:
            data = _get_json(url, headers)
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            time.sleep(3)  # shared public pool is often busy; one polite retry
            data = _get_json(url, headers)
        out = []
        for i, p in enumerate(data.get("data") or []):
            ext = p.get("externalIds") or {}
            out.append(self._record(
                source="Semantic Scholar", title=_clean(p.get("title")), rank=i,
                authors=", ".join(_clean(a.get("name")) for a in (p.get("authors") or [])),
                year=str(p.get("year") or ""), venue=_clean(p.get("venue")), url=p.get("url") or "",
                pdf_url=((p.get("openAccessPdf") or {}).get("url") or ""),
                doi=(ext.get("DOI") or "").lower(), arxiv_id=ext.get("ArXiv") or "",
                citations=p.get("citationCount"), abstract=_clean(p.get("abstract")),
            ))
        return out

    def _search_openalex(self, terms: list[str], n: int) -> list[dict]:
        params = {
            "search": " ".join(terms), "per_page": n,
            "select": "id,doi,title,publication_year,authorships,abstract_inverted_index,cited_by_count,primary_location",
        }
        if str(self.openalex_key or "").strip():
            params["api_key"] = str(self.openalex_key).strip()
        if self.require_abstract:
            params["filter"] = "has_abstract:true"
        data = _get_json(f"https://api.openalex.org/works?{urllib.parse.urlencode(params)}")
        out = []
        for i, w in enumerate(data.get("results") or []):
            inv = w.get("abstract_inverted_index") or {}
            words = sorted((pos, word) for word, positions in inv.items() for pos in positions)
            doi = (w.get("doi") or "").replace("https://doi.org/", "").lower()
            arxiv_id = doi.split("arxiv.", 1)[1] if doi.startswith("10.48550/arxiv.") else ""
            loc = w.get("primary_location") or {}
            out.append(self._record(
                source="OpenAlex", title=_clean(w.get("title")), rank=i,
                authors=", ".join(_clean((a.get("author") or {}).get("display_name")) for a in (w.get("authorships") or [])),
                year=str(w.get("publication_year") or ""),
                venue=_clean((loc.get("source") or {}).get("display_name")),
                url=f"https://doi.org/{doi}" if doi else (w.get("id") or ""),
                pdf_url=loc.get("pdf_url") or "", doi=doi, arxiv_id=arxiv_id,
                citations=w.get("cited_by_count"), abstract=" ".join(word for _, word in words),
            ))
        return out

    # ------------------------------------------------------------------ merge
    @staticmethod
    def _keys(r: dict) -> list[str]:
        keys = []
        if r["doi"]:
            keys.append("doi:" + r["doi"])
        if r["arxiv_id"]:
            keys.append("arxiv:" + re.sub(r"v\d+$", "", r["arxiv_id"]))
        if r["title"]:
            keys.append("title:" + _norm_title(r["title"]))
        return keys

    def _merge(self, records: list[dict]) -> list[dict]:
        merged: list[dict] = []
        index: dict[str, int] = {}
        for r in records:
            hit = next((index[k] for k in self._keys(r) if k in index), None)
            if hit is None:
                r = {**r, "sources": [r["source"]], "best_rank": r["rank"]}
                merged.append(r)
                hit = len(merged) - 1
            else:
                m = merged[hit]
                if r["source"] not in m["sources"]:
                    m["sources"].append(r["source"])
                m["best_rank"] = min(m["best_rank"], r["rank"])
                for f in ("authors", "year", "venue", "pdf_url", "doi", "arxiv_id"):
                    if not m[f] and r[f]:
                        m[f] = r[f]
                if len(r["abstract"]) > len(m["abstract"]):
                    m["abstract"] = r["abstract"]
                if r["citations"] is not None:
                    m["citations"] = max(m["citations"] or 0, r["citations"])
                # Prefer a published venue over "arXiv preprint"
                if m["venue"] == "arXiv preprint" and r["venue"]:
                    m["venue"] = r["venue"]
            for k in self._keys(merged[hit]):
                index[k] = hit
        return merged

    # ------------------------------------------------------------------ main
    def _fetch(self) -> list[dict]:
        cached = getattr(self, "_papers_cache", None)
        if cached is not None:
            return cached

        terms = self._terms()
        n = max(1, int(self.per_source or 6))
        plan = [("arXiv", self.use_arxiv, self._search_arxiv),
                ("Semantic Scholar", self.use_s2, self._search_s2),
                ("OpenAlex", self.use_openalex, self._search_openalex)]

        records, counts, problems = [], {}, []
        for label, enabled, fn in plan:
            if not enabled:
                continue
            try:
                got = fn(terms, n)
                counts[label] = len(got)
                records += got
            except urllib.error.HTTPError as e:
                hint = {429: "rate limited, try again in a minute",
                        401: "API key missing or wrong", 403: "API key missing or wrong"}.get(e.code, "")
                problems.append(f"{label}: HTTP {e.code} {hint}".strip())
            except Exception as e:  # one source failing must not stop the others
                problems.append(f"{label}: {e}")

        papers = self._merge(records)
        if self.require_abstract:
            papers = [p for p in papers if len(p["abstract"]) > 50]
        # Found by more sources first, then by best search rank
        papers.sort(key=lambda p: (-len(p["sources"]), p["best_rank"]))
        papers = papers[: max(1, int(self.max_total or 8))]
        for i, p in enumerate(papers, 1):
            p["cite_id"] = f"P{i}"

        if not papers and problems:
            raise ValueError("All sources failed: " + " | ".join(problems))

        self._problems = problems
        found = ", ".join(f"{k} {v}" for k, v in counts.items())
        self.status = f"{len(papers)} papers after merging ({found})" + (f" · ⚠️ {'; '.join(problems)}" if problems else "")
        self._papers_cache = papers
        return papers

    # ------------------------------------------------------------------ outputs
    def papers_table(self) -> DataFrame:
        cols = ["cite_id", "title", "authors", "year", "venue", "sources", "citations", "doi", "arxiv_id", "url", "pdf_url", "abstract"]
        return DataFrame([{c: (", ".join(p[c]) if c == "sources" else p.get(c)) for c in cols} for p in self._fetch()])

    def papers_text(self) -> Message:
        papers = self._fetch()
        blocks = []
        for p in papers:
            abstract = p["abstract"] if len(p["abstract"]) <= 350 else p["abstract"][:350].rsplit(" ", 1)[0] + "…"
            cites = f" · {p['citations']} citations" if p["citations"] is not None else ""
            pdf = f" · [PDF]({p['pdf_url']})" if p["pdf_url"] else ""
            blocks.append(
                f"### [{p['cite_id']}] {p['title']}\n"
                f"**Authors:** {p['authors'] or 'n/a'}  \n"
                f"**Year:** {p['year'] or 'n/a'} · **Venue:** {p['venue'] or 'n/a'}{cites}  \n"
                f"**Found in:** {', '.join(p['sources'])} · [Link]({p['url']}){pdf}\n\n{abstract}"
            )
        warn = "\n\n⚠️ " + "\n⚠️ ".join(self._problems) if getattr(self, "_problems", None) else ""
        return Message(text=("\n\n---\n\n".join(blocks) or "No papers found. Try fewer or broader keywords.") + warn)

    def papers_context(self) -> Message:
        papers = self._fetch()
        if not papers:
            return Message(text="NO PAPERS FOUND.")
        blocks = []
        for p in papers:
            blocks.append(
                f"[{p['cite_id']}] {p['title']}\n"
                f"Authors: {p['authors'] or 'n/a'}\n"
                f"Year: {p['year'] or 'n/a'} | Venue: {p['venue'] or 'n/a'}\n"
                f"URL: {p['url']}\n"
                f"Abstract: {p['abstract']}"
            )
        return Message(text="\n\n".join(blocks))
