import datetime
import math
import os
import re

from lfx.custom.custom_component.component import Component
from lfx.io import DataFrameInput, MessageTextInput, Output, StrInput
from lfx.schema.message import Message

SECTION_ORDER = ["abstract", "introduction", "methodology", "literature review", "comparative analysis",
                 "research gaps", "limitations of this review", "conclusion"]


def _num(pattern: str, text: str, group: int = 1):
    m = re.search(pattern, text or "", re.I)
    return int(m.group(group)) if m else None


def _val(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return str(v).strip()


class ReportAssemblerRP(Component):
    display_name = "Report Assembler (ResearchPilot)"
    description = ("Turns the writer's sections into a full research report: adds a Methodology and a "
                   "Limitations section generated from the run logs, exact References from paper metadata, "
                   "numbers the sections, and moves the citation check into an appendix. Optionally saves a .md file.")
    icon = "file-check"
    name = "ReportAssemblerRP"

    inputs = [
        MessageTextInput(name="topic", display_name="Topic", info="Connect Chat Input."),
        MessageTextInput(name="report", display_name="Checked Report", info="Connect Citation Checker → Checked Report."),
        DataFrameInput(name="papers", display_name="Selected Papers", info="Connect Research Agent → Selected Papers (table)."),
        MessageTextInput(name="plan", display_name="Research Plan", info="Connect Research Agent → Research Plan (for LLM)."),
        MessageTextInput(name="agent_log", display_name="Agent Log", info="Connect Research Agent → Agent Log."),
        MessageTextInput(name="retrieval_report", display_name="Retrieval Report", info="Connect Full-Text Retriever → Retrieval Report."),
        MessageTextInput(name="extraction_report", display_name="Extraction Report", info="Connect Paper Extractor → Extraction Report."),
        StrInput(name="save_folder", display_name="Save to folder (optional)", value="",
                 info=r"e.g. S:\researchpilot-claude\ResearchPilot\reports  — leave empty to not save a file."),
    ]

    outputs = [Output(name="final_report", display_name="Final Report", method="final_report", group_outputs=True)]

    # ------------------------------------------------------------------ generated sections
    def _methodology(self, papers: list[dict], log: str, retr: str, extr: str, plan: str, verify: str) -> str:
        scope = re.search(r"Scoping scan\**\s*\[(.*?)\]:\s*(\d+) papers", log)
        seen = _num(r"(\d+) unique papers seen", log)
        rounds = len(re.findall(r"\*\*Round \d+", log)) or None
        refined = re.findall(r"Refining (Q\d+) → new search: ([^\n]+)", log)
        year = _num(r"year filter (\d{4})\+", log)
        s2_limited = "Semantic Scholar HTTP 429" in log or "Semantic Scholar HTTP 403" in log
        ft = re.search(r"Full text found for \**(\d+) of (\d+)", retr)
        kept_items = _num(r"Verified items kept: (\d+)", extr)
        dropped = _num(r"dropped as ungrounded: (\d+)", extr)
        ft_items = _num(r"evidence came from full text: (\d+)", extr)
        extracted = re.search(r"Papers extracted: (\d+) of (\d+)", extr)
        sqs = re.findall(r"^(Q\d+): (.+?)\s+→\s+papers:", plan or "", re.M)
        n = len(papers)
        status = "passed" if "PASS" in verify else "flagged problems" if "FAIL" in verify else "was run"

        out = ["## Methodology",
               f"This review was produced by **ResearchPilot**, an automated literature-review agent, "
               f"on {datetime.date.today():%d %B %Y}."]
        para = "**Search strategy.** "
        if scope and int(scope.group(2)) > 0:
            para += (f"The topic was first scanned with a broad search (\"{scope.group(1)}\") that returned "
                     f"{scope.group(2)} papers. ")
        if sqs:
            para += f"From the titles found, the agent formulated {len(sqs)} sub-questions: " + \
                    "; ".join(f"**{q}** {t}" for q, t in sqs) + ". "
        para += "For each sub-question it searched arXiv, Semantic Scholar and OpenAlex"
        para += f", restricted to papers published from {year} onwards. " if year else ". "
        if rounds:
            para += f"Searching ran for {rounds} round{'s' if rounds > 1 else ''}"
            para += (": sub-questions with too little relevant evidence were searched again with new phrases ("
                     + "; ".join(f"{q}: {k.strip()}" for q, k in refined) + ")." if refined
                     else "; every sub-question had enough relevant evidence after the first round.")
        out.append(para)
        para = "**Screening and selection.** "
        if seen:
            para += f"{seen} unique papers were screened. "
        para += ("A language model rated each paper's relevance (0–10) to its best-matching sub-question; papers "
                 "below 5 were excluded. ")
        para += (f"{n} papers were selected, balanced across sub-questions, with at most one review article per "
                 f"sub-question.")
        out.append(para)
        if ft:
            out.append(f"**Full-text analysis.** Full text was retrieved for {ft.group(1)} of {ft.group(2)} papers "
                       f"(arXiv HTML or PDF, or an open-access PDF). For each, keyword search (BM25, weighted towards "
                       f"results and limitations sections) selected the most relevant passages; the remaining papers "
                       f"were analysed from their abstracts.")
        para = "**Evidence extraction and verification.** "
        if extracted:
            para += f"Structured evidence was extracted for {extracted.group(1)} of {extracted.group(2)} papers. "
        para += ("Every extracted result and stated gap had to include a verbatim quote from the paper, which was "
                 "checked automatically, together with every number in the claim. ")
        if kept_items is not None:
            para += f"{kept_items} items passed verification"
            para += f" ({ft_items} of them from full text)" if ft_items is not None else ""
            para += (f" and {dropped} {'was' if dropped == 1 else 'were'} discarded. " if dropped is not None else ". ")
        para += f"Finally, every citation in the report was checked against the selected papers; the check {status} (see Appendix)."
        out.append(para)
        if s2_limited:
            out.append("_Note: Semantic Scholar rate-limited some searches; arXiv and OpenAlex results were used for those._")
        return "\n\n".join(out)

    def _limitations(self, papers: list[dict], log: str, retr: str, extr: str) -> str:
        abstract_only = re.findall(r"\|\s*(P\d+)\s*\|\s*—\s*abstract only", retr)
        not_extracted = re.search(r"Not extracted[^:]*:\s*([P\d, ]+)", extr)
        items = [f"Coverage is limited to {len(papers)} papers selected from three databases (arXiv, Semantic "
                 f"Scholar, OpenAlex); relevant work outside these sources, or ranked lower, may be missing."]
        if abstract_only:
            items.append(f"{len(abstract_only)} paper(s) were analysed from the abstract only "
                         f"({', '.join(abstract_only)}), so their methods and limitations may be under-represented.")
        if not_extracted:
            items.append(f"Structured extraction failed for {not_extracted.group(1).strip()}; claims about these "
                         f"papers were not quote-verified.")
        items += [
            "Passages were selected by keyword search (BM25), which can miss relevant sections that use different wording.",
            "Screening, extraction and writing were performed by language models. Quotes, numbers and citations are "
            "verified automatically, but the interpretation and synthesis may still contain errors; statements "
            "labelled \"Inferred\" are the system's own synthesis, not claims made by the cited papers.",
            "Numbers reported by different papers are not directly comparable unless they use the same metric and setup.",
            "Search results change over time, so repeating this review can select different papers.",
        ]
        return "## Limitations of This Review\n" + "\n".join(f"- {x}" for x in items)

    @staticmethod
    def _references(papers: list[dict]) -> str:
        lines = ["## References"]
        for p in sorted(papers, key=lambda x: int(re.sub(r"\D", "", _val(x.get("cite_id"))) or 0)):
            authors = [a.strip() for a in _val(p.get("authors")).split(",") if a.strip()]
            who = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "") if authors else "Unknown authors"
            year = _val(p.get("year")).split(".")[0] or "n.d."
            venue = _val(p.get("venue"))
            doi = _val(p.get("doi"))
            link = f"https://doi.org/{doi}" if doi and not doi.startswith("http") else (doi or _val(p.get("url")))
            lines.append(f"[{_val(p.get('cite_id'))}] {who} ({year}). *{_val(p.get('title'))}*."
                         + (f" {venue}." if venue else "") + (f" {link}" if link else ""))
        return "\n\n".join(lines)

    # ------------------------------------------------------------------ assembly
    @staticmethod
    def _split(body: str) -> list[tuple[str, str]]:
        """Split markdown into (heading, text) blocks on '## ' headings."""
        parts, cur, buf = [], "", []
        for line in body.splitlines():
            if re.match(r"^##\s+(?!#)", line):
                if cur or "".join(buf).strip():
                    parts.append((cur, "\n".join(buf).strip()))
                cur, buf = re.sub(r"^##\s+(\d+[\.\)]\s*)?", "", line).strip(), []
            else:
                buf.append(line)
        parts.append((cur, "\n".join(buf).strip()))
        return parts

    def final_report(self) -> Message:
        topic = _val(self.topic)
        raw = str(self.report or "")
        df = self.papers
        papers = df.to_dict("records") if df is not None and len(df) else []
        log, retr, extr, plan = (str(x or "") for x in (self.agent_log, self.retrieval_report, self.extraction_report, self.plan))

        # Separate the checker's summary from the writer's text
        cut = raw.find("### Citation check")
        body, verify = (raw[:cut], raw[cut:]) if cut >= 0 else (raw, "")
        body = re.sub(r"\n-{3,}\s*$", "", body.strip())

        # Drop any References/Methodology/Limitations the writer added anyway; the generated ones are exact
        blocks = [(h, t) for h, t in self._split(body)
                  if h.lower() not in ("references", "methodology", "limitations of this review")]
        generated = {"methodology": self._methodology(papers, log, retr, extr, plan, verify),
                     "limitations of this review": self._limitations(papers, log, retr, extr)}

        def rank(h: str) -> int:
            hl = h.lower()
            return next((i for i, k in enumerate(SECTION_ORDER) if k in hl), 50)

        sections = [(h, f"## {h}\n{t}".strip()) for h, t in blocks if h]
        sections += [(k.title() if k != "limitations of this review" else "Limitations of This Review", v)
                     for k, v in generated.items()]
        sections.sort(key=lambda x: rank(x[0]))

        # Number every section except Abstract
        out, n = [], 0
        for h, text in sections:
            if h.lower().startswith("abstract"):
                out.append(text)
                continue
            n += 1
            out.append(re.sub(r"^## (.+)$", lambda m: f"## {n}. {m.group(1)}", text, count=1, flags=re.M))

        n_sq = len(re.findall(r"^Q\d+:", plan, re.M))
        title = re.sub(r"^(research|investigate|review|study)\s+(the\s+)?", "", topic, flags=re.I).strip() or topic
        header = (f"# {title[:1].upper() + title[1:]}: A Literature Review\n\n"
                  f"*Generated by ResearchPilot on {datetime.date.today():%d %B %Y} · {len(papers)} papers"
                  + (f" · {n_sq} sub-questions" if n_sq else "") + "*")
        lead = blocks[0][1] if blocks and not blocks[0][0] else ""  # any text the writer put before the first heading
        report = "\n\n".join(x for x in [header, lead] + out + [self._references(papers)] if x)
        if verify:
            report += "\n\n## Appendix: Automated Verification\n" + verify.replace("### Citation check", "").strip()

        saved = ""
        folder = _val(self.save_folder)
        if folder:
            try:
                os.makedirs(folder, exist_ok=True)
                slug = re.sub(r"[^A-Za-z0-9]+", "_", title)[:50].strip("_") or "report"
                path = os.path.join(folder, f"ResearchPilot_{slug}_{datetime.datetime.now():%Y-%m-%d_%H%M}.md")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(report)
                saved = f" · saved to {path}"
            except OSError as e:
                saved = f" · ⚠️ could not save file ({e})"
        self.status = f"{n} numbered sections · {len(papers)} references{saved}"
        return Message(text=report)