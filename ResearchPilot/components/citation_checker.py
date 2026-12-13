import re

from lfx.custom.custom_component.component import Component
from lfx.io import MessageTextInput, Output
from lfx.schema.message import Message

# Accepted citation IDs: P1, P2, … (multi-source search) and arXiv IDs (2411.18583, hep-th/9901001, optional v2)
ARXIV_ID = re.compile(r"^(P\d{1,3}|(\d{4}\.\d{4,5}|[a-z\-]+(\.[A-Z]{2})?/\d{7})(v\d+)?)$")
BRACKETS = re.compile(r"\[([^\[\]\n]+)\]")
SOURCE_LINE = re.compile(r"^\[([^\]]+)\]", re.MULTILINE)
REFERENCES_HEADING = re.compile(r"^#{1,6}\s*References\b.*$", re.MULTILINE | re.IGNORECASE)


def _base(cid: str) -> str:
    cid = cid.strip()
    return cid if re.fullmatch(r"P\d{1,3}", cid) else re.sub(r"v\d+$", "", cid)


class CitationCheckerRP(Component):
    display_name = "Citation Checker (ResearchPilot)"
    description = (
        "Normalises citation brackets, checks every cited paper ID (P1, P2… or arXiv IDs) against the retrieved papers, "
        "flags invented IDs, and appends a verification summary."
    )
    icon = "shield-check"
    name = "CitationCheckerRP"

    inputs = [
        MessageTextInput(name="report", display_name="Report", info="Connect the report writer's Model Response."),
        MessageTextInput(name="papers", display_name="Papers (for LLM)", info="Connect arXiv Search → Papers (for LLM)."),
    ]

    outputs = [
        Output(name="checked_report", display_name="Checked Report", method="checked_report", group_outputs=True),
        Output(name="summary", display_name="Check Summary", method="summary_only", group_outputs=True),
    ]

    # ---------- core ----------
    def _run(self) -> dict:
        cached = getattr(self, "_result", None)
        if cached is not None:
            return cached

        report = str(self.report or "")
        papers_text = str(self.papers or "")

        # 0. Remove invisible characters (zero-width spaces etc.) that can hide citations from the checker
        report = re.sub(r"[\u200b-\u200f\u2060-\u2064\ufeff\u00ad]", "", report)
        papers_text = re.sub(r"[\u200b-\u200f\u2060-\u2064\ufeff\u00ad]", "", papers_text)

        # 1. Normalise bracket styles the model likes to use
        for left, right in (("【", "】"), ("〖", "〗"), ("［", "］")):
            report = report.replace(left, " [").replace(right, "]")
        report = re.sub(r"\]\s*\[", "] [", report)  # tidy back-to-back citations
        report = re.sub(r"[ \t]{2,}\[", " [", report)  # no double spaces before a citation

        # 2. The allowed IDs = papers that were actually retrieved
        allowed = {_base(m) for m in SOURCE_LINE.findall(papers_text) if ARXIV_ID.match(m.strip())}  # ignore "[Full text · …]"

        # 3. Split body vs References so coverage counts only real use in the text
        ref_match = REFERENCES_HEADING.search(report)
        body = report[: ref_match.start()] if ref_match else report

        def expand(inner: str) -> str:
            # "P5-P8" / "P5–8" → "P5, P6, P7, P8" so ranges can't hide an invalid ID
            def rng(m):
                a, b = int(m.group(1)), int(m.group(2))
                return ", ".join(f"P{i}" for i in range(a, b + 1)) if 0 < b - a < 30 else m.group(0)
            return re.sub(r"P(\d{1,3})\s*[-\u2010-\u2015]\s*P?(\d{1,3})", rng, inner)

        def find_ids(text: str) -> list[str]:
            found = []
            for inner in BRACKETS.findall(text):
                for token in re.split(r"[,;]\s*", expand(inner)):
                    token = token.strip()
                    if ARXIV_ID.match(token):
                        found.append(_base(token))
            return found

        all_ids = find_ids(report)
        body_ids = find_ids(body)
        invalid = sorted({i for i in all_ids if i not in allowed})
        cited_in_body = sorted({i for i in body_ids if i in allowed})
        uncited = sorted(allowed - set(cited_in_body))

        # 4. Mark invented IDs visibly inside the report
        def mark(match: re.Match) -> str:
            inner = match.group(1)
            tokens = [t.strip() for t in re.split(r"[,;]\s*", expand(inner))]
            if any(ARXIV_ID.match(t) and _base(t) not in allowed for t in tokens):
                return f"[{inner} ⚠️ NOT IN SOURCES]"
            return match.group(0)

        report = BRACKETS.sub(mark, report)

        # 5. Bullet points in the body with no citation at all
        uncited_bullets = []
        for line in body.splitlines():
            s = line.strip()
            if re.match(r"^([-*•]|\d+\.)\s+", s) and not find_ids(s):
                s = re.sub(r"^([-*•]|\d+\.)\s+", "", s)
                uncited_bullets.append(s[:90] + ("…" if len(s) > 90 else ""))

        # 6. Prose paragraphs (not headings, bullets or table rows) with no citation
        uncited_prose = []
        for line in body.splitlines():
            s = line.strip()
            if (not s or s.startswith(("#", "|", "---")) or re.match(r"^([-*•]|\d+\.)\s+", s)
                    or len(s) < 40):
                continue
            for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", s):
                if len(sentence) >= 40 and not find_ids(sentence):
                    uncited_prose.append(sentence[:90] + ("…" if len(sentence) > 90 else ""))

        status = "✅ PASS" if not invalid else "❌ FAIL – invented citation(s) found"
        lines = [
            "### Citation check",
            f"**Status:** {status}",
            f"- Papers retrieved: {len(allowed)}",
            f"- Citations in report: {len(all_ids)} (unique: {len(set(all_ids))})",
            f"- Invalid / invented IDs: {len(invalid)}" + (f" → {', '.join(invalid)}" if invalid else ""),
            f"- Papers cited in the body: {len(cited_in_body)} of {len(allowed)}",
        ]
        if uncited:
            lines.append(f"- Retrieved but not cited in the body: {', '.join(uncited)}")
        if uncited_bullets:
            lines.append(f"- Bullet points with no citation: {len(uncited_bullets)}")
            lines += [f"  - {b}" for b in uncited_bullets]
        if uncited_prose:
            lines.append(f"- Sentences with no citation: {len(uncited_prose)}")
            lines += [f"  - {x}" for x in uncited_prose]
        if not allowed:
            lines.append("- ⚠️ No source papers received. Is 'Papers (for LLM)' connected?")

        summary = "\n".join(lines)
        self.status = f"{status} · {len(invalid)} invalid · {len(cited_in_body)}/{len(allowed)} papers cited"
        result = {"report": report, "summary": summary}
        self._result = result
        return result

    # ---------- outputs ----------
    def checked_report(self) -> Message:
        r = self._run()
        return Message(text=f"{r['report'].rstrip()}\n\n---\n\n{r['summary']}")

    def summary_only(self) -> Message:
        return Message(text=self._run()["summary"])