"""Run the ResearchPilot pipeline directly in Python, without a Langflow server.

It loads the SAME component files that Langflow uses (components/*.py) and calls them in the same
order as the "08 Full Report" flow:

    Research Agent -> Full-Text Retriever -> Paper Extractor -> report prompt -> Groq Chat (writer)
    -> Citation Checker -> Report Assembler

Langflow isn't running here, so a tiny stand-in for the `lfx` package is registered first.
It provides only what the components use: Component, the input/output declarations, DataFrame and Message.
"""
import importlib.util
import sys
import types
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
COMPONENTS = ROOT / "components"
PROMPT_FILE = ROOT / "prompts" / "report_prompt.txt"

# Same settings as the nodes in the Langflow flow
AGENT_MODEL = "openai/gpt-oss-20b"
EXTRACT_MODEL = "openai/gpt-oss-20b"
EXTRACT_MAX_TOKENS = 5000
EXTRACT_PAPERS_PER_CALL = 2
WRITER_MODEL = "openai/gpt-oss-120b"
WRITER_MAX_TOKENS = 8000
WRITER_TEMPERATURE = 0.2
WRITER_REASONING = "medium"


# ---------------------------------------------------------------- stand-in for Langflow's `lfx` package
def _install_lfx_standin() -> None:
    """Always used here, even if Langflow is installed: real Langflow components need a running Langflow."""

    class _Input:
        def __init__(self, name: str = "", value=None, **kwargs):
            self.name, self.value = name, value
            self.__dict__.update(kwargs)

    class Output:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class Message:
        def __init__(self, text: str = "", **kwargs):
            self.text = text
            self.__dict__.update(kwargs)

        def __str__(self) -> str:
            return str(self.text)

    class DataFrame(pd.DataFrame):
        pass

    class Component:
        inputs: list = []
        outputs: list = []

        def __init__(self, on_log=None, **values):
            for inp in self.inputs:
                setattr(self, inp.name, inp.value)
            for k, v in values.items():
                setattr(self, k, v)
            self.status = ""
            self.logs: list[str] = []
            self._on_log = on_log

        def log(self, message, *args, **kwargs):
            self.logs.append(str(message))
            if self._on_log:
                self._on_log(str(message))

    io = types.ModuleType("lfx.io")
    io.Output = Output
    for n in ("MessageTextInput", "SecretStrInput", "StrInput", "IntInput", "BoolInput", "FloatInput",
              "DataFrameInput", "DropdownInput", "MultilineInput", "HandleInput", "MessageInput", "DataInput"):
        setattr(io, n, type(n, (_Input,), {}))
    io.__getattr__ = lambda name: type(name, (_Input,), {})  # any other input type

    comp_mod = types.ModuleType("lfx.custom.custom_component.component")
    comp_mod.Component = Component
    schema = types.ModuleType("lfx.schema")
    schema.DataFrame = DataFrame
    msg_mod = types.ModuleType("lfx.schema.message")
    msg_mod.Message = Message

    for name in ("lfx", "lfx.custom", "lfx.custom.custom_component"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules.update({"lfx.io": io, "lfx.custom.custom_component.component": comp_mod,
                        "lfx.schema": schema, "lfx.schema.message": msg_mod})


_install_lfx_standin()


def _load(file: str, cls: str):
    spec = importlib.util.spec_from_file_location(f"rp_{file}", COMPONENTS / f"{file}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, cls)


ResearchAgent = _load("research_agent", "ResearchAgentRP")
FullTextRetriever = _load("fulltext_retriever", "FullTextRetrieverRP")
PaperExtractor = _load("paper_extractor", "PaperExtractorRP")
GroqChat = _load("groq_chat", "GroqChatRP")
CitationChecker = _load("citation_checker", "CitationCheckerRP")
ReportAssembler = _load("report_assembler", "ReportAssemblerRP")


def render_prompt(topic: str, plan: str, papers: str) -> str:
    """Fill {topic}, {plan} and {papers} like Langflow's Prompt Template (other braces are left alone)."""
    template = PROMPT_FILE.read_text(encoding="utf-8")
    for key, value in (("topic", topic), ("plan", plan), ("papers", papers)):
        template = template.replace("{" + key + "}", value)
    return template


def agent_step(log_lines: list[str]) -> int:
    """Which visible step the agent is on, judged from its own log (0 plan, 1 search, 2 rate)."""
    text = "\n".join(log_lines)
    if "Coverage" in text or "**Selection**" in text:
        return 2
    if "search [" in text or "**Round" in text:
        return 1
    return 0


def run_pipeline(topic: str, groq_key: str, options: dict, openalex_key: str = "", s2_key: str = "",
                 progress=None) -> dict:
    """Run the full review. `progress(step, note)` is called as work moves on (step 0-6, as in the app).

    Returns the same parts the app gets from Langflow: report, agent, retrieval, extraction.
    """
    say = progress or (lambda step, note="": None)

    say(0, "Planning the research questions")
    agent = ResearchAgent(topic=topic, api_key=groq_key, model=AGENT_MODEL, openalex_key=openalex_key,
                          s2_key=s2_key, **options)
    agent._log = []  # created again inside _run; set here so progress can read it from the start
    import threading
    done = threading.Event()

    def watch():
        while not done.wait(0.7):
            lines = list(getattr(agent, "_log", []) or [])
            if lines:
                say(agent_step(lines), lines[-1])

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        papers = agent.papers_table()
    finally:
        done.set()
    plan = agent.plan_text().text
    agent_log = agent.agent_log().text

    say(3, f"Reading {len(papers)} papers")
    retriever = FullTextRetriever(topic=topic, papers=papers)
    papers_ft = retriever.papers_fulltext()
    retrieval_report = retriever.retrieval_report().text

    say(4, "Extracting findings and checking every quote")
    extractor = PaperExtractor(papers=papers_ft, api_key=groq_key, model=EXTRACT_MODEL,
                               max_tokens=EXTRACT_MAX_TOKENS, batch_size=EXTRACT_PAPERS_PER_CALL,
                               on_log=lambda m: say(4, m))
    cards = extractor.cards().text
    extraction_report = extractor.extraction_report().text

    say(5, "Writing the review")
    writer = GroqChat(input_value=render_prompt(topic, plan, cards), api_key=groq_key, model=WRITER_MODEL,
                      temperature=WRITER_TEMPERATURE, max_tokens=WRITER_MAX_TOKENS,
                      reasoning_effort=WRITER_REASONING, on_log=lambda m: say(5, m))
    draft = writer.respond().text

    say(6, "Checking every citation")
    checked = CitationChecker(report=draft, papers=cards).checked_report().text
    final = ReportAssembler(topic=topic, report=checked, papers=papers, plan=plan, agent_log=agent_log,
                            retrieval_report=retrieval_report, extraction_report=extraction_report,
                            save_folder="").final_report().text

    return {"report": final, "agent": agent_log, "retrieval": retrieval_report,
            "extraction": extraction_report, "other": []}