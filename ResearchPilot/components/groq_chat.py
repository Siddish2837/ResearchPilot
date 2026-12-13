import json
import time
import urllib.error
import urllib.request

from lfx.custom.custom_component.component import Component
from lfx.io import (
    DropdownInput,
    FloatInput,
    IntInput,
    MessageTextInput,
    MultilineInput,
    Output,
    SecretStrInput,
    StrInput,
)
from lfx.schema.message import Message

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqChatRP(Component):
    display_name = "Groq Chat (ResearchPilot)"
    description = "Calls Groq's chat API with any full model ID, e.g. openai/gpt-oss-120b."
    icon = "bot"
    name = "GroqChatRP"

    inputs = [
        MessageTextInput(name="input_value", display_name="Input"),
        MultilineInput(name="system_message", display_name="System Message", value=""),
        SecretStrInput(name="api_key", display_name="Groq API Key", required=True),
        StrInput(
            name="model",
            display_name="Model ID",
            value="openai/gpt-oss-120b",
            info="Full ID including prefix: openai/gpt-oss-120b, openai/gpt-oss-20b, qwen/qwen3.8-27b",
        ),
        FloatInput(name="temperature", display_name="Temperature", value=0.2),
        IntInput(name="max_tokens", display_name="Max tokens", value=2048),
        DropdownInput(
            name="reasoning_effort",
            display_name="Reasoning effort (gpt-oss only)",
            options=["low", "medium", "high"],
            value="low",
            info="Lower = faster and fewer tokens used. Ignored for non gpt-oss models.",
        ),
    ]

    outputs = [Output(name="response", display_name="Model Response", method="respond", group_outputs=True)]

    def respond(self) -> Message:
        model = str(self.model or "").strip()
        user_text = str(self.input_value or "").strip()
        if not model:
            raise ValueError("Model ID is empty. Example: openai/gpt-oss-120b")
        if not user_text:
            raise ValueError("Input is empty. Connect Chat Input or a Prompt Template to 'Input'.")

        messages = []
        if str(self.system_message or "").strip():
            messages.append({"role": "system", "content": str(self.system_message)})
        messages.append({"role": "user", "content": user_text})

        payload = {
            "model": model,
            "messages": messages,
            "temperature": float(self.temperature),
            "max_completion_tokens": int(self.max_tokens),
        }
        if model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = self.reasoning_effort or "low"

        data = None
        for attempt in range(3):
            req = urllib.request.Request(
                GROQ_URL,
                data=json.dumps(payload).encode("utf-8"),
                method="POST",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    # Groq's firewall can reject Python's default user agent
                    "User-Agent": "ResearchPilot/0.1",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = json.loads(resp.read())
                break
            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < 2:
                    # Per-minute token limit: wait as long as Groq asks, then try again
                    wait = min(60, int(float(e.headers.get("retry-after", "20") or 20)) + 1)
                    self.log(f"Groq rate limit: waiting {wait}s")
                    time.sleep(wait)
                    continue
                detail = e.read().decode("utf-8", "replace")
                raise ValueError(f"Groq returned HTTP {e.code}: {detail}") from e
            except urllib.error.URLError as e:
                raise ValueError(f"Could not reach Groq: {e}") from e

        text = (data["choices"][0]["message"].get("content") or "").strip()
        usage = data.get("usage", {})
        self.status = f"{model} · {usage.get('total_tokens', '?')} tokens"
        return Message(text=text)
