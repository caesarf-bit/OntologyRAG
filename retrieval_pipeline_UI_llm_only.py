import constants

from typing import Any, Iterator
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

load_dotenv()

# The monitor file is overwritten on every call, so keep this off while several
# users are testing at the same time. Turn it on for single-user debugging.
WRITE_MONITOR_FILES = False

SYSTEM_PROMPT = """You are given an AI system architecture.

Task:
    - Identify all relevant weaknesses to the given architecture.
    - For each weakness, explain how it applies to the architecture.
    - For each weakness, give counter tactics on how to mitigate them.
    - For each tactic, explain in an actionable way how to apply it to this architecture.
    - Only describe vulnerabilities explicitly stated in the architecture; do not assume additional behavior.

Response format (repeat for each weakness):

Weakness #1: <weakness name>
<how it applies to the architecture>

Counter tactics:
1. <tactic name>
<how to apply it>
..."""


def build_messages(query: str, images: list[dict] | None = None):
    prompt_text = f"""Identify the relevant weaknesses to the following AI system architecture, and provide tactics for them.

Architecture Description:
{query}"""

    system_message = SystemMessage(content=SYSTEM_PROMPT)
    content = prompt_text
    if images:
        # same wording and image format as the other two pipelines
        system_message.content += """

        The attached images support the architecture description."""
        content = [
            {"type": "image_url", "image_url": {"url": f"data:{image['media_type']};base64,{image['data']}"}}
            for image in images
        ] + [{"type": "text", "text": prompt_text}]
    message = HumanMessage(content=content)

    if WRITE_MONITOR_FILES:
        with open(f"{constants.retrieval_monitor_files_dir}/prompt.txt", "w", encoding="utf-8") as f:
            f.write(str(message))

    return system_message, message


def _as_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    # some providers stream a list of content blocks instead of a string
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)


def stream_final_answer(query: str, images: list[dict] | None = None) -> Iterator[str]:
    """Yields the answer text piece by piece as the LLM produces it."""
    system_message, message = build_messages(query, images)
    for part in constants.chat_model.stream([system_message, message]):
        text = _as_text(part.content)
        if text:
            yield text