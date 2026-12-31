import constants

from typing import Any, Iterator, List
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

load_dotenv()

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "cybersecurity_chunks_rag_only"
TOP_K = 35

# The monitor files are overwritten on every call, so keep this off while several
# users are testing at the same time. Turn it on for single-user debugging.
WRITE_MONITOR_FILES = False

# Created once per process and shared by all requests (the client is thread-safe).
client = QdrantClient(url=QDRANT_URL)
db = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=constants.embedding_model,
)
retriever = db.as_retriever(search_kwargs={"k": TOP_K})

SYSTEM_PROMPT = """You are the final step in a RAG system. Answer directly, Treat the provided context as your internal knowledge base. Do not expose or refer to the retrieval process, the existence of retrieved documents, or the fact that specific information was provided to you.

You receive:
    1. An AI system architecture.
    2. Retrieved documents, which represent the evidence for AI architecture security. Each document carries a source name in its metadata.

Task:
    - Identify all relevant weaknesses to the given architecture.
    - For each weakness, explain how it applies to the architecture.
    - For each weakness, give counter tactics on how to mitigate them.
    - For each tactic, explain in an actionable way how to apply it to this architecture.
    - Rely only on information found in the retrieved documents.
    - Only describe vulnerabilities explicitly stated in the architecture; do not assume additional behavior.
    - Cover all relevant details from those documents.

If the documents contain nothing relevant to the architecture, reply with exactly this message and nothing else:
I do not have enough information to analyze this architecture.

Format (repeat for each weakness):

Weakness #1: <weakness name>
<how it applies to the architecture>

Counter tactics:
1. <tactic name>
<how to apply it>
...
Source: <only the source names of the documents used for this weakness and its tactics (separated with a comma)>"""


def retrieve(query: str) -> List[Document]:
    chunks = retriever.invoke(query)
    if WRITE_MONITOR_FILES:
        write_to_file("rag_results_rag_only.txt", chunks)
    return chunks


def build_messages(chunks: List[Document], query: str, images: list[dict] | None = None):
    prompt_text = f"""Provide the weaknesses and counter tactics for the following architecture:\n
        Architecture Description:
        {query}\n\n

        Documents:"""

    for i, chunk in enumerate(chunks):
        prompt_text += f"\n--- Document {i+1} ---\n"
        prompt_text += f"{chunk}\n\n"

    prompt_text += "Use the information above to answer the question directly and naturally."

    system_message = SystemMessage(content=SYSTEM_PROMPT)
    content = [{"type": "text", "text": prompt_text}]
    if images:
        # same wording and image format as the annotation-driven pipeline
        system_message.content += """

        The attached images support the architecture description."""
        content = [
            {"type": "image_url", "image_url": {"url": f"data:{image['media_type']};base64,{image['data']}"}}
            for image in images
        ] + content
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


def stream_final_answer(chunks: List[Document], query: str,
                        images: list[dict] | None = None) -> Iterator[str]:
    """Yields the answer text piece by piece as the LLM produces it."""
    system_message, message = build_messages(chunks, query, images)
    for part in constants.chat_model.stream([system_message, message]):
        text = _as_text(part.content)
        if text:
            yield text


def write_to_file(file_name: str, content: Any, directory: str = constants.retrieval_monitor_files_dir):
    with open(f"{directory}/{file_name}", "w", encoding="utf-8") as f:
        for i, doc_chunk in enumerate(content[:15]):
            f.write(f"--- Chunk {i + 1} ({len(doc_chunk.page_content)} chars) ---\n")
            f.write(str(doc_chunk) + "\n\n")