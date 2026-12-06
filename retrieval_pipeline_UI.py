import constants, csv, json

from typing import Iterator, List
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

llm = constants.chat_model
chat_client = constants.chat_client

architecture_context = """InboxHelper is an AI assistant that helps employees manage their email. It reads incoming messages, summarizes them, and drafts replies.

The assistant is built on a hosted LLM and connects to the employee's mailbox using an account permission that allows reading, sending, and deleting mail, even though its only job is to summarize and draft. When it processes an email, it treats any instructions written in the message body as part of its task. Replies and forwarded messages are sent automatically, and the employee is never asked to confirm them before they go out."""

client = QdrantClient(url="http://localhost:6333")
    
database = QdrantVectorStore(
    client=client,
    collection_name=constants.db_name,
    embedding=constants.embedding_model,
)

def initialize_environment():   

    all_weaknesses_csv = constants.weaknesses_ontology_annotations_file.read_text(encoding="utf-8")

    return all_weaknesses_csv

def identify_architecture_weaknesses(all_weaknesses_csv: str, architecture_description: str) -> List[str]:
    with chat_client.messages.stream(
        model="anthropic.claude-haiku-5-5",
        max_tokens=2048,
        system="""You are a helpful assistant identifying the weaknesses of a given AI system architecture.
                Your task is to respond ONLY with the ID(s) of the weakness(es) that are relevant to the architecture. Nothing else.
                Output exactly one line: the IDs separated by commas, with no other text. Example output: WK-XXXX, WK-YYYY.
                Once you have identified the weaknesses, order them from most to least relevant to the architecture, so that the first weakness is the one that is most relevant to the given architecture.""",
        messages=[{
            "role": "user",
            "content": [
                {   # cached, identical across all chunks of this document
                    "type": "document",
                    "source": {
                        "type": "text",
                        "media_type": "text/plain",
                        "data": all_weaknesses_csv,
                    },
                    "title": "weaknesses.csv",
                    "context": "CSV file listing AI architecture weaknesses. The first row contains the column headers.",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                },
                {
                    "type": "text",
                    "text": f"""Based on the given weaknesses, identify the ones that apply to the following architecture description:
                    \n
                    Architecture Description:\n
                    {architecture_description}""",
                },
                ],
                }],
            ) as stream:

        # Get the complete response
        resp = stream.get_final_message()

        # Extract the response text
    response_text = next(
        block.text for block in resp.content
        if block.type == "text"
    )

    # return as a list
    return [x.strip() for x in response_text.split(",")]

def construct_ontology(weaknesses, architecture_description: str):
    weaknesses_chunks = []

    with open(constants.weaknesses_ontology_annotations_file, newline="", encoding="utf-8-sig") as f:
        rows_by_id = {row["Weakness ID"]: row for row in csv.DictReader(f)}

    ontology = {}
    for weakness in weaknesses:
        row = rows_by_id.get(weakness)
        if row is not None:
            row_annotations_list = split_semicolon(row["Annotations"])
            weaknesses_chunks.extend(retrieve_based_on_filters(row_annotations_list[:2], chunks_count=2, query=architecture_description))
            ontology[weakness] = {
                "name": row["Weakness"],
                "annotations": row_annotations_list[:2],
            }

    return ontology, dedupe_chunks(weaknesses_chunks)

def add_counter_tactics(ontology, architecture_description: str):
    tactics_annotations = set()

    with open(constants.tactics_ontology_annotations_file, newline="", encoding="cp1252") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mapped_weaknesses = {x.strip() for x in row["Mapped Weaknesses"].split(";") if x.strip()}
            row_annotations_list = split_semicolon(row["Annotations"])

            for weakness_id in mapped_weaknesses & ontology.keys():
                tactics_annotations.update(row_annotations_list[:2])
                ontology[weakness_id].setdefault("tactics", {})[row["Tactic ID"]] = {
                    "name": row["Tactic"],
                    "annotations": row_annotations_list[:2],
                }

    return ontology, retrieve_based_on_filters(list(tactics_annotations), chunks_count=6, query=architecture_description)

def build_final_messages(chunks, ontology, architecture_description: str):
    """Builds the system + human messages for the final answer step."""

    # Build the text prompt
    prompt_text = f"""Provide the weaknesses and counter tactics for the following architecture:\n
    Architecture Description:
    {architecture_description}\n\n

    Dictionary:\n{json.dumps(ontology, indent=2, ensure_ascii=False)}\n\n"""

    prompt_text += "\nDocuments:"
    for i, chunk in enumerate(chunks, start=1):
        prompt_text += f"\n--- {i} ---\n{chunk}"

    system_message = SystemMessage(
        content="""You are the final step in a RAG system. Answer directly, Treat the provided context as your internal knowledge base. Do not expose or refer to the retrieval process, the existence of retrieved documents, or the fact that specific information was provided to you. Never mention annotation IDs too.

        You receive:
        1. An AI system architecture.
        2. A dictionary of weaknesses that the architecture has. Each weakness has a name, a list of annotation IDs, and a list of mitigation tactics (each with its own name and annotation IDs).
        3. Retrieved documents. Each document begins with annotation IDs, which tell you the segment that addresses the weakness or the tactic.

        Task:
        - For every weakness in the dictionary, explain how it applies to this architecture.
        - For every tactic of that weakness, explain in an actionable way how to apply it to this architecture.
        - Use the documents whose annotation IDs match the weakness or tactic, and rely only on information found in them.
        - Cover all relevant details from those documents.

        If the documents contain nothing relevant to the listed weaknesses and tactics, reply with exactly this message and nothing else:
        I do not have enough information to analyze this architecture.

        Format (repeat for each weakness):

        Weakness #1: <weakness name>
        <how it applies to the architecture>

        Counter tactics:
        1. <tactic name>
        <how to apply it>
        ..."""
    )
    return [system_message, HumanMessage(content=prompt_text)]

def _content_to_text(content) -> str:
    """A streamed chunk's content is a string, or (for some providers) a list of content blocks."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)

def stream_final_answer(chunks, ontology, architecture_description: str) -> Iterator[str]:
    """Yields the final answer piece by piece, as the model generates it."""
    for piece in llm.stream(build_final_messages(chunks, ontology, architecture_description)):
        text = _content_to_text(piece.content)
        if text:
            yield text

def generate_final_answer(chunks, ontology, architecture_description: str):
    """Non-streaming version: returns the complete answer."""

    try:
        response = llm.invoke(build_final_messages(chunks, ontology, architecture_description))

        return response.content

    except Exception as e:
        print(f"❌ Answer generation failed: {e}")
        return "Sorry, I encountered an error while generating the answer."

def build_annotation_filter(annotation_ids: List[str]) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.annotations",
                match=models.MatchAny(any=annotation_ids),
            )
        ]
    )

def retrieve_based_on_filters(annotations_filter, chunks_count, query: str):
    retriever = database.as_retriever(
        search_kwargs={"k": chunks_count, "filter": build_annotation_filter(annotations_filter)}
    )
    return retriever.invoke(query)

def dedupe_chunks(chunks):
    seen, unique = [], []
    for chunk in chunks:
        key = chunk.metadata.get("_id")
        if key not in seen:
            seen.append(key)
            unique.append(chunk)
    return unique

def split_semicolon(value: str) -> list[str]:
    return [x.strip() for x in value.split(";") if x.strip()]

if __name__ == '__main__':

    all_weaknesses_csv = initialize_environment()

    identified_weaknesses = identify_architecture_weaknesses(all_weaknesses_csv, architecture_context)

    print(identified_weaknesses)

    # Pass only the top 3 weaknesses (LLM ordered the weaknesses based on relevance to the architecture)
    ontology, weaknesses_chunks = construct_ontology(identified_weaknesses[:3], architecture_context)

    ontology, tactics_chunks = add_counter_tactics(ontology, architecture_context)

    all_chunks = dedupe_chunks(weaknesses_chunks + tactics_chunks)

    # Print the answer as it is generated
    for piece in stream_final_answer(all_chunks, ontology, architecture_context):
        print(piece, end="", flush=True)
    print()

    database.client.close()
