import constants, csv, json

from typing import Any, List
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

llm = constants.chat_model
chat_client = constants.chat_client

architecture_context = """InboxHelper is an AI assistant that helps employees manage their email. It reads incoming messages, summarizes them, and drafts replies.

The assistant is built on a hosted LLM and connects to the employee's mailbox using an account permission that allows reading, sending, and deleting mail, even though its only job is to summarize and draft. When it processes an email, it treats any instructions written in the message body as part of its task. Replies and forwarded messages are sent automatically, and the employee is never asked to confirm them before they go out."""

client = QdrantClient(path=constants.persist_directory)
    
database = QdrantVectorStore(
    client=client,
    collection_name=constants.db_name,
    embedding=constants.embedding_model,
)

cisco_techniques_guide = {}
mitre_techniques_guide = {}
enisa_threats_guide = {}


def initialize_environment():   

    all_weaknesses_csv = constants.weaknesses_annotations_file.read_text(encoding="utf-8")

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

    # Check whether prompt caching worked
    # print("Cache creation tokens:", resp.usage.cache_creation_input_tokens)
    # print("Cache read tokens:", resp.usage.cache_read_input_tokens)

    # return as a list
    return [x.strip() for x in response_text.split(",")]

def construct_dictionary(weaknesses: List[str]):
    weaknesses_chunks = []

    with open(constants.weaknesses_annotations_file, newline="", encoding="utf-8-sig") as f:
        rows_by_id = {row["Weakness ID"]: row for row in csv.DictReader(f)}

    dictionary = {}
    for weakness in weaknesses:
        row = rows_by_id.get(weakness)
        if row is not None:
            row_annotations_list = split_semicolon(row["Annotations"])
            weaknesses_chunks.extend(retrieve_based_on_filters(row_annotations_list[:5], chunks_count=2))
            dictionary[weakness] = {
                "name": row["Weakness"],
                "annotations": row_annotations_list[:5],
            }

    add_techniques_to_dictionary(dictionary)
    add_threats_to_dictionary(dictionary)

    return dictionary, dedupe_chunks(weaknesses_chunks)


def add_techniques_to_dictionary(dictionary: dict):
    dictionary = add_cisco_techniques(dictionary)
    dictionary = add_mitre_techniques_to_weaknesses(dictionary)

    return dictionary


def add_cisco_techniques(dictionary: dict):
    with open(constants.cisco_ai_techniques_file, newline="", encoding="cp1252") as f:
        reader = csv.DictReader(f)
        for row in reader:
            weakness_id = row["Weakness_ID"].strip()
            if weakness_id in dictionary.keys():
                technique_id = row["Technique ID"].strip()
                cisco_techniques_guide[technique_id] = {
                    "name": row["Technique"],
                    "description": row["Technique Description"],
                }
                techniques = dictionary[weakness_id].setdefault("cisco techniques", [])
                techniques.append(technique_id)

    return dictionary


def add_mitre_techniques_to_weaknesses(dictionary: dict):
    with open(constants.mitre_techniques_file, newline="", encoding="cp1252") as f:
        reader = csv.DictReader(f)
        for row in reader:
            weakness_id = row["Weakness_ID"].strip()
            if weakness_id in dictionary.keys():
                technique_id = row["technique_id"].strip()
                mitre_techniques_guide[technique_id] = {
                    "name": row["technique_name"],
                    "description": row["description"],
                }
                techniques = dictionary[weakness_id].setdefault("mitre techniques", [])
                techniques.append(technique_id)
    
    return dictionary


def add_threats_to_dictionary(dictionary: dict):
    with open(constants.enisa_threats_file, newline="", encoding="cp1252") as f:
        reader = csv.DictReader(f)
        for row in reader:
            weakness_id = row["Weakness_ID"].strip()
            if weakness_id in dictionary.keys():
                threat = row["Threat"].strip()
                enisa_threats_guide[threat] = {
                    "description": row["Threat Description"],
                }
                techniques = dictionary[weakness_id].setdefault("enisa threats", [])
                techniques.append(threat)
    
    return dictionary


def add_counter_tactics(dictionary: dict):

    with open(constants.tactics_annotations_file, newline="", encoding="cp1252") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mapped_weaknesses = {x.strip() for x in row["Mapped Weaknesses"].split(";") if x.strip()}
            row_annotations_list = split_semicolon(row["Annotations"])

            for weakness_id in mapped_weaknesses & dictionary.keys():
                dictionary[weakness_id].setdefault("tactics", {})[row["Tactic ID"]] = {
                    "name": row["Tactic"],
                    "annotations": row_annotations_list[:5],
                }

    dictionary = add_mitre_techniques_to_tactics(dictionary)

    # For monitoring
    write_json_to_file("dictionary.json", dictionary)
    write_json_to_file("cisco.json", cisco_techniques_guide)
    write_json_to_file("mitre.json", mitre_techniques_guide)
    write_json_to_file("enisa.json", enisa_threats_guide)

    tactics_chunks = get_tactics_chunks_from_dictionary(dictionary)

    return dictionary, tactics_chunks


def add_mitre_techniques_to_tactics(dictionary: dict):
    # Which tactic IDs do we actually need?
    techniques_by_tactic = {
        tactic_id: []
        for weakness in dictionary.values()
        for tactic_id in weakness["tactics"]
    }

    with open(constants.mitre_techniques_file, newline="", encoding="cp1252") as f:
        for row in csv.DictReader(f):
            tactic_id = row["Mitigation_Tactic_ID"].strip()
            if tactic_id not in techniques_by_tactic:
                continue

            technique_id = row["technique_id"].strip()
            mitre_techniques_guide[technique_id] = {
                    "name": row["technique_name"],
                    "description": row["description"],
                }
            
            techniques_by_tactic[tactic_id].append(technique_id)

    for weakness in dictionary.values():
        for tactic_id, tactic in weakness["tactics"].items():
            if techniques_by_tactic[tactic_id]:
                tactic["mitre techniques"] = techniques_by_tactic[tactic_id]

    return dictionary

def get_tactics_chunks_from_dictionary(dictionary: dict):
    all_tactics_chunks = []

    for wk_id, weakness in dictionary.items():
        tactics_annotations_ids = []
        for tactic in weakness.get("tactics", {}).values():
            tactics_annotations_ids.extend(tactic.get("annotations", []))

        # dedupe IDs within the weakness (many tactics share IDs)
        tactics_annotations_ids = list(dict.fromkeys(tactics_annotations_ids))

        all_tactics_chunks.extend(retrieve_based_on_filters(tactics_annotations_ids, chunks_count=2))

    return dedupe_chunks(all_tactics_chunks)


def generate_final_answer(chunks, dictionary, architecture_context):
    
    try:
        
        # Build the text prompt
        prompt_text = f"""Provide the weaknesses and counter tactics for the following architecture:\n
        Architecture Description:
        {architecture_context}\n\n

        Dictionary:\n{json.dumps(dictionary, indent=2, ensure_ascii=False)}\n
        CISCO Guide:\n{json.dumps(cisco_techniques_guide, indent=2, ensure_ascii=False)}\n
        MITRE Guide:\n{json.dumps(mitre_techniques_guide, indent=2, ensure_ascii=False)}\n
        ENISA Guide:\n{json.dumps(enisa_threats_guide, indent=2, ensure_ascii=False)}\n"""

        prompt_text += "\nDocuments:"
        for i, chunk in enumerate(chunks, start=1):
            prompt_text += f"\n--- {i} ---\n{chunk}"
        
        # Send to AI and get response
        system_message = SystemMessage(
            content="""You are the final step in a RAG system. Answer directly, Treat the provided context as your internal knowledge base. Do not expose or refer to the retrieval process, the existence of retrieved documents, or the fact that specific information was provided to you. Never mention annotation IDs too.

            You receive:
            1. An AI system architecture.
            2. A dictionary of weaknesses that the architecture has. Each weakness has a name, a list of annotation IDs, relevant techniques and threats lists, and a list of mitigation tactics (each with its own name, relevant techniques, and annotation IDs).
            3. Techniques and threats guides for additional context.
            4. Retrieved documents. Each document begins with annotation IDs, which tell you the segment that addresses the weakness or the tactic, and carries a source name in its metadata.

            Task:
            - For each weakness in the dictionary, explain how it applies to this architecture.
            - For each weakness, select only the tactics that are actually applicable to this architecture (this may be all of them or some of them), and explain in an actionable way how to apply each selected tactic. Do not include in your response the ones that are not applicable or do not have supporting material.
            - Use the documents whose annotation IDs match the weakness or tactic, and rely only on information found in them.
            - If a tactic has no matching documents, omit it entirely (no placeholder text, nothing from your own knowledge).
            - Only describe vulnerabilities explicitly stated in the architecture; do not assume additional behavior.
            - Cover all relevant details from the given knowledge.
            - Do not skip any weakness.

            If the documents contain nothing relevant to the listed weaknesses and tactics, reply with exactly this message and nothing else:
            I do not have enough information to analyze this architecture.

            Format (repeat for each weakness):

            Weakness #1: <weakness name>
            <how it applies to the architecture>

            Counter tactics:
            <tactic name>
            <how to apply it>
            ...
            CISCO Techniques: <comma separated ids of the CISCO techniques relevant to the weakness (mentioned in the dictionary)>
            MITRE ATLAS Techniques: <comma separated ids of the MITRE techniques relevant to the weakness and its tactics (mentioned in the dictionary)>
            ENISA Threats: <comma separated ids of the ENISA threats relevant to the weakness (mentioned in the dictionary)>
            Other Sources: <comma separated source names of the documents used for this weakness and its tactics>"""
        )
        message = HumanMessage(content=prompt_text)

        with open(f"{constants.retrieval_monitor_files_dir}/prompt.txt", "w", encoding="utf-8") as f:
            f.write(str(message))

        response = llm.invoke([system_message, message])
        
        return response.content
        
    except Exception as e:
        print(f"❌ Answer generation failed: {e}")
        return "Sorry, I encountered an error while generating the answer."

def write_to_file(file_name: str, content: Any, directory: str = constants.retrieval_monitor_files_dir):
    with open(f"{directory}/{file_name}", "w", encoding="utf-8") as f:
        for i, doc_chunk in enumerate(content[:15]):
            f.write(f"--- Chunk {i + 1} ({len(doc_chunk.page_content)} chars) ---\n")
            f.write(str(doc_chunk) + "\n\n")

def write_json_to_file(file_name: str, content: Any, directory: str = constants.retrieval_monitor_files_dir):
    with open(f"{directory}/{file_name}", "w", encoding="utf-8") as f:
        json.dump(content, f, indent=2, ensure_ascii=False)

def build_annotation_filter(annotation_ids: List[str]) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(
                key="metadata.annotations",
                match=models.MatchAny(any=annotation_ids),
            )
        ]
    )

def retrieve_based_on_filters(annotations_filter: list[str], chunks_count: int):
    retriever = database.as_retriever(
            search_kwargs={
                "k": chunks_count,   # Max number of returned chunks.
                "filter": build_annotation_filter(annotations_filter),
            }
        )
    return retriever.invoke(architecture_context)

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

    # Pass only the top 4 weaknesses (LLM ordered the weaknesses based on relevance to the architecture)
    dictionary, weaknesses_chunks = construct_dictionary(identified_weaknesses[:2])

    dictionary, tactics_chunks = add_counter_tactics(dictionary)

    all_chunks = dedupe_chunks(weaknesses_chunks + tactics_chunks)

    # Write candidate chunks for monitoring.
    write_to_file("rag_results.txt", all_chunks)

    final_answer = generate_final_answer(all_chunks, dictionary, architecture_context)
    with open(f"{constants.retrieval_monitor_files_dir}/generated_answer.txt", "w", encoding="utf-8") as f:
        f.write(str(final_answer))

    database.client.close()