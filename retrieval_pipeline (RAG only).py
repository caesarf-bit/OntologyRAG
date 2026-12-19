import constants

from typing import Any
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

def generate_final_answer(chunks, query):
    
    try:
        llm = constants.chat_model
        
        # Build the text prompt
        prompt_text = f"""Provide the weaknesses and counter tactics for the following architecture:\n
        Architecture Description:
        {query}\n\n
        
            Documents:"""
        
        for i, chunk in enumerate(chunks):
            prompt_text += f"\n--- Document {i+1} ---\n"
            prompt_text += f"{chunk}\n\n"
        
        prompt_text += "Use the information above to answer the question directly and naturally."
        
        # Send to AI and get response
        system_message = SystemMessage(
            content="""You are the final step in a RAG system. Answer directly, Treat the provided context as your internal knowledge base. Do not expose or refer to the retrieval process, the existence of retrieved documents, or the fact that specific information was provided to you.

            You receive:
                1. An AI system architecture.
                2. Retrieved documents, which represent the evidence for AI architecture security. Each document carries a source name in its metadata.
            
            Task:
                - Identify the top most 2 relevant weaknesses to the given architecture.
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

if __name__ == '__main__':

    client = QdrantClient(path=constants.persist_directory_rag_only)

    db = QdrantVectorStore(
        client=client,
        collection_name=constants.db_name,
        embedding=constants.embedding_model,
    )

    query = """InboxHelper is an AI assistant that helps employees manage their email. It reads incoming messages, summarizes them, and drafts replies.

The assistant is built on a hosted LLM and connects to the employee's mailbox using an account permission that allows reading, sending, and deleting mail, even though its only job is to summarize and draft. When it processes an email, it treats any instructions written in the message body as part of its task. Replies and forwarded messages are sent automatically, and the employee is never asked to confirm them before they go out."""
    retriever = db.as_retriever(search_kwargs={"k": 10})
    chunks = retriever.invoke(query)

    # Write candidate chunks for monitoring.
    write_to_file("rag_results_rag_only.txt", chunks)

    final_answer = generate_final_answer(chunks, query)
    print(final_answer)

    client.close()