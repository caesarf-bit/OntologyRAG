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
        prompt_text = f"""Based on the following documents, answer this question: {query}

        CONTENT TO ANALYZE:"""

        for i, chunk in enumerate(chunks):
            prompt_text += f"\n--- Document {i+1} ---\n"

            prompt_text += f"TEXT:\n{chunk}\n\n"
        
        prompt_text += """Use the information above to answer the question directly and naturally."""

        # Build message content starting with text
        message_content = [{"type": "text", "text": prompt_text}]
        
        # Send to AI and get response
        system_message = SystemMessage(
            content="""You are a helpful assistant generating responses as the final step in a RAG system. Do not mention "the context," "the provided material," "the document," or similar phrases — just answer the question. If the documents don't contain sufficient information to answer the question, say "I don't have enough information to answer that question based on the provided documents.
            Mention all relevant information; do not leave anything missed out.
            In case the documents do not answer the given query, just say the following message, nothing else: I do not have enough information to answer your query."""
        )
        message = HumanMessage(content=message_content)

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

    query = "What are prevention strategies for Sensitive Information Disclosure?"
    retriever = db.as_retriever(search_kwargs={"k": 3})
    chunks = retriever.invoke(query)

    # Write candidate chunks for monitoring.
    write_to_file("rag_results_rag_only.txt", chunks)

    final_answer = generate_final_answer(chunks, query)
    print(final_answer)

    client.close()