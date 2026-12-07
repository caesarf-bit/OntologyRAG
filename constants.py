from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from anthropic import Anthropic
from dotenv import load_dotenv
import os

load_dotenv()

# Keys

llama_api_key = "llx-Hwx7sARDIyvqEpPdGfqJ4Fb297g1girgIdZeqfI7Hynkoqd7"

# Directories

## Security Documents
docs_dir = Path("./docs/pdf")
docs_dir_test = Path("./for testing/trimmed_docs")

## Markdown-converted Security Documents
markdown_docs_dir = Path("./docs/markdown")
markdown_docs_dir_test = Path("./for testing/markdown")

## Monitoring Directories
ingestion_monitor_files_dir = "monitor/ingestion"
retrieval_monitor_files_dir = "monitor/retrieval"

## Database
persist_directory = "db/dbv1/"
persist_directory_rag_only = "db/dbrag/"
db_name = "cybersecurity_chunks"
db_name_rag_only = "cybersecurity_chunks_rag_only"

## Ontology & Annotations
annotations_file = Path("./csv/Annotations/Annotations.csv")
ontology_weaknesses_directory = Path("./csv/Ontology/Weaknesses")
ontology_tactics_directory = Path("./csv/Ontology/Tactics")
weaknesses_ontology_annotations_file = Path("./csv/Ontology + Annotations/Annotations-enriched Weaknesses.csv")
tactics_ontology_annotations_file = Path("./csv/Ontology + Annotations/Annotations-enriched Tactics.csv")


# Models

## Embedding Model
embedding_model = HuggingFaceEmbeddings(model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True})

## Chat Models
openai_chat_model = ChatOpenAI(model="openai.gpt-5.4-mini", temperature=0)

anthropic_chat_model = ChatOpenAI(model="anthropic.claude-haiku-5-5", temperature=0)

anthropic_chat_model_advanced = ChatOpenAI(model="anthropic.claude-sonnet-5-5", temperature=0)

# For response generation
chat_model = anthropic_chat_model

# For one time usage (e.g., finding matching annotations)
chat_model_advanced = anthropic_chat_model_advanced

chat_client = Anthropic(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://ai-gateway.uni-paderborn.de"
)