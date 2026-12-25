from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from anthropic import Anthropic
from dotenv import load_dotenv
import os

load_dotenv()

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

## Curated Knowledge & Annotations
annotations_file = Path("./csv/Annotations/Annotations.csv")
curated_weaknesses_directory = Path("./csv/Curated Knowledge/Weaknesses")
curated_tactics_directory = Path("./csv/Curated Knowledge/Tactics")
weaknesses_annotations_file = Path("./csv/Mapped/Annotations-enriched Weaknesses.csv")
tactics_annotations_file = Path("./csv/Mapped/Annotations-enriched Tactics.csv")
cisco_ai_techniques_file = Path("./csv/Techniques/cisco_ai_techniques + WK.csv")
mitre_techniques_file = Path("./csv/Techniques/MITRE_ATLAS_2026 + WK, MT.csv")
enisa_threats_file = Path("./csv/Threats/enisa_threats + WK.csv")


# Models

## Embedding Model
embedding_model = HuggingFaceEmbeddings(model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True})

## Chat Models
openai_chat_model = ChatOpenAI(model="openai.gpt-5.4-mini", temperature=0)

anthropic_chat_model = ChatOpenAI(model="anthropic.claude-haiku-5-5", temperature=0)
# anthropic_chat_model = ChatOpenAI(model="anthropic.claude-haiku-5-5", reasoning_effort="high", temperature=0)

anthropic_chat_model_advanced = ChatOpenAI(model="anthropic.claude-sonnet-5-5", temperature=0)

# For response generation
chat_model = anthropic_chat_model

# For one time usage (e.g., finding matching annotations)
chat_model_advanced = anthropic_chat_model_advanced

chat_client = Anthropic(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url="https://ai-gateway.uni-paderborn.de"
)