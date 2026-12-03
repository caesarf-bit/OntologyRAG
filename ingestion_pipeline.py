import shutil, constants, re, csv, pymupdf4llm

from typing import Any, List
from pathlib import Path
from data_classes.Annotation import Annotation

from langchain_text_splitters import MarkdownHeaderTextSplitter

# LangChain components
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client.models import Distance

PARSER_CONFIG = {
    "page_chunks": True,
    "header": False,
    "footer": False,
    "force_text": False,
    "ignore_graphics": True,
    "ignore_images": True, 
}

PAGE_MARKER_RE = re.compile(r"<!-- PAGE (\d+) -->")

def initialize_environment():

    empty_monitor_files()     

    all_chunks=[]

    pdf_files = sorted(constants.docs_dir.glob("*.pdf"))
    if not pdf_files:
            print(f"❌ No PDF files found in {constants.docs_dir}")
            exit(1)
    print(f"📚 Found {len(pdf_files)} PDF document(s)")

    parsing=False

    return all_chunks, pdf_files, parsing

def empty_monitor_files():
    # for filepath in glob.glob(f"{constants.ingestion_monitor_files_dir}/*.txt"):
    #     open(filepath, "w").close()

    open(f"{constants.ingestion_monitor_files_dir}/sample_chunks.txt", "w").close()

def ingestion_parse_documents(pdf_files: list[Path]):
    for i, pdf_path in enumerate(pdf_files, start=1):
        print("\n" + "-" * 50)
        print(f"📄 Parsing Document {i}/{len(pdf_files)}: {pdf_path.name}")
        print("-" * 50)
        parse_document(str(pdf_path))
        print(f"✅ Finished parsing {pdf_path.name}")

def parse_document(file_name: str):

    print(f"Parsing Document: {file_name}")

    markdown_pages = pymupdf4llm.to_markdown(file_name, **PARSER_CONFIG)
    
    page_parts = []
    for page in markdown_pages:
        page_no = page["metadata"]["page_number"]
        page_parts.append(f"<!-- PAGE {page_no} -->\n\n{page['text']}")

    with open(f"{constants.markdown_docs_dir}/{Path(file_name).stem}.txt", "w", encoding="utf-8") as f:
        f.write("\n\n".join(page_parts))

def attach_page_numbers_and_annotations(chunks: List[Document], source: str) -> None:
    """Adds page and annotations metadata to each chunk."""
    current_page = 1  # page carried over from the previous chunk

    for chunk in chunks:
        # re.split with a capture group -> [text, page_no, text, page_no, text, ...]
        pieces = PAGE_MARKER_RE.split(chunk.page_content)
        pages = []

        if pieces[0].strip():                 # text before any marker belongs to the carried-over page
            pages.append(current_page)

        for i in range(1, len(pieces), 2):
            current_page = int(pieces[i])
            if pieces[i + 1].strip():         # only count the page if real text follows the marker
                pages.append(current_page)

        if not pages:
            pages = [current_page]

        pages = sorted(set(pages))
        chunk.page_content = PAGE_MARKER_RE.sub("", chunk.page_content).strip()
        chunk.metadata.update({
            "source": source,
            "pages": pages,
            "page_start": pages[0],
            "page_end": pages[-1],
        })

        attach_annotations(chunk)

def attach_annotations(chunk: Document):

    relevant_annotations = filter_annotations_by_source(chunk.metadata["source"])

    chunk_pages = chunk.metadata["pages"]

    matched = [
        annotation for annotation in relevant_annotations
        if int(annotation.beginning) in chunk_pages and int(annotation.end) in chunk_pages
    ]

    chunk.metadata["annotations"] = [annotation.annotation_id for annotation in matched]

    if matched:
        lines = [f"{annotation.annotation_id} ({annotation.code}): {annotation.segment}" for annotation in matched]
        header = "Annotations:\n" + "\n".join(lines) + "\n\n\nDocument:\n"
        chunk.page_content = header + chunk.page_content

def filter_annotations_by_source(source: str) -> list[Annotation]:

    annotations: list[Annotation] = []

    with open(constants.annotations_file, newline="", encoding="cp1252") as f:
        for row in csv.DictReader(f):
            annotation = Annotation.from_row(row)

            if annotation.document_name != source:
                continue

            annotations.append(annotation)

    return annotations

def ingestion_chunk_documents():
    all_chunks=[]
    docs_as_markdown = sorted(constants.markdown_docs_dir.glob("*.txt"))
    for i, path in enumerate(docs_as_markdown, start=1):
        markdown_content = path.read_text(encoding="utf-8")
        print("\n" + "-" * 50)
        print(f"📄 Chunking Document {i}/{len(docs_as_markdown)}: {path.name}")
        print("-" * 50)
        chunks = chunk_document(str(markdown_content), source=path.stem)
        all_chunks.extend(chunks)
        print(f"✅ Finished {path.name}")

    return all_chunks

def chunk_document(markdown_content: str, source: str = "") -> List[Document]:
    
    headers_to_split_on = [
        ("$$$", "Header 1")
    ]

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False
    )
    
    langchain_documents = markdown_splitter.split_text(markdown_content)
    attach_page_numbers_and_annotations(langchain_documents, source)

    # Drop the preamble: text before the first "$$$" has no "Header 1" metadata
    langchain_documents = [d for d in langchain_documents if "Header 1" in d.metadata]

    write_to_file(file_name="sample_chunks.txt", content=langchain_documents)
    
    print(f"Generated {len(langchain_documents)} chunks.")

    return langchain_documents

def create_vector_store(documents, persist_directory):

    # Delete db if exists.
    if Path(persist_directory).exists():
        shutil.rmtree(persist_directory)

    print("\n" + "=" * 50)
    print("🔹 Creating vector store...")
    
    # Create vector store
    vectorstore = QdrantVectorStore.from_documents(
    documents=documents,
    embedding=constants.embedding_model,
    collection_name=constants.db_name,
    distance=Distance.COSINE,
    path=persist_directory
    )
    
    print(f"✅ Vector store created and saved to {persist_directory}")

    vectorstore.client.close()
    
    print("\n" + "=" * 50)
    print("🎉 RAG ingestion pipeline completed successfully!")
    print(f"📚 Documents processed: {len(pdf_files)}")
    print(f"🧩 Total chunks indexed: {len(all_chunks)}")
    print(f"💾 Vector store: {persist_directory}")
    print("=" * 50)

def write_to_file(file_name: str, content: Any, directory: str = constants.ingestion_monitor_files_dir):
    with open(f"{directory}/{file_name}", "a", encoding="utf-8") as f:
        for i, doc_chunk in enumerate(content[:15]):
            f.write(f"--- Chunk {i + 1} ({len(doc_chunk.page_content)} chars) ---\n")
            f.write(str(doc_chunk) + "\n\n")

if __name__ == '__main__':
    
    # Setup
    all_chunks, pdf_files, parsing = initialize_environment()

    # Parsing
    if (parsing):
        ingestion_parse_documents(pdf_files)
    else:
        # Chunking
        all_chunks = ingestion_chunk_documents()

        # Embedding and Storing
        create_vector_store(all_chunks, persist_directory=constants.persist_directory)