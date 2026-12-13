
# import hashlib
# import uuid
# from pathlib import Path

# from langchain_core.documents import Document
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_ollama import OllamaEmbeddings
# from langchain_qdrant import QdrantVectorStore
# from qdrant_client import QdrantClient
# from qdrant_client.models import Distance, VectorParams
# from dotenv import load_dotenv

# import os

# load_dotenv()

# RAW_DIR = Path("data/raw")

# COLLECTION_NAME = os.getenv(
#     "QDRANT_COLLECTION",
#     "enterprise_knowledge"
# )

# # 1. Initialize embeddings
# embeddings = OllamaEmbeddings(
#     model=os.getenv("EMBEDDING_MODEL"),
#     base_url=os.getenv("OLLAMA_BASE_URL")
# )

# # 2. Connect to Qdrant
# client = QdrantClient(
#     url=os.getenv("QDRANT_URL")
# )


# def load_documents():

#     documents = []

#     for file_path in RAW_DIR.glob("*.txt"):

#         content = file_path.read_text(
#             encoding="utf-8"
#         )

#         documents.append(
#             Document(
#                 page_content=content,
#                 metadata={
#                     "source": file_path.name,
#                     "file_type": "txt"
#                 }
#             )
#         )

#     return documents


# def split_documents(documents):

#     splitter = RecursiveCharacterTextSplitter(
#         chunk_size=500,
#         chunk_overlap=100,
#         length_function=len,
#         add_start_index=True
#     )

#     chunks = splitter.split_documents(documents)

#     return chunks


# def create_vector_store(chunks):

#     # Determine actual embedding dimensions
#     sample_vector = embeddings.embed_query(
#         "RAG embedding dimension test"
#     )

#     dimensions = len(sample_vector)

#     # Create collection if it does not exist
#     if not client.collection_exists(COLLECTION_NAME):

#         client.create_collection(
#             collection_name=COLLECTION_NAME,
#             vectors_config=VectorParams(
#                 size=dimensions,
#                 distance=Distance.COSINE
#             )
#         )

#     vector_store = QdrantVectorStore(
#         client=client,
#         collection_name=COLLECTION_NAME,
#         embedding=embeddings
#     )

#     # Deterministic IDs prevent duplicate records
#     ids = []

#     for chunk in chunks:

#         identity = (
#             chunk.metadata["source"]
#             + str(chunk.metadata["start_index"])
#             + chunk.page_content
#         )

#         # Qdrant IDs must be an unsigned int or UUID, so fold the hash into a UUID
#         chunk_id = str(uuid.UUID(hashlib.sha256(
#             identity.encode("utf-8")
#         ).hexdigest()[:32]))

#         ids.append(chunk_id)

#     vector_store.add_documents(
#         documents=chunks,
#         ids=ids
#     )

#     return vector_store


# def run_ingestion():

#     print("\nLoading documents...")

#     documents = load_documents()

#     print("Documents:", len(documents))

#     if not documents:
#         raise ValueError("No TXT documents found in data/raw")

#     print("\nSplitting documents...")

#     chunks = split_documents(documents)

#     print("Total chunks:", len(chunks))

#     for index, chunk in enumerate(chunks):

#         print(f"\nChunk {index + 1}")
#         print("Metadata:", chunk.metadata)
#         print("Content:", chunk.page_content[:150])

#     print("\nGenerating embeddings and indexing...")

#     vector_store = create_vector_store(chunks)

#     print("\nIngestion completed successfully.")

#     print(
#         "Collection:",
#         COLLECTION_NAME
#     )

#     print(
#         "Stored vectors:",
#         client.count(
#             collection_name=COLLECTION_NAME,
#             exact=True
#         ).count
#     )

#     return vector_store


# if __name__ == "__main__":
#     run_ingestion()



import csv
import hashlib
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import fitz  # PyMuPDF
import pymupdf
from docx import Document as DocxDocument
from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import (
    QdrantVectorStore,
    FastEmbedSparse,
    RetrievalMode,
)
from qdrant_client import QdrantClient

from app.core.config import settings
from app.security.pii import redact_and_record

load_dotenv()

RAW_DIR = Path("data/raw")

COLLECTION_NAME = os.getenv(
    "QDRANT_HYBRID_COLLECTION",
    "enterprise_knowledge_hybrid",
)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx", ".csv"}

embeddings = OllamaEmbeddings(
    model=os.getenv("EMBEDDING_MODEL"),
    base_url=os.getenv("OLLAMA_BASE_URL"),
)

sparse_embeddings = FastEmbedSparse(
    model_name="Qdrant/bm25"
)

# The one Qdrant client the API uses: HybridRetriever (via
# get_hybrid_vector_store), ingestion, and app.api.main all share it.
client = QdrantClient(
    url=settings.QDRANT_URL,
    timeout=settings.QDRANT_TIMEOUT_SECONDS,
)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_file(file_path: Path) -> list[Document]:
    """Parse one supported file into LangChain documents."""

    extension = file_path.suffix.lower()
    documents = []

    if extension == ".txt":
        text = file_path.read_text(encoding="utf-8-sig")
        documents.append(
            Document(page_content=text, metadata={})
        )

    elif extension == ".pdf":
        with pymupdf.open(file_path) as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text")
                if text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={"page": page_number},
                        )
                    )

    elif extension == ".docx":
        doc = DocxDocument(str(file_path))
        text = "\n".join(
            paragraph.text
            for paragraph in doc.paragraphs
            if paragraph.text.strip()
        )
        if text.strip():
            documents.append(
                Document(page_content=text, metadata={})
            )

    elif extension == ".csv":
        with file_path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as csv_file:
            reader = csv.DictReader(csv_file)
            rows = list(reader)

        if reader.fieldnames:
            for row_number, row in enumerate(rows, start=1):
                row_text = "\n".join(
                    f"{key}: {value}"
                    for key, value in row.items()
                    if key and value is not None
                )
                if row_text.strip():
                    documents.append(
                        Document(
                            page_content=row_text,
                            metadata={"row_number": row_number},
                        )
                    )

    else:
        raise ValueError(
            f"Unsupported file extension: {extension}"
        )

    return documents


def split_documents(
    documents: list[Document],
    source: str,
    document_hash: str,
    document_id: str ,
    file_type: str,
    version: int = 1, #added later
    *,
    tenant_id: str,
    owner_user_id: str,
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        add_start_index=True,
    )

    # Personal information is removed before splitting (so a phone
    # number cannot straddle two chunks), embedding and storage: it
    # never reaches Qdrant. start_index refers to the redacted text.
    if settings.PII_REDACT_AT_INGESTION:
        for document in documents:
            document.page_content, _ = redact_and_record(
                document.page_content, stage="ingestion"
            )

    chunks = splitter.split_documents(documents)

    for chunk_index, chunk in enumerate(chunks):
        chunk.metadata.update({
            "source": source,
            "file_type": file_type,
            "document_hash": document_hash,
            "document_id": document_id,
            "chunk_index": chunk_index,
            "ingested_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "document_version": version, #added later
            "tenant_id": tenant_id,
            "owner_user_id": owner_user_id,
        })

    return chunks


def create_chunk_ids(
    chunks: list[Document],
) -> list[str]:

    ids = []

    for chunk in chunks:
        # identity = (
        #     chunk.metadata["document_hash"]
        #     + str(chunk.metadata["chunk_index"])
        #     + chunk.page_content
        # )
        
        identity = (
                    chunk.metadata["document_id"]
                    + str(chunk.metadata["document_version"])
                    + chunk.metadata["document_hash"]
                    + str(chunk.metadata["chunk_index"])
                    + chunk.page_content
                )

        chunk_id = str(
            uuid.UUID(sha256_text(identity)[:32])
        )
        ids.append(chunk_id)

    return ids


def get_hybrid_vector_store(
    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID,
):
    """Connect to the existing hybrid collection.

    The collection stores a dense and a sparse (BM25) vector per chunk;
    retrieval_mode picks DENSE, SPARSE or HYBRID (both, fused) search.
    Every mode shares the one Qdrant client above.
    """

    if not client.collection_exists(COLLECTION_NAME):
        raise RuntimeError(
            f"Hybrid collection '{COLLECTION_NAME}' does not exist. "
            "Create it using the existing hybrid indexing setup first."
        )

    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=retrieval_mode,
    )


#def ingest_file(file_path: Path) -> dict:
def ingest_file(
    file_path: Path,

    document_id: str | None = None,
    version: int = 1,
    *,
    tenant_id: str,
    owner_user_id: str,
) -> dict:
    """Parse, chunk and index one file into the hybrid collection.

    tenant_id and owner_user_id must come from the authenticated
    user (via DocumentIngestionService), never from the uploaded
    file or request body. They are required, so a chunk can never
    be written without tenant metadata.
    """

    file_path = Path(file_path)

    # Normalise and validate; raises ValueError on anything that
    # is not a UUID, so malformed IDs never reach Qdrant.
    tenant_id = str(uuid.UUID(str(tenant_id)))
    owner_user_id = str(uuid.UUID(str(owner_user_id)))

    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(str(file_path))

    extension = file_path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {extension}"
        )

    raw_bytes = file_path.read_bytes()

    if not raw_bytes:
        raise ValueError("The uploaded file is empty.")

    document_hash = hashlib.sha256(raw_bytes).hexdigest()
    #document_id = sha256_text(file_path.name)
    if document_id is None:
        document_id = sha256_text(file_path.name)

    parsed_documents = load_file(file_path)

    if not parsed_documents:
        raise ValueError(
            "No extractable text was found in the document."
        )

    chunks = split_documents(
        documents=parsed_documents,
        source=file_path.name,
        document_hash=document_hash,
        document_id=document_id,
        file_type=extension.lstrip("."),
        version=version,
        tenant_id=tenant_id,
        owner_user_id=owner_user_id,
    )

    if not chunks:
        raise ValueError("Document produced zero chunks.")

    vector_store = get_hybrid_vector_store()
    chunk_ids = create_chunk_ids(chunks)

    # Deterministic IDs make repeated uploads of the same
    # file version idempotent at the vector-point level.
    vector_store.add_documents(
        documents=chunks,
        ids=chunk_ids,
    )

    return {
        "source": file_path.name,
        "file_type": extension.lstrip("."),
        "document_hash": document_hash,
        "document_id": document_id,
        "parsed_sections": len(parsed_documents),
        "chunks_created": len(chunks),
        "collection": COLLECTION_NAME,
        "status": "indexed",
    }


def run_ingestion():
    # Bulk ingestion has no authenticated user, so it has no
    # trusted tenant_id/owner_user_id and would also bypass the
    # PostgreSQL document/version records. Upload through the
    # API (POST /ingest) instead.
    raise RuntimeError(
        "Direct bulk ingestion is disabled: chunks require a "
        "tenant_id and owner_user_id from an authenticated user. "
        "Upload documents through POST /ingest."
    )

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    files = [
        path for path in RAW_DIR.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not files:
        raise ValueError(
            f"No supported files found in {RAW_DIR}"
        )

    print(f"Found {len(files)} supported files.")

    for file_path in files:
        print(f"\nIngesting: {file_path.name}")

        try:
            result = ingest_file(file_path)
            print(result)
        except Exception as exc:
            print(f"FAILED: {file_path.name}: {exc}")

    print("\nHybrid collection vector count:")
    print(
        client.count(
            collection_name=COLLECTION_NAME,
            exact=True,
        ).count
    )


if __name__ == "__main__":
    run_ingestion()
