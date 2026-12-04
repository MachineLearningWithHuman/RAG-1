
import os
import hashlib
import uuid
from pathlib import Path

from dotenv import load_dotenv

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import (
    QdrantVectorStore,
    FastEmbedSparse,
    RetrievalMode,
)

load_dotenv()

RAW_DIR = Path("data/raw")

COLLECTION = "enterprise_knowledge_hybrid"

# Dense embedding model
dense_embeddings = OllamaEmbeddings(
    model=os.getenv("EMBEDDING_MODEL"),
    base_url=os.getenv("OLLAMA_BASE_URL")
)

# Sparse BM25 model
sparse_embeddings = FastEmbedSparse(
    model_name="Qdrant/bm25"
)


def load_documents():

    documents = []

    for path in RAW_DIR.glob("*.txt"):

        content = path.read_text(encoding="utf-8")

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": path.name,
                    "file_type": "txt"
                }
            )
        )

    return documents


def create_chunks(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        add_start_index=True
    )

    return splitter.split_documents(documents)


def main():

    print("Loading documents...")

    documents = load_documents()

    if not documents:
        raise ValueError("No documents found.")

    chunks = create_chunks(documents)

    print("Total chunks:", len(chunks))

    ids = []

    for chunk in chunks:

        identity = (
            chunk.metadata["source"]
            + str(chunk.metadata["start_index"])
            + chunk.page_content
        )

        ids.append(
            str(uuid.UUID(hashlib.sha256(identity.encode("utf-8")).hexdigest()[:32]))
        )

    print("Creating hybrid index...")

    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        ids=ids,
        url=os.getenv("QDRANT_URL"),
        collection_name=COLLECTION,
        retrieval_mode=RetrievalMode.HYBRID,
    )

    print("Hybrid indexing completed.")

    print("Collection:", COLLECTION)

    print(
        "Stored chunks:",
        vector_store.client.count(
            collection_name=COLLECTION,
            exact=True
        ).count
    )


if __name__ == "__main__":
    main()
