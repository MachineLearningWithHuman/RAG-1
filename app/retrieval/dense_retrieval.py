
import os

from dotenv import load_dotenv

from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

load_dotenv()


class RAGRetriever:

    def __init__(self):

        self.embeddings = OllamaEmbeddings(
            model=os.getenv("EMBEDDING_MODEL"),
            base_url=os.getenv("OLLAMA_BASE_URL")
        )

        self.client = QdrantClient(
            url=os.getenv("QDRANT_URL")
        )

        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=os.getenv(
                "QDRANT_COLLECTION",
                "enterprise_knowledge"
            ),
            embedding=self.embeddings
        )

    def retrieve(self, query: str, k: int = 3):

        if not query.strip():
            raise ValueError("Query cannot be empty")

        results = self.vector_store.similarity_search_with_score(
            query=query,
            k=k
        )

        retrieved_chunks = []

        for rank, (document, score) in enumerate(results, start=1):

            retrieved_chunks.append({
                "rank": rank,
                "score": float(score),
                "content": document.page_content,
                "source": document.metadata.get("source"),
                "start_index": document.metadata.get("start_index")
            })

        return retrieved_chunks


if __name__ == "__main__":

    retriever = RAGRetriever()

    questions = [
        "Which algorithm is used for demand forecasting?",
        "How many SKUs and retail locations does the system support?",
        "What evaluation metrics are used?",
        "What is the purpose of the inventory optimization system?"
    ]

    for question in questions:

        print("\n" + "=" * 70)
        print("QUESTION:", question)
        print("=" * 70)

        results = retriever.retrieve(question, k=2)

        for result in results:

            print(f"\nRank: {result['rank']}")
            print(f"Similarity score: {result['score']:.4f}")
            print(f"Source: {result['source']}")
            print(f"Character index: {result['start_index']}")
            print("Content:")
            print(result["content"])
