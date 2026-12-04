
import os

from dotenv import load_dotenv

from langchain_ollama import OllamaEmbeddings

from langchain_qdrant import (
    QdrantVectorStore,
    FastEmbedSparse,
    RetrievalMode,
)

from qdrant_client import QdrantClient

load_dotenv()


class HybridRetriever:

    def __init__(self):

        self.client = QdrantClient(
            url=os.getenv("QDRANT_URL")
        )

        self.dense_embeddings = OllamaEmbeddings(
            model=os.getenv("EMBEDDING_MODEL"),
            base_url=os.getenv("OLLAMA_BASE_URL")
        )

        self.sparse_embeddings = FastEmbedSparse(
            model_name="Qdrant/bm25"
        )

        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name="enterprise_knowledge_hybrid",
            embedding=self.dense_embeddings,
            sparse_embedding=self.sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID
        )

    def retrieve(self, query, k=3):

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        results = self.vector_store.similarity_search_with_score(
            query=query,
            k=k
        )

        output = []

        for rank, (doc, score) in enumerate(
            results, start=1
        ):

            output.append({
                "rank": rank,
                "score": float(score),
                "content": doc.page_content,
                "metadata": doc.metadata
            })

        return output


if __name__ == "__main__":

    retriever = HybridRetriever()

    questions = [
        "Which algorithm is used for demand forecasting?",
        "How many SKUs and locations are supported?",
        "What are MAE, RMSE and WAPE?",
        "What is the purpose of inventory optimization?",
        "Which database handles customer authentication?"
    ]

    for query in questions:

        print("\n" + "=" * 70)
        print("QUESTION:", query)

        results = retriever.retrieve(query, k=3)

        for item in results:

            print("\nRank:", item["rank"])
            print("RRF score:", item["score"])
            print("Metadata:", item["metadata"])
            print("Content:", item["content"])
