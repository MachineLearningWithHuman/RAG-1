import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from qdrant_client import QdrantClient

load_dotenv()

print("\n1. Testing Ollama LLM...")

llm = ChatOllama(
    model=os.getenv("LLM_MODEL"),
    base_url=os.getenv("OLLAMA_BASE_URL"),
    temperature=0
)

response = llm.invoke("""In the context of artificial intelligence and 
    large language models, explain Retrieval-Augmented 
    Generation (RAG) in two sentences.""")
print(response.content)

print("\n2. Testing embedding model...")

embeddings = OllamaEmbeddings(
    model=os.getenv("EMBEDDING_MODEL"),
    base_url=os.getenv("OLLAMA_BASE_URL")
)

vector = embeddings.embed_query("""In the context of artificial intelligence and 
    large language models, explain Retrieval-Augmented 
    Generation (RAG) in two sentences.""")

print("Embedding dimensions:", len(vector))
print("First five values:", vector[:5])

print("\n3. Testing Qdrant...")

client = QdrantClient(
    url=os.getenv("QDRANT_URL")
)

print("Qdrant connected:", client.get_collections())

print("\nAll environment checks completed.")
