import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama, OllamaEmbeddings
from qdrant_client import QdrantClient

load_dotenv()

print("\n1. Testing Ollama LLM...")

# This script deliberately does not import `app`, so it reads the
# environment directly. ChatOllama ignores a `timeout` argument; the
# HTTP client's timeout goes in client_kwargs.
llm = ChatOllama(
    model=os.getenv("LLM_MODEL", "llama3.1:8b"),
    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
    temperature=0,
    client_kwargs={
        "timeout": float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "60")),
    },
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
