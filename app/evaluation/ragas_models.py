
import asyncio
import os

from dotenv import load_dotenv
from openai import AsyncOpenAI

from langchain_ollama import OllamaEmbeddings

from ragas.llms import llm_factory
from ragas.embeddings.base import BaseRagasEmbedding

load_dotenv()

# Ollama OpenAI-compatible endpoint
base_url = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
).rstrip("/")

client = AsyncOpenAI(
    base_url=f"{base_url}/v1",
    api_key="ollama"
)

# Ragas evaluation LLM
judge_llm = llm_factory(
    os.getenv("LLM_MODEL", "llama3.1:8b"),
    client=client
)


class OllamaRagasEmbeddings(BaseRagasEmbedding):

    def __init__(self):

        super().__init__()

        self.embeddings = OllamaEmbeddings(
            model=os.getenv(
                "EMBEDDING_MODEL",
                "nomic-embed-text"
            ),
            base_url=base_url
        )

    def embed_text(self, text: str, **kwargs):

        return self.embeddings.embed_query(text)

    async def aembed_text(self, text: str, **kwargs):

        return await asyncio.to_thread(
            self.embeddings.embed_query,
            text
        )


judge_embeddings = OllamaRagasEmbeddings()
