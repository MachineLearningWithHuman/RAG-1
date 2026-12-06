"""RAGAS judge LLM and embeddings, served by the local Ollama.

The judge answers through Ollama's OpenAI-compatible endpoint with
schema-constrained decoding (instructor Mode.JSON_SCHEMA -> OpenAI
`response_format: json_schema`, which Ollama enforces with a grammar).
The default Mode.JSON only asks for "some JSON": llama3.1:8b then often
echoed the schema itself instead of filling it, failing validation four
times in a row (InstructorRetryException). Temperature 0 makes the
judge's scores repeatable.

JUDGE_CONFIG is recorded in every evaluation report's reproducibility
snapshot: scores from different judges are not comparable.
"""

import asyncio

import instructor
from langchain_ollama import OllamaEmbeddings
from openai import AsyncOpenAI
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms import llm_factory

from app.core.config import settings

JUDGE_TEMPERATURE = 0.0
JUDGE_MODE = instructor.Mode.JSON_SCHEMA

JUDGE_CONFIG = {
    "model": settings.RAGAS_JUDGE_MODEL,
    "mode": JUDGE_MODE.value,
    "temperature": JUDGE_TEMPERATURE,
    "max_tokens": settings.RAGAS_JUDGE_MAX_TOKENS,
}

_base_url = settings.OLLAMA_BASE_URL.rstrip("/")

_client = AsyncOpenAI(
    base_url=f"{_base_url}/v1",
    api_key="ollama",  # required by the client, ignored by Ollama
    timeout=float(settings.RAGAS_JUDGE_TIMEOUT_SECONDS),
)

judge_llm = llm_factory(
    settings.RAGAS_JUDGE_MODEL,
    client=_client,
    mode=JUDGE_MODE,
    temperature=JUDGE_TEMPERATURE,
    max_tokens=settings.RAGAS_JUDGE_MAX_TOKENS,
)


class OllamaRagasEmbeddings(BaseRagasEmbedding):
    def __init__(self):
        super().__init__()
        self.embeddings = OllamaEmbeddings(
            model=settings.EMBEDDING_MODEL, base_url=_base_url,
        )

    def embed_text(self, text: str, **kwargs):
        return self.embeddings.embed_query(text)

    async def aembed_text(self, text: str, **kwargs):
        return await asyncio.to_thread(self.embeddings.embed_query, text)


judge_embeddings = OllamaRagasEmbeddings()
