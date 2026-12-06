from tenacity import retry, stop_after_attempt
from tenacity import wait_random_exponential
from tenacity import retry_if_exception

from langchain_ollama import ChatOllama

from app.core.config import settings
from app.generation_service import is_ollama_outage


llm = ChatOllama(
    model=settings.LLM_MODEL,
    base_url=settings.OLLAMA_BASE_URL,
    temperature=0,
    # ChatOllama has no `timeout` field (it is silently ignored);
    # the timeout must reach the underlying HTTP client.
    client_kwargs={
        "timeout": float(settings.OLLAMA_TIMEOUT_SECONDS),
    },
)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_random_exponential(
        multiplier=1,
        max=8,
    ),
    # Ollama raises httpx errors (httpx.ConnectError, httpx.ReadTimeout),
    # which are NOT subclasses of the built-in ConnectionError and
    # TimeoutError; is_ollama_outage recognises both kinds.
    retry=retry_if_exception(is_ollama_outage),
    reraise=True,
)
def generate_with_retry(prompt):

    return llm.invoke(prompt)