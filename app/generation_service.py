"""LLM generation with Ollama outages told apart from other errors.

Lives at app/generation_service.py, not app/generation/: a package
named app/generation would shadow the existing app/generation.py
module and break `from app.generation import RAGGeneration`.

Only network failures, timeouts and Ollama server-side errors become
DependencyUnavailable (HTTP 503). Anything else, such as a 4xx from
Ollama (unknown model, invalid request), a bad prompt or a bug,
propagates unchanged so it is not reported as an outage.
"""

import httpx

from app.core.dependency_status import dependency_registry
from app.core.exceptions import DependencyUnavailable

try:
    from ollama import ResponseError as OllamaResponseError
except ImportError:  # pragma: no cover - ollama ships with langchain-ollama
    OllamaResponseError = None

# The ollama client turns a refused connection into the builtin
# ConnectionError; timeouts and dropped connections surface as httpx
# errors.
_NETWORK_ERRORS = (
    ConnectionError,
    TimeoutError,
    httpx.TimeoutException,
    httpx.NetworkError,
    httpx.RemoteProtocolError,
)


def is_ollama_outage(exc: BaseException) -> bool:
    """True for network failures and Ollama service failures."""

    if isinstance(exc, _NETWORK_ERRORS):
        return True

    if OllamaResponseError is not None and isinstance(exc, OllamaResponseError):
        # 5xx: server or model runner failure. 429: overloaded.
        # 4xx (e.g. 404 model not found) is configuration or input.
        return exc.status_code == 429 or exc.status_code >= 500

    return False


def generate_grounded_answer(llm, prompt, config=None):
    """Invoke the LLM (or chain); raise DependencyUnavailable on outage.

    `config` (a LangChain RunnableConfig: run_name, tags, metadata) is
    passed to the run for tracing.
    """

    try:
        answer = llm.invoke(prompt) if config is None else llm.invoke(prompt, config=config)
    except Exception as exc:
        if is_ollama_outage(exc):
            dependency_registry.update("ollama", False, type(exc).__name__)
            raise DependencyUnavailable("Ollama generation") from exc
        raise

    dependency_registry.update("ollama", True)
    return answer
