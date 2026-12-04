from tenacity import retry, stop_after_attempt
from tenacity import wait_random_exponential
from tenacity import retry_if_exception_type

from langchain_ollama import ChatOllama


llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0,
    timeout=60,
)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_random_exponential(
        multiplier=1,
        max=8,
    ),
    retry=retry_if_exception_type(
        (ConnectionError, TimeoutError)
    ),
    reraise=True,
)
def generate_with_retry(prompt):

    return llm.invoke(prompt)