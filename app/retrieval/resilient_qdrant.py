from tenacity import retry, stop_after_attempt
from tenacity import wait_random_exponential
from tenacity import retry_if_exception_type

from qdrant_client.http.exceptions import UnexpectedResponse


@retry(
    stop=stop_after_attempt(3),
    wait=wait_random_exponential(
        multiplier=1,
        max=8,
    ),
    retry=retry_if_exception_type(
        (ConnectionError, TimeoutError, UnexpectedResponse)
    ),
    reraise=True,
)
def retrieve_with_retry(vector_store, query, k=10, filter=None):

    return vector_store.similarity_search(
        query,
        k=k,
        filter=filter,
    )