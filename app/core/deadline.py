"""Overall time limit for an asynchronous block of work.

asyncio.timeout() only interrupts code that awaits. It cannot stop a
synchronous blocking call (llm.invoke(), similarity_search(), ...)
running on the event loop. Run blocking work with
`await asyncio.to_thread(...)` inside the deadline, and keep the
client-level timeouts (Ollama, Qdrant, PostgreSQL): when the deadline
expires the caller gets its answer, but the worker thread keeps
running until its own client times out.
"""

import asyncio
from contextlib import asynccontextmanager


@asynccontextmanager
async def request_deadline(seconds: float):
    try:
        async with asyncio.timeout(seconds):
            yield
    except TimeoutError as exc:
        raise TimeoutError(
            f"Request exceeded {seconds} seconds"
        ) from exc
