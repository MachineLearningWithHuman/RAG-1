"""Suite-wide test setup."""

import langsmith
import pytest


@pytest.fixture(autouse=True)
def _no_langsmith_tracing():
    """Never send test runs to LangSmith, even when .env enables tracing.

    Tests that check tracing open their own tracing_context with a mock
    client, which takes precedence inside it.
    """

    with langsmith.tracing_context(enabled=False):
        yield
