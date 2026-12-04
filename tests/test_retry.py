from unittest.mock import Mock

from tenacity import (
    retry,
    stop_after_attempt,
    wait_fixed,
    retry_if_exception_type,
)


def test_retries_transient_connection_error():

    service = Mock(
        side_effect=[
            ConnectionError("Temporary failure"),
            ConnectionError("Temporary failure"),
            "success",
        ]
    )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_fixed(0),
        retry=retry_if_exception_type(ConnectionError),
        reraise=True,
    )
    def call_service():
        return service()

    result = call_service()

    assert result == "success"
    assert service.call_count == 3


def test_does_not_retry_value_error():

    service = Mock(
        side_effect=ValueError("Invalid input")
    )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_fixed(0),
        retry=retry_if_exception_type(ConnectionError),
        reraise=True,
    )
    def call_service():
        return service()

    try:
        call_service()
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")

    assert service.call_count == 1