# import logging
# import time
# from contextlib import contextmanager

# logger = logging.getLogger("rag.performance")


# @contextmanager
# def measure_time(operation: str, request_id: str = ""):
#     start = time.perf_counter()

#     try:
#         yield
#     finally:
#         duration_ms = round(
#             (time.perf_counter() - start) * 1000,
#             2,
#         )

#         logger.info(
#             "operation_completed",
#             extra={
#                 "request_id": request_id,
#                 "duration_ms": duration_ms,
#                 "operation": operation,
#             },
#         )



import logging
import time
from contextlib import contextmanager

from app.observability.context import get_request_id

logger = logging.getLogger("rag.performance")


@contextmanager
def measure(metric):
    """Observe the block's duration (seconds) in a Prometheus histogram."""

    start = time.perf_counter()
    try:
        yield
    finally:
        metric.observe(time.perf_counter() - start)


@contextmanager
def measure_time(operation: str, histogram=None, error_stage: str | None = None):
    """Log the block's duration and, optionally, record it as a metric.

    One timer feeds both the structured log and the histogram, so a
    stage is never timed twice. With error_stage, a failure also
    increments rag_pipeline_errors_total{stage=error_stage}.
    """

    start = time.perf_counter()
    status = "success"

    try:
        yield

    except Exception:
        status = "failed"
        if error_stage is not None:
            # Imported here so the logging helper has no hard
            # dependency on prometheus_client.
            from app.observability.metrics import RAG_ERRORS

            RAG_ERRORS.labels(stage=error_stage).inc()
        raise

    finally:
        elapsed = time.perf_counter() - start

        if histogram is not None:
            histogram.observe(elapsed)

        duration_ms = round(elapsed * 1000, 2)

        logger.info(
            "operation_completed",
            extra={
                "request_id": get_request_id(),
                "duration_ms": duration_ms,
                "operation": operation,
                "status": status,
            },
        )
