"""Per-request Prometheus metrics: count and latency by route template."""

import time

from starlette.middleware.base import BaseHTTPMiddleware

from app.observability.metrics import (
    HTTP_REQUEST_DURATION,
    HTTP_REQUESTS,
)


class MetricsMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        start = time.perf_counter()
        # Stays 500 when the app raises instead of producing a response.
        status_code = 500

        try:
            response = await call_next(request)
            status_code = response.status_code
            return response

        finally:
            duration = time.perf_counter() - start

            # The route template ("/documents/{document_id}"), never the
            # raw path: raw paths contain IDs and would explode the
            # label cardinality. Unknown paths share one label.
            route = request.scope.get("route")
            endpoint = getattr(route, "path", "unmatched")

            HTTP_REQUESTS.labels(
                method=request.method,
                endpoint=endpoint,
                status=str(status_code),
            ).inc()

            HTTP_REQUEST_DURATION.labels(
                endpoint=endpoint,
            ).observe(duration)
