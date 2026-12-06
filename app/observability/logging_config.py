import json
import logging
import sys
from datetime import datetime, timezone


class JsonFormatter(logging.Formatter):

    def format(self, record):
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        if hasattr(record, "request_id"):
            payload["request_id"] = record.request_id

        if hasattr(record, "operation"):
            payload["operation"] = record.operation

        if hasattr(record, "status"):
            payload["status"] = record.status

        if hasattr(record, "duration_ms"):
            payload["duration_ms"] = record.duration_ms

        # Structured fields: logger.info("msg", extra={"fields": {...}})
        if isinstance(getattr(record, "fields", None), dict):
            payload.update(record.fields)

        if record.exc_info:
            payload["exception"] = self.formatException(
                record.exc_info
            )

        return json.dumps(payload)


def configure_logging():
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    from app.core.config import settings

    root.setLevel(settings.LOG_LEVEL)