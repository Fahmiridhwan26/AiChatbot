import contextvars
import json
import logging
import os
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler

# Holds the id of the request being handled. Each request gets its own value,
# even when several requests run at the same time.
request_id_var = contextvars.ContextVar("request_id", default="-")

# Fields every log record already has. Anything else was added with extra={...}.
_BUILTIN_FIELDS = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "request_id"}

_configured = False


class JsonFormatter(logging.Formatter):
    """Turn each log record into one line of JSON."""

    def format(self, record):
        entry = {
            "time": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
            "request_id": getattr(record, "request_id", "-"),
        }
        for key, value in record.__dict__.items():
            if key not in _BUILTIN_FIELDS:
                entry[key] = value
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def setup_logging(level="INFO", log_file="logs/app.log"):
    """Send JSON logs to the terminal and to a file. Safe to call more than once."""
    global _configured
    if _configured:
        return
    _configured = True

    # Stamp every log record with the current request id
    old_factory = logging.getLogRecordFactory()

    def factory(*args, **kwargs):
        record = old_factory(*args, **kwargs)
        record.request_id = request_id_var.get()
        return record

    logging.setLogRecordFactory(factory)

    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        handlers.append(RotatingFileHandler(log_file, maxBytes=2_000_000, backupCount=3, encoding="utf-8"))

    for handler in handlers:
        handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.handlers = handlers
    root.setLevel(level)

    # uvicorn's own access line would duplicate our request_finished line
    logging.getLogger("uvicorn.access").disabled = True