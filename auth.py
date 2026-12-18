import hashlib
import hmac
import logging
import os
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from dotenv import load_dotenv
from fastapi import Depends, HTTPException, Security
from fastapi.security import APIKeyHeader

load_dotenv()

logger = logging.getLogger("policy-auth")

ROLES = ("user", "admin")

# Tells FastAPI to read the key from the X-API-Key header (and adds an "Authorize" button to /docs)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@dataclass(frozen=True)
class Client:
    name: str
    role: str


def _digest(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def get_clients():
    """Read API_KEYS ("name:role:key,name:role:key") and return {sha256(key): Client}.
    Only hashes are kept in memory. A bad entry is skipped, and with no valid entry
    nobody can log in (fail closed)."""
    clients = {}
    for entry in os.getenv("API_KEYS", "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        parts = entry.split(":", 2)
        if len(parts) != 3 or not all(parts) or parts[1] not in ROLES:
            logger.warning("api_key_entry_skipped", extra={"reason": "expected name:role:key with role user or admin"})
            continue
        name, role, key = parts
        clients[_digest(key)] = Client(name=name, role=role)
    return clients


def authenticate(api_key: str | None = Security(api_key_header)) -> Client:
    """Who is calling? Raises 401 if the key is missing or unknown."""
    if not api_key:
        logger.warning("auth_failed", extra={"reason": "missing_key"})
        raise HTTPException(status_code=401, detail="Missing API key.", headers={"WWW-Authenticate": "ApiKey"})

    presented = _digest(api_key)
    for stored, client in get_clients().items():
        if hmac.compare_digest(presented, stored):          # constant-time comparison
            return client

    logger.warning("auth_failed", extra={"reason": "invalid_key"})   # never log the key itself
    raise HTTPException(status_code=401, detail="Invalid API key.", headers={"WWW-Authenticate": "ApiKey"})


def require_admin(client: Client = Depends(authenticate)) -> Client:
    """Authorization: is this caller allowed to do admin things? Raises 403 if not."""
    if client.role != "admin":
        logger.warning("forbidden", extra={"client": client.name, "needed": "admin"})
        raise HTTPException(status_code=403, detail="Admin access required.")
    return client


class RateLimiter:
    """Allow at most `limit` calls per `window` seconds for each caller (sliding window)."""

    def __init__(self, limit, window=60.0, clock=time.monotonic):
        self.limit = limit
        self.window = window
        self.clock = clock
        self._calls = defaultdict(deque)
        self._lock = threading.Lock()       # requests run in several threads at once

    def check(self, who):
        """Record a call. Returns 0 if allowed, otherwise the seconds to wait."""
        now = self.clock()
        with self._lock:
            calls = self._calls[who]
            while calls and calls[0] <= now - self.window:
                calls.popleft()
            if len(calls) >= self.limit:
                return max(1, int(calls[0] + self.window - now) + 1)
            calls.append(now)
            return 0

    def reset(self):
        with self._lock:
            self._calls.clear()


limiter = RateLimiter(limit=int(os.getenv("RATE_LIMIT_PER_MINUTE", "20")), window=60.0)


def rate_limited(client: Client = Depends(authenticate)) -> Client:
    """Authenticate, then count the call. Raises 429 when the caller is over the limit."""
    wait = limiter.check(client.name)
    if wait:
        logger.warning("rate_limited", extra={"client": client.name, "retry_after_s": wait})
        raise HTTPException(
            status_code=429, detail="Too many requests. Please slow down.", headers={"Retry-After": str(wait)}
        )
    return client