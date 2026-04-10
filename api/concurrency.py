"""Shared concurrency primitives for the API."""

import asyncio
import os

# Maximum number of simultaneous prepare_retriever() calls allowed.
# Each call can clone a git repo, read all files, and embed them, so
# even a handful of concurrent calls can saturate the thread pool and
# the external embedding API.  Default to 2; override via the
# RETRIEVER_CONCURRENCY environment variable.
_RETRIEVER_CONCURRENCY = int(os.environ.get("RETRIEVER_CONCURRENCY", "2"))

_retriever_semaphore: asyncio.Semaphore | None = None


def get_retriever_semaphore() -> asyncio.Semaphore:
    """Return the shared semaphore, creating it lazily on first call.

    Lazy creation ensures the semaphore is always bound to the event
    loop that is actually running the application, which avoids issues
    in test environments that spin up a fresh event loop after modules
    are imported.
    """
    global _retriever_semaphore
    if _retriever_semaphore is None:
        _retriever_semaphore = asyncio.Semaphore(_RETRIEVER_CONCURRENCY)
    return _retriever_semaphore
