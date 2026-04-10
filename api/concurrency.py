"""Shared concurrency primitives for the API."""

import asyncio
import os

# Maximum number of simultaneous prepare_retriever() calls allowed.
# Each call can clone a git repo, read all files, and embed them, so
# even a handful of concurrent calls can saturate the thread pool and
# the external embedding API.  Default to 2; override via the
# RETRIEVER_CONCURRENCY environment variable.
_RETRIEVER_CONCURRENCY = int(os.environ.get("RETRIEVER_CONCURRENCY", "2"))

# Module-level semaphore shared across websocket_wiki and simple_chat.
# Because both modules are loaded in the same process they share this
# object and therefore the same concurrency budget.
retriever_semaphore = asyncio.Semaphore(_RETRIEVER_CONCURRENCY)
