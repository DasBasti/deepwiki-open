"""Anthropic ModelClient integration."""

import logging
import os
from typing import Any, AsyncGenerator, Dict, Optional

import backoff

from adalflow.core.model_client import ModelClient
from adalflow.core.types import ModelType

from api.logging_config import setup_logging

setup_logging()
log = logging.getLogger(__name__)


class AnthropicClient(ModelClient):
    r"""A component wrapper for the Anthropic API client.

    Anthropic provides the Claude family of models accessible through a
    dedicated Python SDK.  The API differs from the OpenAI-compatible clients
    in two important ways:

    1. ``max_tokens`` is **required** in every request.
    2. The system prompt must be passed as a top-level ``system=`` kwarg to
       ``messages.create()``; a ``{"role": "system", ...}`` entry inside the
       ``messages`` list is not accepted.

    Example::

        from api.anthropic_client import AnthropicClient
        from adalflow.core.types import ModelType

        client = AnthropicClient()
        response = client.call(
            api_kwargs={
                "model": "claude-3-5-sonnet-20241022",
                "max_tokens": 8192,
                "messages": [{"role": "user", "content": "Hello!"}],
            },
            model_type=ModelType.LLM,
        )
    """

    def __init__(self, api_key: Optional[str] = None, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from api.config import ANTHROPIC_API_KEY  # avoid circular import at module load

        self._api_key = api_key or ANTHROPIC_API_KEY
        if not self._api_key:
            log.warning("ANTHROPIC_API_KEY is not set")
        self.sync_client = self._init_sync_client()
        self.async_client = None  # lazy-initialised in acall

    # ------------------------------------------------------------------
    # Client initialisation
    # ------------------------------------------------------------------

    def _init_sync_client(self):
        import anthropic

        return anthropic.Anthropic(api_key=self._api_key)

    def _init_async_client(self):
        import anthropic

        return anthropic.AsyncAnthropic(api_key=self._api_key)

    # ------------------------------------------------------------------
    # Pickling support (client objects are not picklable)
    # ------------------------------------------------------------------

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("sync_client", None)
        state.pop("async_client", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.sync_client = self._init_sync_client()
        self.async_client = None

    # ------------------------------------------------------------------
    # AdalFlow interface
    # ------------------------------------------------------------------

    def convert_inputs_to_api_kwargs(
        self,
        input: Any = None,
        model_kwargs: Dict = None,
        model_type: ModelType = None,
    ) -> Dict:
        """Convert a plain string *input* into Anthropic ``messages.create`` kwargs.

        The full prompt (system + user turn) arrives here as a single string.
        We wrap the entire string as a user message and leave *system* empty so
        that callers who already bake the system prompt into the user content
        work as expected.  Callers that want to pass a system prompt separately
        can include ``system`` in *model_kwargs* directly.
        """
        model_kwargs = model_kwargs or {}

        if model_type == ModelType.LLM:
            if not isinstance(input, str):
                raise ValueError(
                    f"AnthropicClient expects a string input for LLM calls, got {type(input)}"
                )

            api_kwargs = dict(model_kwargs)  # shallow copy

            # Anthropic requires max_tokens
            api_kwargs.setdefault("max_tokens", 8192)

            # Remove stream from api_kwargs – streaming is handled separately in acall
            api_kwargs.pop("stream", None)

            # Build messages list; honour an existing list if passed via model_kwargs
            if "messages" not in api_kwargs:
                api_kwargs["messages"] = [{"role": "user", "content": input}]

            return api_kwargs
        else:
            raise ValueError(
                f"Model type {model_type} is not supported by AnthropicClient"
            )

    @backoff.on_exception(
        backoff.expo,
        Exception,  # will be narrowed to anthropic errors at runtime
        max_tries=3,
        giveup=lambda e: not _is_retryable_anthropic_error(e),
    )
    def call(self, api_kwargs: Dict = None, model_type: ModelType = None) -> str:
        """Synchronous (non-streaming) call to the Anthropic Messages API."""
        api_kwargs = api_kwargs or {}

        if model_type != ModelType.LLM:
            raise ValueError(
                f"Model type {model_type} is not supported by AnthropicClient"
            )

        kwargs = dict(api_kwargs)
        kwargs.pop("stream", None)  # ensure no stream kwarg leaks in

        try:
            response = self.sync_client.messages.create(**kwargs)
            return response.content[0].text
        except Exception as e:
            log.error(f"Error calling Anthropic API: {e}")
            raise

    async def acall(
        self, api_kwargs: Dict = None, model_type: ModelType = None
    ) -> AsyncGenerator[str, None]:
        """Asynchronous streaming call to the Anthropic Messages API.

        Yields plain-text chunks as they arrive from the server.
        """
        api_kwargs = api_kwargs or {}

        if model_type != ModelType.LLM:
            raise ValueError(
                f"Model type {model_type} is not supported by AnthropicClient"
            )

        if self.async_client is None:
            self.async_client = self._init_async_client()

        kwargs = dict(api_kwargs)
        kwargs.pop("stream", None)  # streaming is managed by the context manager

        return self._stream_response(kwargs)

    async def _stream_response(self, kwargs: Dict) -> AsyncGenerator[str, None]:
        """Internal async generator that drives the Anthropic streaming context."""
        async with self.async_client.messages.stream(**kwargs) as stream:
            async for text in stream.text_stream:
                if text:
                    yield text


def _is_retryable_anthropic_error(exc: Exception) -> bool:
    """Return True for transient Anthropic errors that are worth retrying."""
    try:
        import anthropic

        return isinstance(
            exc,
            (anthropic.RateLimitError, anthropic.InternalServerError, anthropic.APITimeoutError),
        )
    except ImportError:
        return False
