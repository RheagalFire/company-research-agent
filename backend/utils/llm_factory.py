"""LLM factory with optional LiteLLM gateway support.

When ``LITELLM_MODEL`` is set in the environment, all LLM calls are
routed through the LiteLLM SDK, giving access to 100+ providers
(OpenAI, Anthropic, Google, Azure, Bedrock, Ollama, etc.) via a
single interface.

Otherwise, the original per-node provider is used unchanged.

Requires: ``pip install litellm`` (only when using litellm provider)
"""

import logging
import os
from typing import Optional

from langchain_core.language_models.chat_models import BaseChatModel

logger = logging.getLogger(__name__)


def create_llm(
    default_model: str = "gpt-4o",
    default_provider: str = "openai",
    temperature: float = 0,
    streaming: bool = True,
    **kwargs,
) -> BaseChatModel:
    """Create a LangChain chat model, optionally routed through LiteLLM.

    If the environment variable ``LITELLM_MODEL`` is set, a LiteLLM-backed
    model is returned instead of the default provider.  Provider-specific
    API keys (``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``, ``GEMINI_API_KEY``,
    etc.) are forwarded automatically by LiteLLM.

    Args:
        default_model: Model name for the default provider path.
        default_provider: ``"openai"`` or ``"google"`` — used when LiteLLM
            is not configured.
        temperature: Sampling temperature.
        streaming: Whether to stream responses.
        **kwargs: Extra keyword arguments passed to the underlying model.

    Returns:
        A configured ``BaseChatModel`` instance.
    """
    litellm_model = os.getenv("LITELLM_MODEL")

    if litellm_model:
        return _create_litellm(litellm_model, temperature, streaming, **kwargs)

    if default_provider == "google":
        return _create_google(default_model, temperature, **kwargs)

    return _create_openai(default_model, temperature, streaming, **kwargs)


def _create_litellm(
    model: str,
    temperature: float,
    streaming: bool,
    **kwargs,
) -> BaseChatModel:
    """Return a LangChain BaseChatModel backed by litellm.completion()."""
    try:
        from langchain_core.callbacks import CallbackManagerForLLMRun
        from langchain_core.messages import AIMessage, BaseMessage
        from langchain_core.outputs import ChatGeneration, ChatResult
    except ImportError:
        raise ImportError("langchain-core is required")

    class _ChatLiteLLM(BaseChatModel):
        model: str = "openai/gpt-4o"
        temperature: float = 0
        streaming: bool = True
        max_tokens: Optional[int] = None

        @property
        def _llm_type(self) -> str:
            return "litellm"

        def _generate(
            self,
            messages,
            stop=None,
            run_manager=None,
            **kw,
        ) -> ChatResult:
            try:
                import litellm
            except ImportError:
                raise ImportError(
                    "litellm is required. Install with: pip install litellm"
                )

            oai_messages = []
            for msg in messages:
                if msg.type == "human":
                    role = "user"
                elif msg.type == "ai":
                    role = "assistant"
                elif msg.type == "system":
                    role = "system"
                else:
                    role = "user"
                oai_messages.append({"role": role, "content": msg.content})

            params = {
                "model": self.model,
                "messages": oai_messages,
                "temperature": self.temperature,
                "drop_params": True,
            }
            if self.max_tokens is not None:
                params["max_tokens"] = self.max_tokens
            if stop:
                params["stop"] = stop
            params.update(kw)

            response = litellm.completion(**params)
            content = response.choices[0].message.content or ""

            usage = {}
            if hasattr(response, "usage") and response.usage:
                usage = {
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                }

            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=content))],
                llm_output={"usage": usage, "model": self.model},
            )

    logger.info(f"Creating LiteLLM LLM with model: {model}")
    return _ChatLiteLLM(
        model=model, temperature=temperature, streaming=streaming, **kwargs
    )


def _create_openai(model, temperature, streaming, **kwargs):
    from langchain_openai import ChatOpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set")
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        streaming=streaming,
        api_key=api_key,
        **kwargs,
    )


def _create_google(model, temperature, **kwargs):
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY environment variable is not set")
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        google_api_key=api_key,
        max_retries=0,
        **kwargs,
    )
