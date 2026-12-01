"""OpenAI adapter for LLM-based agent orchestration."""

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from openai import AsyncOpenAI, AuthenticationError

from manyagents.stopping import stop_metadata, normalize_finish_reason

from .base import AgentAdapter, AdapterResult
from manyagents.utils.helpers import truncate_string, parse_json_safe
from manyagents.utils.retry import retry_with_backoff
from manyagents.utils.constants import (
    PROMPT,
    SYSTEM_PROMPT,
    TEMPERATURE,
    MAX_TOKENS,
    MODEL,
    RESPONSE_FORMAT,
    DEFAULT_MAX_RETRIES,
    DEFAULT_RETRY_BASE_DELAY,
)

log = logging.getLogger(__name__)


class OpenAIAdapter(AgentAdapter):
    """Adapter for OpenAI API integration."""

    DEFAULT_MODEL = "gpt-4o"
    DEFAULT_TEMPERATURE = 0.0
    DEFAULT_MAX_TOKENS = 2000

    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None):
        super().__init__("openai")
        base_url = base_url or os.getenv("OPENAI_BASE_URL")
        api_key = api_key or os.getenv("OPENAI_API_KEY")

        # OpenAI-compatible local servers (ollama, vLLM serve, LM Studio) ignore
        # the key, but AsyncOpenAI still requires a non-empty value.
        if base_url and not api_key:
            api_key = "local"

        if not api_key:
            log.warning("OPENAI_API_KEY not found. Set it before calling run().")

        self.base_url = base_url
        self.client = (
            AsyncOpenAI(api_key=api_key, base_url=base_url) if api_key else None
        )

    def _build_messages(
        self, prompt: str, system_prompt: str | None = None
    ) -> List[Dict[str, str]]:
        """Build message list for OpenAI API."""
        messages = (
            [{"role": "system", "content": system_prompt}] if system_prompt else []
        )
        messages.append({"role": "user", "content": prompt})
        return messages

    def _build_api_params(self, task_config: Dict[str, Any]) -> Dict[str, Any]:
        """Build API parameters from task configuration."""
        params = {
            "model": task_config.get(MODEL, self.DEFAULT_MODEL),
            "messages": self._build_messages(
                task_config[PROMPT], task_config.get(SYSTEM_PROMPT)
            ),
            "temperature": task_config.get(TEMPERATURE, self.DEFAULT_TEMPERATURE),
            "max_tokens": task_config.get(
                "max_new_tokens", task_config.get(MAX_TOKENS, self.DEFAULT_MAX_TOKENS)
            ),
        }
        if task_config.get(RESPONSE_FORMAT) == "json_object":
            params["response_format"] = {"type": "json_object"}
        # Tool calling (agentic loop): pass OpenAI-format tool schemas straight
        # through. ollama / vLLM serve this on their OpenAI-compatible endpoints.
        if task_config.get("tools"):
            params["tools"] = task_config["tools"]
        if task_config.get("stop"):
            params["stop"] = task_config["stop"][:4]
        return params

    async def chat(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Single chat-completion turn for the agentic loop (provider primitive).

        Unlike ``run()`` (single-shot, eval-shaped ``AdapterResult``), this takes a
        full ``messages`` list and returns the raw assistant turn so the loop can
        append it and feed tool results back. Returns:
            {"message": <assistant message dict>, "tool_calls": [...], "content": str}

        ``reasoning_effort`` is the knob a thinking model needs to stop thinking.
        Qwen3 through ollama's OpenAI-compatible endpoint reasons by default and
        puts the reasoning in a separate field, so ``content`` stays EMPTY until
        the token budget is spent: measured on qwen3:8b with a 400-token budget,
        9.1 s and no content, unchanged by ``/no_think`` in the prompt. With
        ``reasoning_effort="none"`` the same prompt answers in 0.9 s. A caller
        that wants prose back from a local thinking model has no other way to
        ask for it, hence the passthrough. Omitted from the request when None,
        so every existing caller sends exactly the bytes it sent before.
        """
        if not self.client:
            raise RuntimeError(
                "OpenAI client not configured (missing API key / base_url)"
            )

        params: Dict[str, Any] = {
            "model": model or self.DEFAULT_MODEL,
            "messages": messages,
            "temperature": self.DEFAULT_TEMPERATURE
            if temperature is None
            else temperature,
            "max_tokens": max_tokens or self.DEFAULT_MAX_TOKENS,
        }
        if tools:
            params["tools"] = tools
        # openai-python takes reasoning_effort directly on chat.completions.create
        # (2.14.0 here, typed Optional[ReasoningEffort]); anything it does not know
        # would need extra_body, which nothing asks for yet.
        if reasoning_effort is not None:
            params["reasoning_effort"] = reasoning_effort

        response = await retry_with_backoff(
            coro_fn=lambda: self.client.chat.completions.create(**params),
            max_retries=DEFAULT_MAX_RETRIES,
            base_delay=DEFAULT_RETRY_BASE_DELAY,
            retryable_check=lambda e: not isinstance(e, AuthenticationError),
            logger=log,
        )

        msg = response.choices[0].message
        tool_calls = [
            {
                "id": tc.id,
                "name": tc.function.name,
                "arguments": tc.function.arguments,  # JSON string
            }
            for tc in (msg.tool_calls or [])
        ]
        # Reconstruct the assistant message as a plain dict to append to history.
        assistant_msg: Dict[str, Any] = {
            "role": "assistant",
            "content": msg.content or "",
        }
        if msg.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]
        return {
            "message": assistant_msg,
            "tool_calls": tool_calls,
            "content": msg.content or "",
        }

    async def run(
        self,
        task_config: Dict[str, Any],
        input_files: Dict[str, Path],
        input_data: Optional[Any] = None,
    ) -> AdapterResult:
        """Execute OpenAI API call with given configuration."""
        log.info(f"OpenAIAdapter executing with config: {task_config}")

        # Guard clauses
        if PROMPT not in task_config:
            return self.error_response(
                "OpenAIAdapter requires 'prompt' parameter", error_type="missing_prompt"
            )

        if not self.client:
            return self.error_response(
                "OPENAI_API_KEY not set.", error_type="missing_api_key"
            )

        api_params = self._build_api_params(task_config)
        response_format = task_config.get(RESPONSE_FORMAT, "text")
        start_time = time.time()

        log.info(
            f"Using model: {api_params['model']}, temp: {api_params['temperature']}"
        )

        try:
            response = await retry_with_backoff(
                coro_fn=lambda: self.client.chat.completions.create(**api_params),
                max_retries=DEFAULT_MAX_RETRIES,
                base_delay=DEFAULT_RETRY_BASE_DELAY,
                retryable_check=lambda e: not isinstance(e, AuthenticationError),
                logger=log,
            )
        except AuthenticationError as e:
            return self.error_response(
                f"Authentication failed: {e}", error_type="authentication_failed"
            )
        except Exception as e:
            return self.error_response(f"OpenAI API error: {e}", error_type="api_error")

        response_time = time.time() - start_time
        content = response.choices[0].message.content
        tokens = {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens,
        }

        log.info(f"Completed in {response_time:.2f}s, tokens: {tokens['total_tokens']}")

        output_files = self.save_response(content)

        if response_format == "json_object":
            parsed, error = parse_json_safe(content, log)
            output_files["parsed_output"] = self.save_json_output(
                parsed or {"raw": content, "parse_error": error}, "parsed_output.json"
            )

        return self.success_response(
            summary=f"OpenAI completed. Response: {truncate_string(content, 100)}",
            output_files=output_files,
            metadata={
                **stop_metadata(task_config.get("stop"), 4),
                "model": api_params["model"],
                "tokens_used": tokens,
                "response_time": response_time,
                "finish_reason": normalize_finish_reason(
                    response.choices[0].finish_reason
                ),
                "response_format": response_format,
            },
        )


class OllamaAdapter(OpenAIAdapter):
    """``OpenAIAdapter`` pointed at a local ollama server (OpenAI-compatible API).

    Enables local, GPU-free generation on a laptop. No hidden-state traces on
    this path (ollama does not expose them) — use the vLLM/HF adapters for traces.
    Model names carry ollama tags, e.g. ``qwen3:30b`` (see ``ollama list``).
    Override the endpoint with ``OLLAMA_BASE_URL``.

    This is the path ``chat(reasoning_effort=...)`` exists for: the local
    thinking models served here answer with empty ``content`` until told not to
    think. Pass ``reasoning_effort="none"`` when you want prose back.
    """

    DEFAULT_BASE_URL = "http://localhost:11434/v1"
    DEFAULT_MODEL = "qwen3"

    def __init__(self):
        super().__init__(
            base_url=os.getenv("OLLAMA_BASE_URL", self.DEFAULT_BASE_URL),
            api_key="ollama",
        )
        self.name = "ollama"
