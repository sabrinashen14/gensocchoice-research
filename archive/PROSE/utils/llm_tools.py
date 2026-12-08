import openai
from tenacity import (
    retry,
    wait_random_exponential,
    stop_after_attempt,
    retry_if_not_exception_type,
)
import os
from PROSE.utils.helper_functions import (
    get_time_string,
)
from typing import Any, Tuple
from pydantic import BaseModel
from urllib.parse import urlparse

MAX_QUERY_RETRIES = 5

Message = dict[str, Any]
MessageList = list[Message]

DEFAULT_MODEL = os.getenv("GSS_LLM_MODEL", "openai/gpt-oss-20b")
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
MIN_GPT_OSS_COMPLETION_TOKENS = 256

LOCAL_LLM_HOSTS = {"127.0.0.1", "localhost", "::1"}


class LLMConfigurationError(RuntimeError):
    """Raised before a request when the local LLM is not safely configured."""


class LLMLog(BaseModel):
    # These fields are essential, but some LLMLog objects also have more fields
    model: str
    params: dict[str, Any]
    prompt: str
    system_prompt: str
    messages: MessageList
    response: str
    completion: Any
    timestamp: str
    system_fingerprint: str


class GPT:
    """OpenAI-compatible client restricted to a loopback vLLM endpoint.

    The upstream project initialized OpenAI's hosted client during module import.
    Here the client is created lazily and only after a loopback base URL has been
    configured. This makes imports and offline computations safe by default.
    """

    def __init__(self, *, model, openai_seed=0, **params):
        self._client = None
        self.model = os.getenv("GSS_LLM_MODEL") or model
        self.params = params
        self.openai_seed = openai_seed

    @property
    def client(self):
        if self._client is None:
            base_url = os.getenv("GSS_LLM_BASE_URL", DEFAULT_BASE_URL)

            parsed_url = urlparse(base_url)
            if (
                parsed_url.scheme not in {"http", "https"}
                or parsed_url.hostname not in LOCAL_LLM_HOSTS
            ):
                raise LLMConfigurationError(
                    "GSS_LLM_BASE_URL must point to localhost/127.0.0.1/::1; "
                    f"refusing non-local endpoint: {base_url!r}"
                )

            api_key = os.getenv("GSS_LLM_API_KEY", "local-vllm")
            self._client = openai.OpenAI(
                api_key=api_key,
                base_url=base_url.rstrip("/"),
            )
        return self._client

    @retry(
        stop=stop_after_attempt(MAX_QUERY_RETRIES),
        wait=wait_random_exponential(),
        retry=retry_if_not_exception_type(
            (openai.BadRequestError, AssertionError)
        ),  # this means too many tokens
    )
    def _call_chat(self, messages: MessageList, **params) -> Tuple[str, dict]:
        """
        Make OpenAI API call to a chat style model (e.g. gpt-4-0314, gpt-4-turbo, gpt-4o)

        Return: response (str), completion (openai.Completion object)
        """
        local_params = params.copy()
        openai_seed = local_params.pop("openai_seed", self.openai_seed)
        local_params.setdefault(
            "reasoning_effort", os.getenv("GSS_REASONING_EFFORT", "low")
        )
        if 0 < local_params.get("max_tokens", 0) < MIN_GPT_OSS_COMPLETION_TOKENS:
            # gpt-oss emits reasoning before its visible answer. The upstream
            # discriminative queries requested one token, which can truncate
            # the response before the numeric score is produced.
            local_params["max_tokens"] = MIN_GPT_OSS_COMPLETION_TOKENS
        completion = self.client.chat.completions.create(
            model=self.model, messages=messages, seed=openai_seed, **local_params
        )
        response = completion.choices[0].message.content
        if response is None:
            raise RuntimeError(
                "The local model returned no visible content. Increase max_tokens "
                "or lower its reasoning effort."
            )
        return response, completion.to_dict()

    def call(
        self,
        messages: MessageList,
        **local_params,
    ) -> Tuple[str, Any, LLMLog]:
        """
        Make LLM call.
        """
        params = self.params.copy()
        params.update(local_params)

        assert messages

        # messages provided
        response, completion = self._call_chat(messages=messages, **params)

        # For logging, extract prompt and system prompt
        system_prompt, prompt = "", ""
        for message in messages:
            if message["role"] == "system":
                system_prompt += message["content"]
            elif message["role"] == "user":
                prompt += message["content"]

        log = {
            "model": self.model,
            "openai_seed": params.get("openai_seed", self.openai_seed),
            "params": params,
            "prompt": prompt,
            "system_prompt": system_prompt,
            "messages": messages,
            "response": response,
            "completion": completion,
            "system_fingerprint": completion.get("system_fingerprint"),
            "timestamp": get_time_string(),
        }

        return response, completion, log
