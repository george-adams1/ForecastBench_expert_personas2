# llm_client.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Literal, Optional, Dict, Any, List
import os
import time
import json
import requests

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional unless using OpenAI provider
    load_dotenv = None  # type: ignore[assignment]

# ---------- Public config types ----------

ProviderName = Literal["openai", "vllm"]  # extend later: "anthropic", "groq", etc.


@dataclass(frozen=True)
class ModelConfig:
    provider: ProviderName  # "openai" | "vllm"
    name: str  # e.g., "gpt-4o-mini" or your vLLM model id/alias
    max_tokens: int = 256
    temperature: float = 0.2


@dataclass(frozen=True)
class ProviderCredentials:
    """
    For OpenAI: set api_key (e.g., env OPENAI_API_KEY).
    For vLLM: base_url like "http://localhost:8000/v1" (auth optional).
    """

    api_key: Optional[str] = None
    base_url: Optional[str] = None  # override default base_url per provider
    extra_headers: Optional[Dict[str, str]] = None  # e.g., classroom key via proxy


# ---------- Message helpers (OpenAI-compatible) ----------

Role = Literal["system", "user", "assistant"]


def make_msg(role: Role, content: str) -> Dict[str, str]:
    return {"role": role, "content": content}


# ---------- Core client (OpenAI-compatible /v1/chat/completions) ----------


class ChatCompletionsClient:
    """
    Unified client for OpenAI-compatible Chat Completions.
    Works with:
      - OpenAI:   base_url=https://api.openai.com/v1 (requires api_key)
      - vLLM:     base_url=http://<host>:<port>/v1  (no key by default)
    """

    _DEFAULT_BASE_URLS: Dict[ProviderName, str] = {
        "openai": "https://api.openai.com/v1",
        "vllm": "http://localhost:8000/v1",  # change if you expose elsewhere
    }

    def __init__(self, model_cfg: ModelConfig, creds: ProviderCredentials):
        self.model_cfg = model_cfg

        if model_cfg.provider == "openai":
            if load_dotenv is None:
                raise ImportError(
                    "python-dotenv is required for the OpenAI provider. "
                    "Install it with `pip install python-dotenv` to load .env credentials."
                )
            load_dotenv()  # Loads OPENAI_API_KEY or other secrets from a .env file.

        self.base_url = (
            creds.base_url or self._DEFAULT_BASE_URLS[model_cfg.provider]
        ).rstrip("/")
        self.api_key = creds.api_key or (
            os.getenv("OPENAI_API_KEY") if model_cfg.provider == "openai" else None
        )
        self.extra_headers = creds.extra_headers or {}

        if model_cfg.provider == "openai" and not self.api_key:
            raise ValueError(
                "OpenAI provider selected but no API key provided (set in creds or OPENAI_API_KEY)."
            )

        self._session = requests.Session()
        self._chat_url = f"{self.base_url}/chat/completions"

    # ---- public API ----
    def generate(
        self,
        messages: Iterable[Dict[str, Any]],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        model: Optional[str] = None,
        extra_request_kwargs: Optional[Dict[str, Any]] = None,
        retries: int = 3,
        timeout: float = 60.0,
    ) -> str:
        """
        Returns assistant text (first choice). Raise on HTTP errors or empty choices.
        """
        payload = {
            "model": model or self.model_cfg.name,
            "messages": list(messages),
            "max_tokens": max_tokens
            if max_tokens is not None
            else self.model_cfg.max_tokens,
            "temperature": temperature
            if temperature is not None
            else self.model_cfg.temperature,
        }
        if extra_request_kwargs:
            payload.update(extra_request_kwargs)

        resp_json = self._post_json_with_retries(
            self._chat_url, payload, retries=retries, timeout=timeout
        )

        try:
            choices = resp_json["choices"]
            if not choices:
                raise KeyError("choices[] is empty")
            content = choices[0]["message"]["content"]
            if not isinstance(content, str):
                raise TypeError("choices[0].message.content is not a string")
            return content
        except Exception as e:
            raise RuntimeError(
                f"Unexpected response format: {json.dumps(resp_json)[:500]}"
            ) from e

    def raw(
        self,
        messages: Iterable[Dict[str, Any]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """
        Like generate() but returns full JSON response.
        """
        payload = {
            "model": kwargs.pop("model", self.model_cfg.name),
            "messages": list(messages),
            "max_tokens": kwargs.pop("max_tokens", self.model_cfg.max_tokens),
            "temperature": kwargs.pop("temperature", self.model_cfg.temperature),
        }
        payload.update(kwargs)
        return self._post_json_with_retries(
            self._chat_url,
            payload,
            retries=kwargs.pop("retries", 3),
            timeout=kwargs.pop("timeout", 60.0),
        )

    # ---- internals ----
    def _headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _post_json_with_retries(
        self, url: str, payload: Dict[str, Any], *, retries: int, timeout: float
    ) -> Dict[str, Any]:
        backoff = 1.0
        last_err: Optional[Exception] = None
        for attempt in range(retries):
            try:
                r = self._session.post(
                    url, headers=self._headers(), json=payload, timeout=timeout
                )
                if r.status_code >= 500:
                    # transient on provider side
                    raise RuntimeError(f"Server error {r.status_code}: {r.text[:200]}")
                if r.status_code >= 400:
                    # client/provider error; bubble up immediately
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
                return r.json()
            except Exception as e:
                last_err = e
                if attempt == retries - 1:
                    break
                time.sleep(backoff)
                backoff = min(backoff * 2, 8.0)
        assert last_err is not None
        raise last_err


# ---------- Factory ----------


def build_client(
    config: Dict[str, Any], creds: Optional[ProviderCredentials] = None
) -> ChatCompletionsClient:
    """
    config example:
    {
      "model": {
        "provider": "openai",     # "openai" | "vllm"
        "name": "gpt-4o-mini",
        "max_tokens": 256,
        "temperature": 0.2
      }
    }
    creds:
      - For OpenAI: ProviderCredentials(api_key="sk-...")
      - For vLLM:   ProviderCredentials(base_url="http://localhost:8000/v1")
    """
    model_cfg_dict = config["model"]
    model_cfg = ModelConfig(
        provider=model_cfg_dict["provider"],
        name=model_cfg_dict["name"],
        max_tokens=model_cfg_dict.get("max_tokens", 256),
        temperature=model_cfg_dict.get("temperature", 0.2),
    )
    creds = creds or ProviderCredentials()
    return ChatCompletionsClient(model_cfg, creds)


# ---------- Minimal example ----------

if __name__ == "__main__":
    # OPENAI (expects OPENAI_API_KEY env var or pass in creds)
    openai_config = {
        "model": {
            "provider": "openai",
            "name": "gpt-4o-mini",
            "max_tokens": 1024,
            "temperature": 0.2,
        }
    }
    client = build_client(
        openai_config
    )  # or build_client(openai_config, ProviderCredentials(api_key="..."))
    reply = client.generate(
        [
            make_msg("system", "You are a concise assistant."),
            make_msg("user", "Say hello in one short sentence."),
        ]
    )
    print("OpenAI reply:", reply)

    # VLLM (OpenAI-compatible server)
    vllm_config = {
        "model": {
            "provider": "vllm",
            "name": "meta-llama/Meta-Llama-3.1-8B-Instruct",  # or your served alias
            "max_tokens": 1024,
            "temperature": 0.4,
        }
    }
    vllm_client = build_client(
        vllm_config, ProviderCredentials(base_url="http://localhost:8000/v1")
    )
    vllm_reply = vllm_client.generate(
        [
            make_msg("system", "You are helpful and brief."),
            make_msg("user", "Name one benefit of unified LLM interfaces."),
        ]
    )
    print("vLLM reply:", vllm_reply)
