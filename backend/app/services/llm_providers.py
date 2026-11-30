"""
Enterprise RAG AI Assistant — LLM Client Providers
====================================================
Multi-provider LLM integration (Google Gemini & Groq Cloud) for generation,
streaming chat, grounded RAG, and agent reasoning/tool calling.
"""

from __future__ import annotations

import abc
import asyncio
import json
import re
from collections.abc import AsyncGenerator
from typing import Any, ClassVar

import httpx
from loguru import logger

from app.config.settings import settings

GEMINI_QUOTA_EXHAUSTED_MESSAGE = (
    "Gemini usage limit reached. Your retrieved sources are available, "
    "but a new AI response cannot be generated right now. Please try again after the quota resets."
)
GROQ_QUOTA_EXHAUSTED_MESSAGE = (
    "Groq usage or rate limit reached. Your retrieved sources are available, "
    "but a new AI response cannot be generated right now. Please try again shortly."
)
SUPPORTED_LLM_PROVIDERS: tuple[str, ...] = ("gemini", "groq")
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"

GROQ_PRODUCTION_MODELS: tuple[dict[str, Any], ...] = (
    {
        "model_name": "llama-3.3-70b-versatile",
        "supports_streaming": True,
        "supports_tool_calling": True,
    },
    {
        "model_name": "llama-3.1-8b-instant",
        "supports_streaming": True,
        "supports_tool_calling": True,
    },
    {
        "model_name": "openai/gpt-oss-120b",
        "supports_streaming": True,
        "supports_tool_calling": True,
    },
    {
        "model_name": "openai/gpt-oss-20b",
        "supports_streaming": True,
        "supports_tool_calling": True,
    },
    {
        "model_name": "qwen/qwen3.8-27b",
        "supports_streaming": True,
        "supports_tool_calling": True,
    },
)
_GROQ_TOOL_CAPABLE_PREFIXES: tuple[str, ...] = (
    "llama-3.3-",
    "llama-3.1-",
    "llama3-",
    "meta-llama/llama-4-",
    "qwen/",
    "openai/gpt-oss-",
)
_GROQ_NON_TOOL_PREFIXES: tuple[str, ...] = (
    "whisper",
    "llama-guard",
    "meta-llama/llama-guard",
    "playai",
)


class LLMProviderError(Exception):
    """Base exception for LLM provider execution failures."""

    def __init__(
        self,
        message: str,
        is_quota_exhausted: bool = False,
        retry_after: float | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.is_quota_exhausted = is_quota_exhausted
        self.retry_after = retry_after
        self.status_code = status_code


class LLMQuotaExhaustedError(LLMProviderError):
    """Raised specifically when Gemini daily or account request quota is exhausted."""

    def __init__(
        self,
        message: str = GEMINI_QUOTA_EXHAUSTED_MESSAGE,
        retry_after: float | None = None,
        status_code: int = 429,
    ) -> None:
        super().__init__(
            message=message,
            is_quota_exhausted=True,
            retry_after=retry_after,
            status_code=status_code,
        )


def _extract_retry_delay(
    headers: httpx.Headers | dict[str, str] | None,
    body: str,
    error_obj: dict[str, Any] | None,
) -> float | None:
    if headers:
        hdr_val = headers.get("retry-after") or headers.get("Retry-After")
        if hdr_val:
            try:
                return float(hdr_val.strip())
            except (ValueError, TypeError):
                pass

    if error_obj and isinstance(error_obj, dict):
        details = error_obj.get("details", [])
        if isinstance(details, list):
            for d in details:
                if isinstance(d, dict) and "retryDelay" in d:
                    rd_str = str(d["retryDelay"]).rstrip("s").strip()
                    try:
                        return float(rd_str)
                    except (ValueError, TypeError):
                        pass

    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s?"', body)
    if m:
        try:
            return float(m.group(1))
        except (ValueError, TypeError):
            pass

    return None


def _extract_gemini_error_obj(body: str) -> dict[str, Any] | None:
    try:
        parsed_json: Any = json.loads(body)
        if (
            isinstance(parsed_json, list)
            and len(parsed_json) > 0
            and isinstance(parsed_json[0], dict)
        ):
            first_item: dict[str, Any] = parsed_json[0]
            err = first_item.get("error", first_item)
            if isinstance(err, dict):
                return err
        elif isinstance(parsed_json, dict):
            err = parsed_json.get("error", parsed_json)
            if isinstance(err, dict):
                return err
    except Exception:
        pass
    return None


def _parse_gemini_error(
    status_code: int,
    body: str,
    headers: httpx.Headers | dict[str, str] | None = None,
) -> tuple[bool, float | None, str]:
    """
    Analyzes Gemini HTTP/API error to distinguish quota exhaustion from temporary rate limits.

    Returns:
    --------
    is_quota_exhausted : bool
        True if the daily, billing, or free-tier quota is exhausted. Retries must NOT occur.
        False if this is a transient burst rate limit (RPM/TPM).
    retry_delay_seconds : float | None
        Parsed delay in seconds from 'Retry-After' header or 'retryDelay' detail, if present.
    user_message : str
        Clean, professional user-facing error message without internal stack traces or secrets.
    """
    error_obj = _extract_gemini_error_obj(body)
    retry_delay = _extract_retry_delay(headers, body, error_obj)

    body_lower = body.lower()
    quota_indicators = (
        "quotafailure",
        "generaterequestsperday",
        "requests_per_day",
        "daily request limit",
        "free_tier",
        "exceeded your current quota",
        "check your plan and billing",
        "billing details",
    )
    has_quota_indicator = any(indicator in body_lower for indicator in quota_indicators)

    is_429 = (
        status_code == 429
        or (error_obj and error_obj.get("code") == 429)
        or "resource_exhausted" in body_lower
    )
    is_quota_exhausted = False
    if is_429:
        if has_quota_indicator or (retry_delay is not None and retry_delay > 30.0):
            is_quota_exhausted = True
        elif retry_delay is not None and retry_delay <= 10.0:
            is_quota_exhausted = False
        else:
            is_quota_exhausted = True

    err_msg_raw = (
        str(error_obj.get("message", "")) if isinstance(error_obj, dict) else ""
    )

    if is_quota_exhausted:
        clean_msg = GEMINI_QUOTA_EXHAUSTED_MESSAGE
    elif status_code == 429:
        clean_msg = "Gemini service rate limit reached. Retrying request..."
    elif status_code in (401, 403) or "api key not valid" in body_lower:
        clean_msg = f"Google Gemini API authentication failed (HTTP {status_code}). Please verify GEMINI_API_KEY on the server."
    elif status_code == 404 or "not found" in body_lower:
        clean_msg = (
            f"Google Gemini model error (HTTP {status_code}): {err_msg_raw[:200]}"
            if err_msg_raw
            else f"Google Gemini model error (HTTP {status_code}). Requested model was not found."
        )
    elif status_code == 400 and err_msg_raw:
        clean_msg = f"Google Gemini request error (HTTP 400): {err_msg_raw[:200]}"
    else:
        clean_msg = (
            "Gemini service is temporarily unavailable. Please try again shortly."
        )

    return is_quota_exhausted, retry_delay, clean_msg


class LLMProvider(abc.ABC):
    """
    Abstract Base Class outlining interface contract for LLM provider clients.
    """

    @abc.abstractmethod
    async def generate_response(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1000,
    ) -> tuple[str, dict[str, int]]:
        """
        Send prompt parameters to LLM and returns text response + token usage accounting.

        Returns
        -------
        response_text      The generated raw text response.
        token_usage        Dictionary with prompt_tokens, completion_tokens, total_tokens.
        """
        pass

    @abc.abstractmethod
    async def generate_response_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1000,
    ) -> AsyncGenerator[str, None]:
        """
        Yields text tokens incrementally as they are generated by the LLM.
        """
        yield ""


def _extract_json_objects(buffer: str) -> tuple[list[dict[str, Any]], str]:
    """Parse complete JSON objects from a streaming text buffer."""
    objects: list[dict[str, Any]] = []
    while True:
        start = buffer.find("{")
        if start == -1:
            break

        brace_count = 0
        end = -1
        for i in range(start, len(buffer)):
            if buffer[i] == "{":
                brace_count += 1
            elif buffer[i] == "}":
                brace_count -= 1
                if brace_count == 0:
                    end = i
                    break
        if end == -1:
            break

        obj_str = buffer[start : end + 1]
        buffer = buffer[end + 1 :]

        try:
            obj = json.loads(obj_str)
            if isinstance(obj, dict):
                objects.append(obj)
        except Exception:
            pass

    return objects, buffer


def _handle_gemini_generate_error(
    resp: httpx.Response,
    attempt: int,
    max_attempts: int,
) -> float:
    body = resp.text
    res_json: dict[str, Any] = {}
    try:
        res_json = resp.json()
    except Exception:
        pass

    err_code = resp.status_code
    if "error" in res_json and isinstance(res_json["error"], dict):
        err_code = res_json["error"].get("code", resp.status_code)

    is_quota, retry_after, clean_msg = _parse_gemini_error(err_code, body, resp.headers)
    if is_quota:
        logger.error(f"[Gemini] Quota exhausted (code {err_code}). Halting retries.")
        raise LLMQuotaExhaustedError(
            message=clean_msg,
            retry_after=retry_after,
            status_code=429,
        )

    if err_code in (429, 503) and attempt < max_attempts:
        delay = min(
            retry_after if retry_after is not None else (attempt * 2.0),
            10.0,
        )
        logger.warning(
            f"[Gemini] Error {err_code} on attempt {attempt}/{max_attempts}. "
            f"Retrying in {delay:.1f}s..."
        )
        return delay

    if not resp.is_success:
        raise LLMProviderError(
            f"Gemini API returned error HTTP {resp.status_code}",
            status_code=resp.status_code,
        )
    raise LLMProviderError(clean_msg, status_code=err_code)


def _extract_gemini_candidates(res_json: dict[str, Any]) -> tuple[str, dict[str, int]]:
    candidates = res_json.get("candidates", [])
    if not candidates:
        raise LLMProviderError(
            "Gemini API returned empty candidates list (possibly blocked content)."
        )

    text = candidates[0].get("content", {}).get("parts", [{}])[0].get("text", "")
    usage = res_json.get("usageMetadata", {})
    prompt_tokens = usage.get("promptTokenCount", 0)
    completion_tokens = usage.get("candidatesTokenCount", 0)
    total_tokens = usage.get("totalTokenCount", 0)

    token_usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens or (prompt_tokens + completion_tokens),
    }
    return text, token_usage


class GeminiProvider(LLMProvider):
    """
    Client for Google Gemini API via native REST requests.
    Supports single response generation and Server-Sent Events (SSE) streaming.
    """

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = api_key or settings.gemini_api_key
        self.model = model or settings.gemini_model

    async def generate_response(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1000,
    ) -> tuple[str, dict[str, int]]:
        if not self.api_key:
            raise LLMProviderError(
                "Google Gemini API Key is not configured. "
                "Please set GEMINI_API_KEY in your .env file or environment."
            )

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }

        max_attempts = 3
        async with httpx.AsyncClient(timeout=60.0) as client:
            for attempt in range(1, max_attempts + 1):
                try:
                    resp = await client.post(url, json=payload, headers=headers)
                    res_json: dict[str, Any] = {}
                    if resp.is_success and "application/json" in resp.headers.get(
                        "content-type", ""
                    ):
                        try:
                            res_json = resp.json()
                        except Exception:
                            pass

                    if not resp.is_success or "error" in res_json:
                        delay = _handle_gemini_generate_error(
                            resp, attempt, max_attempts
                        )
                        await asyncio.sleep(delay)
                        continue

                    return _extract_gemini_candidates(res_json)

                except LLMProviderError:
                    raise
                except httpx.HTTPError as he:
                    if attempt < max_attempts:
                        await asyncio.sleep(attempt * 2.0)
                        continue
                    raise LLMProviderError(
                        f"HTTP request to Gemini failed: {he!s}"
                    ) from he
                except Exception as e:
                    raise LLMProviderError(
                        f"Failed to parse Gemini response: {e!s}"
                    ) from e
            raise LLMProviderError(
                "Gemini API requests failed after maximum retry attempts."
            )

    async def generate_response_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1000,
    ) -> AsyncGenerator[str, None]:
        if not self.api_key:
            raise LLMProviderError(
                "Google Gemini API Key is not configured. "
                "Please set GEMINI_API_KEY in your .env file or environment."
            )

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:streamGenerateContent"
        )
        headers = {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }

        max_stream_attempts = 2
        async with httpx.AsyncClient(timeout=60.0) as client:
            for attempt in range(1, max_stream_attempts + 1):
                try:
                    async with client.stream(
                        "POST", url, json=payload, headers=headers
                    ) as response:
                        if not response.is_success:
                            err_bytes = await response.aread()
                            err_text = err_bytes.decode(errors="replace")
                            is_quota, retry_after, clean_msg = _parse_gemini_error(
                                response.status_code, err_text, response.headers
                            )
                            if is_quota:
                                logger.error(
                                    f"[Gemini Stream] Quota exhausted (HTTP {response.status_code}). Halting retries."
                                )
                                raise LLMQuotaExhaustedError(
                                    message=clean_msg,
                                    retry_after=retry_after,
                                    status_code=response.status_code,
                                )
                            # Transient rate limit with short retry delay
                            if (
                                response.status_code == 429
                                and attempt < max_stream_attempts
                                and retry_after is not None
                                and retry_after <= 5.0
                            ):
                                logger.warning(
                                    f"[Gemini Stream] Transient rate limit. Retrying stream in {retry_after:.1f}s..."
                                )
                                await asyncio.sleep(retry_after)
                                continue

                            raise LLMProviderError(
                                clean_msg,
                                is_quota_exhausted=False,
                                retry_after=retry_after,
                                status_code=response.status_code,
                            )

                        buffer = ""
                        async for chunk in response.aiter_text():
                            buffer += chunk
                            objects, buffer = _extract_json_objects(buffer)
                            for obj in objects:
                                for candidate in obj.get("candidates", []):
                                    for part in candidate.get("content", {}).get(
                                        "parts", []
                                    ):
                                        token = part.get("text", "")
                                        if token:
                                            yield token
                        return
                except LLMProviderError:
                    raise
                except httpx.HTTPError as he:
                    if attempt < max_stream_attempts:
                        await asyncio.sleep(1.0)
                        continue
                    raise LLMProviderError(
                        f"HTTP stream request to Gemini failed: {he!s}"
                    ) from he
                except Exception as e:
                    raise LLMProviderError(
                        f"Failed to parse Gemini stream: {e!s}"
                    ) from e


def _parse_groq_error(
    status_code: int,
    body: str,
    headers: httpx.Headers | dict[str, str] | None = None,
) -> tuple[bool, float | None, str]:
    """
    Analyze Groq OpenAI-compatible HTTP error to separate auth failures,
    transient burst rate limits, and quota exhaustion without leaking API keys.
    """
    error_obj = _extract_gemini_error_obj(body)
    retry_delay = _extract_retry_delay(headers, body, error_obj)
    err_msg_raw = (
        str(error_obj.get("message", "")) if isinstance(error_obj, dict) else ""
    )
    err_code_raw = str(error_obj.get("code", "")) if isinstance(error_obj, dict) else ""
    combined_lower = f"{body} {err_msg_raw} {err_code_raw}".lower()

    if status_code == 401 or (
        status_code == 403
        and ("invalid_api_key" in combined_lower or "invalid api key" in combined_lower)
    ):
        return (
            False,
            None,
            "Groq API authentication failed (HTTP 401). Please verify GROQ_API_KEY on the server.",
        )

    if status_code == 403:
        return (
            False,
            None,
            "Groq API access denied (HTTP 403). Your key lacks permission or access for this resource.",
        )

    is_429 = status_code == 429 or "rate_limit" in combined_lower
    if is_429:
        has_daily_quota = any(
            ind in combined_lower
            for ind in (
                "tokens per day",
                "requests per day",
                "tpd",
                "rpd",
                "insufficient_quota",
            )
        )
        is_quota_exhausted = has_daily_quota or (
            retry_delay is not None and retry_delay > 15.0
        )
        msg = (
            GROQ_QUOTA_EXHAUSTED_MESSAGE
            if is_quota_exhausted
            else "Groq service rate limit reached. Please retry shortly."
        )
        return is_quota_exhausted, retry_delay, msg

    if status_code == 404 or any(
        ind in combined_lower
        for ind in (
            "model_not_found",
            "model_decommissioned",
            "does not exist or you do not have access",
            "decommissioned",
        )
    ):
        detail = (
            err_msg_raw[:200] if err_msg_raw else "Requested Groq model is unavailable."
        )
        return (
            False,
            None,
            f"Groq model error (HTTP {status_code}): {detail}",
        )

    if err_msg_raw:
        # Return sanitized upstream validation/model error without credentials
        return (
            False,
            retry_delay,
            f"Groq API error (HTTP {status_code}): {err_msg_raw[:200]}",
        )
    return (
        False,
        retry_delay,
        f"Groq service returned HTTP {status_code}. Please try again shortly.",
    )


def _extract_groq_choice_and_usage(
    res_json: dict[str, Any],
) -> tuple[str, dict[str, int]]:
    """Extract assistant message text and token usage from Groq chat completion JSON."""
    choices = res_json.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise LLMProviderError("Groq API returned empty choices list.")

    message = choices[0].get("message") or {}
    content = message.get("content") or ""
    usage = res_json.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    return str(content), {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


def _convert_tool_schemas_for_openai(
    tool_schemas: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert internal ToolRegistry schemas to OpenAI/Groq function tool specs."""
    tools: list[dict[str, Any]] = []
    for schema in tool_schemas:
        tool_id = str(schema.get("id") or "").strip()
        if not tool_id:
            continue
        params = schema.get("parameters") or {"type": "object", "properties": {}}
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": tool_id,
                    "description": str(schema.get("description") or tool_id)[:1024],
                    "parameters": params,
                },
            }
        )
    return tools


class GroqProvider(LLMProvider):
    """
    Client for Groq Cloud's OpenAI-compatible Chat Completions REST API.
    Supports standard generation, SSE token streaming, and function/tool calling.
    """

    supports_native_tools: ClassVar[bool] = True

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        if api_key is not None:
            cleaned = api_key.strip().strip('"').strip("'").strip()
            lowered = cleaned.lower()
            is_invalid_placeholder = (
                not cleaned
                or lowered
                in {
                    "your-groq-api-key",
                    "your_groq_api_key",
                    "changeme",
                    "placeholder",
                    "<groq-api-key>",
                    "none",
                    "null",
                }
                or any(ch.isspace() for ch in cleaned)
            )
            resolved_key = None if is_invalid_placeholder else cleaned
        else:
            resolved_key = settings.get_groq_api_key()
        self.api_key: str | None = resolved_key or None
        self.model: str = (model or settings.groq_model).strip()

    def _require_api_key(self) -> str:
        if not self.api_key:
            raise LLMProviderError(
                "Groq API Key is not configured or invalid. Please set GROQ_API_KEY in backend/.env or environment and restart the server.",
                status_code=503,
            )
        return self.api_key

    def _build_headers(self, key: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "User-Agent": "NexusAI-Enterprise-RAG/1.0",
        }

    def _handle_groq_http_error(
        self,
        resp: httpx.Response,
        attempt: int,
        max_attempts: int,
    ) -> float:
        is_quota, retry_after, clean_msg = _parse_groq_error(
            resp.status_code, resp.text, resp.headers
        )
        if is_quota:
            raise LLMQuotaExhaustedError(
                message=clean_msg,
                retry_after=retry_after,
                status_code=429,
            )
        if resp.status_code in (429, 502, 503, 504) and attempt < max_attempts:
            delay = min(
                retry_after if retry_after is not None else (attempt * 1.5),
                10.0,
            )
            logger.warning(
                f"[Groq] Transient HTTP {resp.status_code} on attempt {attempt}/{max_attempts}; retrying in {delay:.1f}s."
            )
            return delay
        raise LLMProviderError(
            clean_msg,
            is_quota_exhausted=(resp.status_code == 429),
            retry_after=retry_after,
            status_code=resp.status_code,
        )

    async def _post_completion(
        self,
        payload: dict[str, Any],
        timeout_seconds: float = 60.0,
    ) -> dict[str, Any]:
        key = self._require_api_key()
        headers = self._build_headers(key)
        max_attempts = 3

        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            for attempt in range(1, max_attempts + 1):
                try:
                    resp = await client.post(
                        GROQ_CHAT_COMPLETIONS_URL,
                        json=payload,
                        headers=headers,
                    )
                    if not resp.is_success:
                        delay = self._handle_groq_http_error(
                            resp, attempt, max_attempts
                        )
                        await asyncio.sleep(delay)
                        continue
                    data = resp.json()
                    if not isinstance(data, dict):
                        raise LLMProviderError(
                            "Groq API returned non-object JSON payload."
                        )
                    return data
                except LLMProviderError:
                    raise
                except httpx.TimeoutException as exc:
                    if attempt < max_attempts:
                        await asyncio.sleep(attempt * 1.5)
                        continue
                    raise LLMProviderError(
                        "Groq API request timed out. Please try again.",
                        status_code=504,
                    ) from exc
                except httpx.HTTPError as exc:
                    if attempt < max_attempts:
                        await asyncio.sleep(attempt * 1.5)
                        continue
                    raise LLMProviderError(
                        f"HTTP request to Groq failed: {type(exc).__name__}"
                    ) from exc
                except ValueError as exc:
                    raise LLMProviderError(
                        "Failed to parse JSON response from Groq API."
                    ) from exc

        raise LLMProviderError("Groq API requests failed after maximum retry attempts.")

    async def generate_response(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1000,
    ) -> tuple[str, dict[str, int]]:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        res_json = await self._post_completion(payload)
        return _extract_groq_choice_and_usage(res_json)

    async def generate_tool_plan(
        self,
        system_prompt: str,
        user_prompt: str,
        tool_schemas: list[dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 512,
    ) -> list[dict[str, Any]]:
        """
        Execute Groq native tool/function calling for agent intent planning.
        Falls back to parsing JSON arrays from assistant message text if no tool_calls returned.
        """
        tools = _convert_tool_schemas_for_openai(tool_schemas)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        res_json = await self._post_completion(payload)
        choices = res_json.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            return []

        message = choices[0].get("message") or {}
        raw_tool_calls = message.get("tool_calls") or []
        plan: list[dict[str, Any]] = []
        for tc in raw_tool_calls:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") or {}
            name = str(fn.get("name") or "").strip()
            raw_args = fn.get("arguments") or "{}"
            try:
                args = (
                    json.loads(raw_args)
                    if isinstance(raw_args, str)
                    else dict(raw_args)
                )
            except Exception:
                args = {}
            if name and isinstance(args, dict):
                plan.append({"tool_id": name, "parameters": args})

        if plan:
            return plan

        content = str(message.get("content") or "").strip()
        if content:
            cleaned = re.sub(r"```(?:json)?", "", content).strip().strip("`").strip()
            start, end = cleaned.find("["), cleaned.rfind("]") + 1
            if start != -1 and end > start:
                try:
                    parsed = json.loads(cleaned[start:end])
                    if isinstance(parsed, list):
                        return [item for item in parsed if isinstance(item, dict)]
                except Exception:
                    pass
        return []

    async def _handle_stream_error_response(
        self,
        response: httpx.Response,
        attempt: int,
        max_stream_attempts: int,
    ) -> float:
        err_bytes = await response.aread()
        err_text = err_bytes.decode(errors="replace")
        is_quota, retry_after, clean_msg = _parse_groq_error(
            response.status_code, err_text, response.headers
        )
        if is_quota:
            raise LLMQuotaExhaustedError(
                message=clean_msg,
                retry_after=retry_after,
                status_code=response.status_code,
            )
        if (
            response.status_code == 429
            and attempt < max_stream_attempts
            and retry_after is not None
            and retry_after <= 5.0
        ):
            return retry_after
        raise LLMProviderError(
            clean_msg,
            is_quota_exhausted=False,
            retry_after=retry_after,
            status_code=response.status_code,
        )

    @staticmethod
    async def _iter_sse_tokens(response: httpx.Response) -> AsyncGenerator[str, None]:
        async for line in response.aiter_lines():
            stripped = line.strip()
            if not stripped or not stripped.startswith("data:"):
                continue
            data_str = stripped[5:].strip()
            if data_str == "[DONE]":
                return
            try:
                chunk_obj = json.loads(data_str)
            except ValueError:
                continue
            for choice in chunk_obj.get("choices", []):
                delta = choice.get("delta") or {}
                token = delta.get("content")
                if token:
                    yield str(token)

    async def generate_response_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_tokens: int = 1000,
    ) -> AsyncGenerator[str, None]:
        key = self._require_api_key()
        headers = self._build_headers(key)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        max_stream_attempts = 2
        async with httpx.AsyncClient(timeout=60.0) as client:
            for attempt in range(1, max_stream_attempts + 1):
                try:
                    async with client.stream(
                        "POST",
                        GROQ_CHAT_COMPLETIONS_URL,
                        json=payload,
                        headers=headers,
                    ) as response:
                        if not response.is_success:
                            delay = await self._handle_stream_error_response(
                                response, attempt, max_stream_attempts
                            )
                            await asyncio.sleep(delay)
                            continue

                        async for token in self._iter_sse_tokens(response):
                            yield token
                        return
                except LLMProviderError:
                    raise
                except (httpx.TimeoutException, httpx.HTTPError) as exc:
                    if attempt < max_stream_attempts:
                        await asyncio.sleep(1.0)
                        continue
                    if isinstance(exc, httpx.TimeoutException):
                        raise LLMProviderError(
                            "Groq stream request timed out. Please try again.",
                            status_code=504,
                        ) from exc
                    raise LLMProviderError(
                        f"HTTP stream request to Groq failed: {type(exc).__name__}"
                    ) from exc
                except Exception as exc:
                    raise LLMProviderError(
                        f"Failed to parse Groq stream: {type(exc).__name__}"
                    ) from exc


def model_supports_tool_calling(
    provider_name: str | None, model_name: str | None
) -> bool:
    """
    Inspect provider/model tool-calling capability.
    Returns True for Gemini and Groq tool-capable production models; False for
    non-tool models (e.g. whisper, guard, or unrecognized legacy Groq models).
    """
    prov = (provider_name or settings.llm_provider or "gemini").strip().lower()
    if prov == "gemini":
        return True
    if prov != "groq":
        return False

    target = (model_name or settings.groq_model or "").strip().lower()
    if not target or target.startswith(_GROQ_NON_TOOL_PREFIXES):
        return False
    return target.startswith(_GROQ_TOOL_CAPABLE_PREFIXES)


def _is_model_mismatched_for_provider(provider_name: str, model_name: str) -> bool:
    lowered = model_name.strip().lower()
    if provider_name == "groq" and lowered.startswith("gemini"):
        return True
    if provider_name == "gemini" and lowered.startswith(
        (
            "llama",
            "meta-llama/",
            "qwen/",
            "mixtral-",
            "deepseek-",
            "whisper-",
            "openai/gpt-oss",
        )
    ):
        return True
    return False


def resolve_provider_and_model(
    provider_name: str | None = None,
    model_name: str | None = None,
) -> tuple[str, str]:
    """
    Normalize requested LLM provider and resolve the active model name without
    breaking existing Gemini defaults when no provider is specified.
    """
    norm_prov = (provider_name or settings.llm_provider or "gemini").strip().lower()
    if norm_prov not in SUPPORTED_LLM_PROVIDERS:
        raise LLMProviderError(
            f"Unsupported LLM provider: {provider_name!r}. Supported providers: {', '.join(SUPPORTED_LLM_PROVIDERS)}.",
            status_code=400,
        )

    default_model = (
        settings.groq_model if norm_prov == "groq" else settings.gemini_model
    )
    cleaned_model = model_name.strip() if model_name and model_name.strip() else None
    if cleaned_model is None or _is_model_mismatched_for_provider(
        norm_prov, cleaned_model
    ):
        return norm_prov, default_model
    return norm_prov, cleaned_model


def get_groq_models_catalog() -> list[dict[str, Any]]:
    """Return supported Groq models plus configured GROQ_MODEL if custom."""
    models = [dict(m) for m in GROQ_PRODUCTION_MODELS]
    configured = (settings.groq_model or "").strip()
    if configured and all(m["model_name"] != configured for m in models):
        models.insert(
            0,
            {
                "model_name": configured,
                "supports_streaming": True,
                "supports_tool_calling": model_supports_tool_calling(
                    "groq", configured
                ),
            },
        )
    return models


def get_provider_catalog() -> list[dict[str, Any]]:
    """
    Return safe provider readiness status and model catalogs for Gemini and Groq.
    Never exposes API keys or secrets.
    """
    default_prov = (settings.llm_provider or "gemini").strip().lower()
    if default_prov not in SUPPORTED_LLM_PROVIDERS:
        default_prov = "gemini"

    return [
        {
            "provider": "gemini",
            "display_name": "Google Gemini",
            "configured": settings.is_gemini_configured(),
            "is_default": default_prov == "gemini",
            "default_model": settings.gemini_model,
            "supports_streaming": True,
            "supports_tool_calling": True,
            "models": [
                {
                    "model_name": settings.gemini_model,
                    "supports_streaming": True,
                    "supports_tool_calling": True,
                }
            ],
        },
        {
            "provider": "groq",
            "display_name": "Groq",
            "configured": settings.is_groq_configured(),
            "is_default": default_prov == "groq",
            "default_model": settings.groq_model,
            "supports_streaming": True,
            "supports_tool_calling": model_supports_tool_calling(
                "groq", settings.groq_model
            ),
            "models": get_groq_models_catalog(),
        },
    ]


def get_llm_provider(
    provider_name: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> LLMProvider:
    """
    Factory returning the requested configured LLMProvider ('gemini' or 'groq').
    Defaults to settings.llm_provider ('gemini') when provider_name is omitted.
    """
    norm_prov, resolved_model = resolve_provider_and_model(provider_name, model)
    if norm_prov == "groq":
        return GroqProvider(api_key=api_key, model=resolved_model)
    return GeminiProvider(api_key=api_key, model=resolved_model)
