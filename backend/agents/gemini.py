"""Gemini with an optional loopback Ollama provider for non-search generation."""

import math
import os
import time
from urllib.parse import urlsplit

import requests

from .cloud import ProviderError, groq, provider


def quota_info(response):
    """Extract only a wait time and quota category. Never expose raw provider messages."""
    seconds = None
    scope = "request"
    try:
        details = response.json()["error"].get("details", [])
        for item in details:
            if item.get("@type", "").endswith("RetryInfo"):
                seconds = math.ceil(float(item["retryDelay"].removesuffix("s")))
            for violation in item.get("violations", []):
                name = violation.get("quotaId", "").lower()
                if "perday" in name:
                    scope = "daily"
                elif "perminute" in name and scope != "daily":
                    scope = "per-minute"
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        pass
    return scope, seconds


def request_content(model, key, payload):
    # Retry explicit transient rejections only. A timed-out request may have been billed.
    for attempt in range(2):
        try:
            response = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": key},
                json=payload,
                timeout=(4, 30),
            )
            response.raise_for_status()
            return response
        except requests.HTTPError as exc:
            code = response.status_code
            delay = response.headers.get("Retry-After", "")
            scope, suggested = (
                quota_info(response) if code == 429 else ("request", None)
            )
            if not attempt and code in (429, 502, 503, 504) and scope != "daily":
                seconds = int(delay) if delay.isdecimal() and len(delay) < 5 else None
                if seconds is None and code == 429:
                    seconds = suggested
                if seconds is None and code != 429:
                    seconds = 2
                if seconds is not None and 0 <= seconds <= 8:
                    time.sleep(seconds)
                    continue
            if code == 429:
                raise ProviderError(
                    f"Gemini {scope} limit reached (429). "
                    + (
                        f"Retry in {suggested} seconds."
                        if suggested and suggested > 0 and scope != "daily"
                        else "Check your model quota before retrying."
                    ),
                    429,
                ) from exc
            if code >= 500:
                raise ProviderError(
                    f"Gemini is temporarily unavailable ({code}). Try again later.", 503
                ) from exc
            raise ProviderError(
                f"Gemini rejected the request ({code}). Check the model, API key and tool access."
            ) from exc
        except requests.Timeout as exc:
            raise ProviderError("Gemini timed out. Retry the question.", 504) from exc
        except requests.RequestException as exc:
            raise ProviderError(
                "Unable to connect to Gemini. Check the network."
            ) from exc


def ollama(model, prompt, image, schema):
    payload = {"model": model, "prompt": prompt, "stream": False}
    if schema:
        payload["format"] = schema
    if image:
        payload["images"] = [image["data"]]
    try:
        with requests.Session() as session:
            # Keep prompts on loopback even with an HTTP proxy configured.
            session.trust_env = False
            response = session.post(
                "http://127.0.0.1:11434/api/generate",
                json=payload,
                timeout=(3, 90),
                allow_redirects=False,
            )
            response.raise_for_status()
            answer = response.json()["response"].strip()
            if not answer:
                raise ValueError()
    except (
        requests.RequestException,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
    ) as exc:
        raise ProviderError(
            "Ollama is unavailable or returned no answer. Start Ollama, pull OLLAMA_MODEL and use a vision model for images.",
            503,
        ) from exc
    return {"answer": answer, "contributing_links": [], "model_provider": "Ollama"}


def generate(prompt, *, image=None, web=False, schema=None):
    if provider() == "groq":
        if web:
            raise ProviderError(
                "Configure TAVILY_API_KEY for broad Web Search with Groq."
            )
        return groq(prompt, image, schema)
    # A plain local completion cannot verify web sources.
    local = os.getenv("OLLAMA_MODEL", "").strip() if not web else ""
    if local and not os.getenv("GEMINI_API_KEY"):
        return ollama(local, prompt, image, schema)
    try:
        return _gemini(prompt, image=image, web=web, schema=schema)
    except ProviderError as exc:
        if local and exc.status in (429, 503, 504):
            return ollama(local, prompt, image, schema)
        raise


def _gemini(prompt, *, image=None, web=False, schema=None):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ProviderError(
            "Set GEMINI_API_KEY or configure OLLAMA_MODEL for local answers in backend/.env."
        )
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    parts = [{"text": prompt}]
    if image:
        parts.append({"inlineData": image})
    payload = {"contents": [{"role": "user", "parts": parts}]}
    if schema:
        payload["generationConfig"] = {
            "responseMimeType": "application/json",
            "responseJsonSchema": schema,
        }
    if web:
        payload["tools"] = [{"google_search": {}}]
    response = request_content(model, key, payload)
    try:
        candidate = response.json()["candidates"][0]
        answer = "".join(
            p.get("text", "")
            for p in candidate["content"]["parts"]
            if not p.get("thought")
        ).strip()
        if not answer:
            raise ValueError()
        chunks = candidate.get("groundingMetadata", {}).get("groundingChunks", [])
        sources = {}
        for chunk in chunks:
            source = chunk.get("web") or {}
            uri = source.get("uri")
            if (
                isinstance(uri, str)
                and uri.startswith("https://")
                and urlsplit(uri).hostname
            ):
                sources[uri] = source.get("title") or urlsplit(uri).hostname
        if web and not sources:
            raise ProviderError(
                "Google Search returned no verifiable sources. Try a more specific query or use MATLAB Troubleshooting."
            )
        result = {"answer": answer, "contributing_links": list(sources)}
        if web:
            result["source_titles"] = list(sources.values())
        return result
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ProviderError(
            "Gemini returned no usable text. Check the input and try again."
        ) from exc
