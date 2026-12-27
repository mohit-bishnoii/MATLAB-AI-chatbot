"""Stateless Gemini requests with bounded retries and redacted errors."""

import os
import time
from urllib.parse import urlsplit

import requests


class ProviderError(Exception):
    def __init__(self, message, status=502):
        super().__init__(message)
        self.status = status


def request_content(model, key, payload):
    # Retry explicit transient rejections only. A timed-out request may have been billed.
    for attempt in range(2):
        try:
            response = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": key},
                json=payload,
                timeout=(5, 45),
            )
            response.raise_for_status()
            return response
        except requests.HTTPError as exc:
            code = response.status_code
            delay = response.headers.get("Retry-After", "")
            if not attempt and code in (429, 502, 503, 504):
                seconds = int(delay) if delay.isdecimal() and len(delay) < 5 else None
                if seconds is None and code != 429:
                    seconds = 2
                if seconds is not None and seconds <= 8:
                    time.sleep(seconds)
                    continue
            if code == 429:
                raise ProviderError(
                    "Gemini request limit reached (429). Wait before retrying or check your model quota.",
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


def generate(prompt, *, image=None, web=False):
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ProviderError("Set GEMINI_API_KEY in backend/.env.")
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    parts = [{"text": prompt}]
    if image:
        parts.append({"inlineData": image})
    payload = {"contents": [{"role": "user", "parts": parts}]}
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
