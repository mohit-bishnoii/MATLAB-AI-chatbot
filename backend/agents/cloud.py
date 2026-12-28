"""Opt-in cloud clients. Do not forward one provider's credentials to another."""

import os
from urllib.parse import urlsplit

import requests


class ProviderError(Exception):
    def __init__(self, message, status=502):
        super().__init__(message)
        self.status = status


def provider():
    name = os.getenv("AI_PROVIDER", "gemini").strip().lower()
    if name not in {"gemini", "groq"}:
        raise ProviderError("Choose gemini or groq for AI_PROVIDER.")
    return name


def configured():
    if provider() == "groq":
        return bool(os.getenv("GROQ_API_KEY"))
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("OLLAMA_MODEL"))


def _post(name, url, key, payload):
    if not key:
        raise ProviderError(f"Set {name.upper()}_API_KEY in backend/.env.")
    try:
        res = requests.post(
            url,
            headers={"Authorization": f"Bearer {key}"},
            json=payload,
            timeout=(4, 30),
            allow_redirects=False,
        )
        if res.status_code == 429:
            raise ProviderError(
                f"{name} quota reached (429). Check your account limits before retrying.",
                429,
            )
        if not 200 <= res.status_code < 300:
            raise ProviderError(
                f"{name} request failed ({res.status_code}). Check your configuration."
            )
        return res.json()
    except requests.Timeout as exc:
        raise ProviderError(f"{name} timed out.", 504) from exc
    except (requests.RequestException, ValueError) as exc:
        raise ProviderError(f"No usable response from {name}.") from exc


def groq(prompt, image, schema):
    content = prompt
    if image:
        uri = f"data:{image['mimeType']};base64,{image['data']}"
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": uri}},
        ]
    model = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_completion_tokens": 1800,
    }
    if model == "qwen/qwen3.8-27b":
        payload["reasoning_effort"] = "none"
    if schema:
        payload["response_format"] = {"type": "json_object"}
    data = _post(
        "Groq",
        "https://api.groq.com/openai/v1/chat/completions",
        os.getenv("GROQ_API_KEY"),
        payload,
    )
    try:
        text = data["choices"][0]["message"]["content"].strip()
        if not text:
            raise ValueError
        return {"answer": text, "contributing_links": [], "model_provider": "Groq"}
    except (KeyError, TypeError, IndexError, AttributeError, ValueError) as exc:
        raise ProviderError("Groq returned no usable answer.") from exc


def tavily(question):
    data = _post(
        "Tavily",
        "https://api.tavily.com/search",
        os.getenv("TAVILY_API_KEY"),
        {
            "query": question,
            "search_depth": "basic",
            "max_results": 5,
            "include_answer": True,
        },
    )
    try:
        answer = data["answer"].strip()
        sources = {}
        for item in data["results"]:
            url = item["url"]
            parsed = urlsplit(url)
            if parsed.scheme == "https" and parsed.hostname and not parsed.username:
                sources[url] = item.get("title") or parsed.hostname
        if not sources or not answer:
            raise ValueError
        return {
            "answer": answer,
            "source_provider": "Tavily",
            "contributing_links": list(sources),
            "source_titles": list(sources.values()),
        }
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ProviderError("Tavily returned no answer with usable sources.") from exc
