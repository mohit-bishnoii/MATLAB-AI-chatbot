"""Stateless Gemini requests. Never attach a different user's conversation."""

import os

import requests


class ProviderError(Exception):
    pass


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
    try:
        response = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": key},
            json=payload,
            timeout=(5, 45),
        )
        response.raise_for_status()
        candidate = response.json()["candidates"][0]
        answer = "".join(
            p.get("text", "")
            for p in candidate["content"]["parts"]
            if not p.get("thought")
        ).strip()
        if not answer:
            raise ValueError()
        chunks = candidate.get("groundingMetadata", {}).get("groundingChunks", [])
        links = [c["web"]["uri"] for c in chunks if c.get("web", {}).get("uri")]
        return {"answer": answer, "contributing_links": list(dict.fromkeys(links))}
    except (
        requests.RequestException,
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        AttributeError,
    ) as exc:
        raise ProviderError(
            "Gemini did not return an answer. Check the API key, model, network and quota."
        ) from exc
