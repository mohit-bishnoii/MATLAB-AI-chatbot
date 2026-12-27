"""Key-free, exact-title encyclopedia overviews requested in Web Search mode."""

import os
import re
from urllib.parse import quote

import requests

# Send a short public topic only. Don't forward the chat, arbitrary code or URLs.
OVERVIEW = re.compile(
    r"(?:(?:(?:can|could|would) (?:you|u) )?(?:please )?"
    r"(?:tell me (?:a bit |something )?about|give me an overview of|explain)"
    r"|what is|who is|who was|what's|who's)\s+"
    r"([\w][\w '&()-]{1,89}?)(?:\s+about)?[?!.]*",
    re.IGNORECASE,
)
SKIP = re.compile(
    r"\b(?:matlab|simulink|speedgoat|latest|today|yesterday|tomorrow|recent|current|"
    r"currently|now|news|weather|price|score|my|your|this|that|it|he|she|they)\b",
    re.IGNORECASE,
)


def overview(question):
    if os.getenv("WIKIPEDIA_ENABLED", "true").lower() in ("0", "false", "no"):
        return None
    match = OVERVIEW.fullmatch(question.strip())
    if not match:
        return None
    topic = match[1].strip()
    if SKIP.search(topic) or len(topic.split()) > 9 or "_" in topic:
        return None
    # MediaWiki normalizes the first letter but the rest of a title is case-sensitive.
    titles = list(dict.fromkeys([topic, topic.title()]))
    try:
        response = requests.get(
            "https://en.wikipedia.org/w/api.php",
            headers={
                "User-Agent": "MATLAB-AI-chatbot/1.0 (https://github.com/mohit-bishnoii/MATLAB-AI-chatbot)"
            },
            params={
                "action": "query",
                "format": "json",
                "formatversion": 2,
                "titles": "|".join(titles),
                "redirects": 1,
                "prop": "extracts|pageprops",
                "ppprop": "disambiguation",
                "exintro": 1,
                "explaintext": 1,
                "exlimit": 2,
            },
            timeout=(3, 5),
            allow_redirects=False,
        )
        response.raise_for_status()
        pages = response.json()["query"]["pages"]
        for page in pages:
            title = page["title"]
            intro = page.get("extract", "").strip()
            if (
                not intro
                or page.get("ns") != 0
                or "disambiguation" in page.get("pageprops", {})
                or title.casefold() != topic.casefold()
            ):
                continue
            excerpt = intro.split("\n")[0]
            if len(excerpt) > 1200:
                excerpt = excerpt[:1200].rsplit(" ", 1)[0] + "…"
            url = "https://en.wikipedia.org/wiki/" + quote(
                title.replace(" ", "_"), safe=""
            )
            return {
                "answer": excerpt,
                "source_provider": "Wikipedia",
                "notice": "Opening excerpt from Wikipedia (CC BY-SA). Follow the article link for context and contributors.",
                "contributing_links": [url],
                "source_titles": ["Wikipedia · " + title],
            }
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError):
        pass
    return None
