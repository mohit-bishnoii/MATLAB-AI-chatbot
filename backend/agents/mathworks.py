"""Rank local MathWorks paths. Fetch only public documentation, never a supplied URL."""

import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import monotonic

import requests
from bs4 import BeautifulSoup

ROOT = "https://www.mathworks.com/help/"
PATHS = Path(__file__).with_name("mathworks_paths.txt").read_text().splitlines()
FUNCTIONS = {}
for path in PATHS:
    if path.startswith("matlab/ref/"):
        FUNCTIONS[path[:-5].split("/")[-1].split(".")[-1].lower()] = path

STOP = {
    "a",
    "an",
    "and",
    "are",
    "at",
    "by",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "into",
    "is",
    "it",
    "matlab",
    "of",
    "on",
    "or",
    "the",
    "to",
    "using",
    "with",
    "what",
    "when",
    "why",
    "can",
    "get",
    "help",
    "my",
    "use",
    "about",
    "this",
    "that",
    "not",
}
ALIASES = {
    "axes": "axis",
    "charts": "plot",
    "chart": "plot",
    "graph": "plot",
    "filtering": "filter",
    "plotting": "plot",
    "indexing": "index",
    "indices": "index",
    "subscript": "index",
    "matrices": "matrix",
    "dimensions": "size",
    "dimension": "size",
    "incompatible": "compatible",
    "connecting": "connect",
    "connection": "connect",
    "communication": "connect",
    "excel": "spreadsheet",
    "csv": "text",
    "reading": "read",
    "importing": "import",
    "dual": "two",
    "2": "two",
    "choose": "select",
    "choosing": "select",
    "troubleshooting": "troubleshoot",
    "fix": "resolve",
    "files": "file",
}


def terms(text):
    words = set()
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOP:
            continue
        word = ALIASES.get(word, word)
        if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "is")):
            word = word[:-1]
        words.add(word)
    return words


TOPICS = {p: terms(p.split("/")[-1][:-5]) for p in PATHS if "/ref/" not in p}
FREQ = Counter(term for words in TOPICS.values() for term in words)
WEIGHTS = {word: math.log(1 + len(TOPICS) / count) for word, count in FREQ.items()}


def topics(question):
    query = terms(question)
    if "firewall" in query:
        query.add("connect")
    if "index" in query and query.intersection(
        {"bound", "exceed", "positive", "integer", "invalid"}
    ):
        query.add("array")
    if "size" in query and "compatible" in query:
        query.add("array")
    scores = {}
    for path, words in TOPICS.items():
        shared = words & query
        if len(shared) < 2 and not (
            len(words) == 1 and shared == words and len(query) <= 3
        ):
            continue
        # Prefer several distinctive matches in a short page title.
        score = sum(WEIGHTS[w] for w in shared) / math.sqrt(len(words))
        if "simulink" in query and path.startswith(("simulink/", "slrealtime/")):
            score *= 1.2
        scores[path] = score * (1 + len(shared) / len(words))
    return sorted(scores, key=scores.get, reverse=True)[:2]


@lru_cache(maxsize=48)
def _download(path, window):
    if (
        not re.fullmatch(r"[a-zA-Z0-9_./-]+\.html", path)
        or ".." in path
        or path.startswith("/")
    ):
        raise ValueError("Invalid documentation path")
    response = requests.get(ROOT + path, timeout=(12, 15), allow_redirects=False)
    if response.status_code != 200 or not response.content:
        raise requests.RequestException("Documentation unavailable")
    return response.content


def page(path):
    try:
        raw = _download(path, int(monotonic() // 900))
    except requests.RequestException:
        return None
    return BeautifulSoup(raw, "html.parser")


def excerpts(doc, question):
    """Keep paragraphs near the query and include short, adjacent code examples."""
    query = terms(question)
    sections = []
    heading = ""
    for node in doc.select("section h2, section h3, section p, section pre"):
        if node.name in ("h2", "h3"):
            heading = node.get_text(" ", strip=True)
            continue
        if node.name == "pre":
            if sections and not node.find_parent(class_="codeoutput"):
                code = node.get_text().strip()
                if code and len(code) < 500:
                    sections[-1][1] += f"\n```matlab\n{code}\n```"
            continue
        text = " ".join(node.get_text(" ", strip=True).split())
        if len(text) < 25:
            continue
        score = len(query & terms(heading + " " + text))
        if "workaround" in heading.lower() or "solution" in heading.lower():
            score += 2
        sections.append([score, text[:800]])
    best = sorted(range(len(sections)), key=lambda i: -sections[i][0])[:5]
    return [sections[i][1][:1500] for i in sorted(best)]
