"""Google grounding with a direct, explicitly attributed MathWorks lookup on failure."""

import re
from collections import Counter

import requests
from bs4 import BeautifulSoup
from pygments.lexers.matlab import MatlabLexer
from pygments.token import Name

from .gemini import ProviderError, generate

# Common English words that are also builtins. Still accept explicit calls, e.g. help().
AMBIGUOUS = {
    "help",
    "import",
    "release",
    "version",
    "fix",
    "which",
    "web",
    "error",
    "name",
    "open",
    "edit",
    "type",
    "what",
    "is",
    "line",
    "return",
    "input",
    "format",
    "more",
    "path",
    "doc",
    "print",
    "example",
    "function",
    "show",
    "add",
    "use",
}


def named_functions(question):
    lexer = MatlabLexer()
    scores = Counter()
    for match in re.finditer(r"\b([A-Za-z][A-Za-z0-9_]{1,62})\b(\s*\()?", question):
        word, call = match.groups()
        if not call and word.lower() in AMBIGUOUS:
            continue
        if next(lexer.get_tokens(word))[0] == Name.Builtin:
            scores[word] += 10 if call else 1
    return [word for word, _ in scores.most_common(2)]


def lookup(question):
    # The URL is built only from known function names in the current question.
    # Do not pass the conversation, arbitrary URLs or user code to the site.
    for word in named_functions(question):
        url = f"https://www.mathworks.com/help/matlab/ref/{word.lower()}.html"
        try:
            response = requests.get(url, timeout=(12, 15), allow_redirects=False)
        except requests.RequestException:
            continue
        if response.status_code != 200:
            continue
        page = BeautifulSoup(response.content, "html.parser")
        title = page.select_one("h1")
        if not title or title.get_text(strip=True).lower() != word.lower():
            continue
        purpose = page.select_one('[itemprop="purpose"]')
        syntax = page.select_one("code.synopsis")
        if not purpose and not syntax:
            continue
        lines = [f"**MathWorks reference for `{word}`**"]
        if purpose:
            lines.append(purpose.get_text(" ", strip=True))
        release = re.search(
            r"Introduced in (R\d{4}[ab])\b", page.get_text(" ", strip=True)
        )
        if release:
            lines.append("Introduced in " + release[1] + ".")
        if syntax:
            signature = syntax.get_text(strip=True)
            lines.append(f"`{signature}`")
            if (
                "csv" in question.lower()
                and ".csv" in page.get_text().lower()
                and signature.endswith(f"{word}(filename)")
            ):
                lines.append(f"CSV example\n```matlab\n{word}('data.csv')\n```")
        return {
            "answer": "\n\n".join(lines),
            "contributing_links": [url],
            "source_titles": [f"MathWorks · {word}"],
            "source_provider": "MathWorks",
        }
    return None


def search(prompt, question):
    try:
        answer = generate(
            "Use Google Search for this MATLAB question. Verify details with MathWorks documentation when available.\n"
            + prompt,
            web=True,
        )
        answer["source_provider"] = "Google Search"
        return answer
    except ProviderError as exc:
        result = lookup(question)
        if not result:
            raise
        result["notice"] = (
            f"Google Search unavailable. Showing a direct MathWorks lookup. {exc}"
        )
        return result
