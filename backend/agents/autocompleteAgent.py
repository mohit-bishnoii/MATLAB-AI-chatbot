import re

from .gemini import generate


def get_matlab_suggestions(query):
    answer = generate(
        f"Complete this MATLAB query three ways. Start each line with the exact prefix, no bullets or commentary. Prefix: {query}"
    )["answer"]
    options = [
        re.sub(r"^\s*(?:[-*•]|\d+[.)])?\s*", "", line).strip()
        for line in re.split(r"[$\n]", answer)
    ]
    return list(
        dict.fromkeys(s for s in options if s.casefold().startswith(query.casefold()))
    )[:3]
