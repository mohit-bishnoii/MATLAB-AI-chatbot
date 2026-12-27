"""Reuse only answers belonging to the active conversation."""


def QuestionFinderAgent(query, history):
    # MATLAB identifiers are case sensitive. Avoid fuzzy hits on unrelated code.
    for turn in reversed(history):
        if turn.get("question") == query:
            answer = turn.get("answer")
            if (
                isinstance(answer, dict)
                and answer.get("answer")
                and not answer.get("excerpt_only")
                and not answer["answer"].startswith("❌")
            ):
                return answer
    return None
