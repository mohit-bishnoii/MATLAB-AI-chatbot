def AnswerQnaAgent(answer):
    return {
        "answer": answer["answer"],
        "contributing_links": answer.get("contributing_links") or [],
    }
