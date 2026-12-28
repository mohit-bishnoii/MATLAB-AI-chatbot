from typing import TypedDict

from agents.answerQnaAgent import AnswerQnaAgent
from agents.answerRagAgent import AnswerRagAgent
from agents.qnaDbAgents import QuestionFinderAgent
from agents.web_search import search
from langgraph.graph import END, START, StateGraph


class State(TypedDict, total=False):
    question: str
    prompt: str
    cached: dict | None
    mode: str
    result: dict


def route(state):
    if state["mode"] == "Web Search":
        return "web"
    if state["cached"]:
        return "reuse"
    # The user already selected the mode. Handle scope in the answer itself.
    return "matlab"


workflow = StateGraph(State)
workflow.add_conditional_edges(START, route, ["web", "reuse", "matlab"])
workflow.add_node("web", lambda s: {"result": search(s["prompt"], s["question"])})
workflow.add_node("reuse", lambda s: {"result": AnswerQnaAgent(s["cached"])})
workflow.add_node(
    "matlab", lambda s: {"result": AnswerRagAgent(s["prompt"], question=s["question"])}
)
for node in ("web", "reuse", "matlab"):
    workflow.add_edge(node, END)
app = workflow.compile()


def run_qna_workflow(query, history=(), mode="MATLAB Troubleshooting"):
    turns = []
    for turn in history[-3:]:
        if turn.get("mode", mode) != mode:
            continue
        answer = turn.get("answer", "")
        if isinstance(answer, dict):
            answer = answer.get("answer", "")
        turns.append(
            f"User: {turn.get('question', '')[:700]}\nAssistant: {str(answer)[:1300]}"
        )
    prompt = "\n".join([*turns, "Current question: " + query])
    cached = (
        QuestionFinderAgent(query, history[-1:])
        if len(query) >= 20 and history and history[-1].get("mode") == mode
        else None
    )
    return app.invoke(
        {"question": query, "prompt": prompt, "mode": mode, "cached": cached}
    )["result"]
