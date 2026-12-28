"""Live image and Google grounding checks. Keep screenshots, keys and URLs out of logs."""

from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image


def error_window():
    # Only the Simulink window, excluding browser chrome and previous chat names.
    screenshot = (
        Path(__file__).resolve().parents[1]
        / "results/13th query - image based/Screenshot from 2025-05-04 14-23-21.png"
    )
    data = BytesIO()
    with Image.open(screenshot) as image:
        image.crop((773, 619, 1477, 1080)).save(data, format="PNG")
    data.seek(0)
    return data


def require_ok(response):
    if response.status_code != 200:
        raise RuntimeError(
            f"{response.request.path} failed ({response.status_code}): {response.json.get('error')}"
        )
    return response.json


def ask(client, uid, question, mode):
    cid = require_ok(client.post("/create-chat", json={"chat_name": mode}))["chat_id"]
    body = require_ok(
        client.post("/ask", json={"chat_id": cid, "mode": mode, "question": question})
    )
    saved = require_ok(client.get(f"/user/chat/{uid}/{cid}"))["messages"]
    if len(saved) != 1 or any(
        saved[0][k] != v
        for k, v in {
            "mode": mode,
            "question": question,
            "answer": body["answer"],
            "ques_id": body["questionId"],
        }.items()
    ):
        raise RuntimeError(f"{mode} did not round-trip through MongoDB")
    return body["answer"]


def check_image(client, uid):
    upload = client.post(
        "/image-to-query", data={"file": (error_window(), "error.png")}
    )
    query = require_ok(upload)["query"]
    print("Extracted question:", query[:400])
    if "TargetPC1" not in query or "connect" not in query.lower():
        raise RuntimeError(
            "Image query missed the target identifier or connection failure"
        )
    answer = ask(client, uid, query, "MATLAB Troubleshooting")
    text = answer["answer"].lower()
    print("Image answer:", answer["answer"][:550])
    if "target" not in text or not any(
        x in text for x in ("network", "firewall", "ethernet", "ping", "ip address")
    ):
        raise RuntimeError("Expected a specific target connection diagnostic")
    print("Image extraction, troubleshooting and saved history passed.")


def check_web(client, uid):
    query = "Look up the MathWorks readmatrix function reference. Which MATLAB release introduced readmatrix? Verify its Version History and give a CSV import example."
    answer = ask(client, uid, query, "Web Search")
    text = answer["answer"].lower()
    hosts = [
        urlsplit(x).hostname
        for x in answer["contributing_links"]
        if x.startswith("https://")
    ]
    print("Search provider:", answer["source_provider"], answer.get("notice", ""))
    print("Web answer:", answer["answer"][:450])
    print("Grounded source hosts:", hosts)
    if not any(hosts) or not all(x in text for x in ("r2019a", "readmatrix(", ".csv")):
        raise RuntimeError("Expected a grounded readmatrix release and CSV example")
    if answer["source_provider"] != "MathWorks" or hosts != ["www.mathworks.com"]:
        raise RuntimeError("Expected a direct MathWorks function reference")
    print("Live lookup, correct release, CSV example and saved history passed.")
    topic = ask(
        client, uid, "How do I plot two y axes on a chart in MATLAB?", "Web Search"
    )
    if (
        topic["source_provider"] != "MathWorks"
        or "yyaxis" not in topic["answer"].lower()
        or not any(
            link.endswith("/plotting-with-two-y-axes.html")
            for link in topic["contributing_links"]
        )
    ):
        raise RuntimeError("Expected the MathWorks two-axis plotting guide and yyaxis")
    print("Live topic lookup and saved source passed.")
    overview = ask(client, uid, "can u tell me about one piece", "Web Search")
    if (
        overview["source_provider"] != "Wikipedia"
        or "manga" not in overview["answer"].casefold()
        or overview["contributing_links"] != ["https://en.wikipedia.org/wiki/One_Piece"]
    ):
        raise RuntimeError("Expected a sourced overview of One Piece")
    print("Live One Piece overview and saved source passed.")


def check_features(client, uid):
    failures = []
    for check in (check_image, check_web):
        try:
            check(client, uid)
        except (RuntimeError, KeyError, ValueError) as exc:
            failures.append(f"{check.__name__}: {exc}")
    if failures:
        raise RuntimeError(" | ".join(failures))


def check_kalman(client, uid, cid):
    """Replay the real topic and mode switch in one chat on a cold process."""
    from time import perf_counter

    def submit(question, mode):
        return require_ok(
            client.post(
                "/ask", json={"question": question, "mode": mode, "chat_id": cid}
            )
        )["answer"]

    for question, source in [
        ("can u tell me about one piece", "Wikipedia"),
        ("Which MATLAB release introduced readmatrix?", "MathWorks"),
    ]:
        if submit(question, "Web Search")["source_provider"] != source:
            raise RuntimeError("Expected direct source before mode switch")
    start = perf_counter()
    answer = submit(
        "How do I implement a Kalman filter in MATLAB?", "MATLAB Troubleshooting"
    )
    print(f"[timing] Kalman /ask took {perf_counter() - start:.2f}s")
    print("Kalman source links", answer["contributing_links"])
    print(answer["answer"])
    text = answer["answer"].lower()
    if (
        "kalman" not in text
        or "```" not in text
        or "=" not in text
        or "one piece" in text
        or "readmatrix" in text
        or answer.get("excerpt_only")
        or not any(
            x.endswith("/kalman-filtering.html") for x in answer["contributing_links"]
        )
    ):
        raise RuntimeError(
            "Expected a cited Kalman implementation without unrelated context"
        )
    messages = require_ok(client.get(f"/user/chat/{uid}/{cid}"))["messages"]
    if len(messages) != 3 or messages[-1]["answer"] != answer:
        raise RuntimeError("Mode switch failed to preserve all three answers")
    print("Live Kalman implementation, citation and saved history passed.")
