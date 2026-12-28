"""Opt-in integration check with an isolated temporary database and a real provider."""

import os
import sys
import uuid
from time import perf_counter

import database
from agents.cloud import configured


def check():
    if sys.argv[1:] != ["--web"] and not configured():
        raise SystemExit("Configure the selected AI provider in backend/.env first.")
    database.client.admin.command("ping")
    name = "chat_smoke_" + uuid.uuid4().hex
    database.db = database.client[name]
    try:
        client = database.app.test_client()
        signup = client.post(
            "/signup", json={"username": "smoke", "password": uuid.uuid4().hex}
        )
        if signup.status_code != 200:
            raise RuntimeError(signup.json)
        uid = signup.json["user_id"]
        client.environ_base["HTTP_AUTHORIZATION"] = "Bearer " + signup.json["token"]
        if any(flag in sys.argv for flag in ("--features", "--web", "--image")):
            from check_features import check_features, check_image, check_web

            if "--features" in sys.argv:
                check_features(client, uid)
            else:
                if "--web" in sys.argv:
                    check_web(client, uid)
                if "--image" in sys.argv:
                    check_image(client, uid)
            return
        cid = client.get("/user/chats/" + uid).json["chats"][0]["chat_id"]
        if "--kalman" in sys.argv:
            from check_features import check_kalman

            check_kalman(client, uid, cid)
            return
        rag_enabled = os.getenv("ENABLE_RAG", "").lower() in ("1", "true", "yes")
        started = perf_counter()
        response = client.post(
            "/ask",
            json={
                "question": "How do I troubleshoot a firewall blocking the Simulink Real-Time target computer connection?"
                if rag_enabled
                else "Why does MATLAB give an error if I use A(0) on a numeric vector?",
                "chat_id": cid,
            },
        )
        print(f"[timing] /ask took {perf_counter() - started:.2f}s")
        if response.status_code != 200:
            raise RuntimeError(response.json)
        answer = response.json["answer"]
        saved = client.get(f"/user/chat/{uid}/{cid}").json["messages"]
        if answer.get("excerpt_only"):
            raise RuntimeError("Expected generated answer, got an excerpt")
        if not answer["answer"] or saved[-1]["answer"] != answer:
            raise RuntimeError("Answer did not round-trip")
        print(answer["answer"])
        if rag_enabled and not any(
            "firewall" in link.lower() for link in answer["contributing_links"]
        ):
            raise RuntimeError(
                "Expected the MathWorks firewall troubleshooting reference"
            )
        if rag_enabled:
            text = answer["answer"].casefold()
            if not (
                ("allow" in text and "matlab" in text)
                or ("public" in text and "private" in text)
            ):
                raise RuntimeError("No documented firewall remedy in the answer")
        print("Live chat and history passed.")
    finally:
        database.client.drop_database(name)


if __name__ == "__main__":
    check()
