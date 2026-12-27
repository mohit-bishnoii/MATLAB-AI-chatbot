import io

import database as d
import pytest
from PIL import Image
from werkzeug.security import check_password_hash


def signup(name="reader"):
    client = d.app.test_client()
    response = client.post("/signup", json={"username": name, "password": "test"})
    assert response.status_code == 200
    uid = response.json["user_id"]
    client.environ_base["HTTP_AUTHORIZATION"] = "Bearer " + response.json["token"]
    cid = client.get("/user/chats/" + uid).json["chats"][0]["chat_id"]
    return client, uid, cid


def test_registration():
    client, uid, _ = signup()
    record = d.db.user_credentials.find_one({"user_id": uid})
    assert "password" not in record and check_password_hash(
        record["password_hash"], "test"
    )
    assert (
        client.post(
            "/signup", json={"username": "reader", "password": "other"}
        ).status_code
        == 409
    )
    assert (
        client.post(
            "/auth", json={"username": "reader", "password": "wrong"}
        ).status_code
        == 401
    )


def test_legacy_migration():
    d.db.user_credentials.insert_one(
        {"username": "test", "password": "old", "user_id": "existing"}
    )
    r = d.app.test_client().post("/auth", json={"username": "test", "password": "old"})
    assert r.json["user_id"] == "existing"
    assert "password" not in d.db.user_credentials.find_one()
    assert d.db.user.find_one()["chat_history"]


@pytest.mark.parametrize(
    "body",
    [
        [],
        None,
        {"username": {"$ne": None}, "password": "x"},
        {"username": "reader", "password": ["x"]},
    ],
)
def test_bad_credentials(body):
    assert d.app.test_client().post("/auth", json=body).status_code == 400


def test_permissions():
    a, uid, cid = signup()
    b, _, _ = signup("other")
    for url in [
        "/admin/users",
        "/admin/raw_logs",
        "/get-answer",
        "/qna/test",
        "/hist/" + uid,
        "/history/" + uid,
        "/user/chat/" + uid + "/" + cid,
        "/user/questions/" + uid,
    ]:
        assert d.app.test_client().get(url).status_code == 401
        assert b.get(url).status_code == 403
    assert (
        b.post("/delete-chat", json={"user_id": uid, "chat_id": cid}).status_code == 403
    )
    assert b.post("/ask", json={"chat_id": cid, "question": "other"}).status_code == 404
    assert a.post("/delete-chat", json={"chat_id": {"$ne": None}}).status_code == 400
    assert a.get("/user/chat/" + uid + "/" + cid).status_code == 200


def test_context_and_web(model):
    client, uid, cid = signup()

    def ask(chat, query, mode="MATLAB Troubleshooting"):
        r = client.post("/ask", json={"chat_id": chat, "question": query, "mode": mode})
        assert r.status_code == 200
        assert r.json["answer"]["answer"] == "Use MyVar(1)"

    q = "Help fix MyVar in MATLAB"
    ask(cid, q)
    ask(cid, q)
    assert len(model) == 2
    ask(cid, "What next?")
    assert q in model[-1]["contents"][0]["parts"][0]["text"]
    other = client.post("/create-chat", json={}).json["chat_id"]
    ask(other, "Help", "Web Search")
    assert model[-1]["tools"] == [{"google_search": {}}]
    assert q not in str(model[-1])
    assert client.get("/user/questions/" + uid).json["questions"] == [
        q,
        q,
        "What next?",
        "Help",
    ]
    assert client.post("/delete-chat", json={"chat_id": cid}).status_code == 200
    assert client.get("/user/questions/" + uid).json["questions"] == ["Help"]


def test_upstream_error(monkeypatch):
    client, uid, cid = signup()
    monkeypatch.delenv("GEMINI_API_KEY")
    r = client.post("/ask", json={"chat_id": cid, "question": "Help"})
    assert r.status_code == 502 and "GEMINI_API_KEY" in r.json["error"]
    assert not client.get("/user/questions/" + uid).json["questions"]


def test_image_and_suggestions(model):
    client, _, _ = signup()
    assert (
        client.post(
            "/image-to-query", data={"file": (io.BytesIO(b"bad"), "test.png")}
        ).status_code
        == 400
    )
    data = io.BytesIO()
    Image.new("RGB", (4, 4)).save(data, "PNG")
    data.seek(0)
    assert (
        client.post("/image-to-query", data={"file": (data, "test.png")}).json["query"]
        == "Use MyVar(1)"
    )
    assert model[-1]["contents"][0]["parts"][1]["inlineData"]["mimeType"] == "image/png"
    assert client.get("/suggest?q=Use").json["suggestions"] == ["Use MyVar(1)"]


def test_admin():
    c = d.app.test_client()
    r = c.post(
        "/auth", json={"admin": True, "username": "root", "password": "localtest"}
    )
    c.environ_base["HTTP_AUTHORIZATION"] = "Bearer " + r.json["token"]
    assert c.get("/get-answer?objectId=bad").status_code == 400
    result = c.post("/add-qna", json={"question": "help", "answer": "ok"}).json
    assert c.get("/get-answer?objectId=" + result["objectId"]).json["answer"] == "ok"
    assert c.get("/qna/" + result["ques_id"]).json["answer"] == "ok"


def test_smoke_cleanup(model, monkeypatch):
    import mongomock
    import smoke

    mongo = mongomock.MongoClient()
    monkeypatch.setattr(d, "client", mongo)
    smoke.check()
    assert not mongo.list_database_names()


@pytest.mark.parametrize("code,expected", [(429, 429), (503, 503), (403, 502)])
def test_redacted_provider_failure(monkeypatch, code, expected):
    import requests
    from agents import gemini

    c, uid, cid = signup()
    response = requests.Response()
    response.status_code = code
    response._content = b"private diagnostic"
    monkeypatch.setattr(requests, "post", lambda *a, **kw: response)
    monkeypatch.setattr(gemini.time, "sleep", lambda seconds: None)
    result = c.post(
        "/ask", json={"chat_id": cid, "question": "search", "mode": "Web Search"}
    )
    assert result.status_code == expected
    assert str(code) in result.json["error"] and "private" not in result.json["error"]
    assert c.get("/user/questions/" + uid).json["questions"] == []


def test_web_requires_grounding_and_retries_short_limit(monkeypatch):
    import requests
    from agents import gemini

    delays = []
    limit = requests.Response()
    limit.status_code = 429
    limit.headers["Retry-After"] = "3"
    ok = requests.Response()
    ok.status_code = 200
    ok._content = b'{"candidates":[{"content":{"parts":[{"text":"Unverified"}]}}]}'
    responses = iter([limit, ok])
    monkeypatch.setattr(requests, "post", lambda *a, **kw: next(responses))
    monkeypatch.setattr(gemini.time, "sleep", delays.append)
    with pytest.raises(gemini.ProviderError, match="no verifiable sources"):
        gemini.generate("search", web=True)
    assert delays == [3]


def test_quota_metadata_is_redacted():
    from unittest.mock import Mock

    from agents.gemini import quota_info

    response = Mock()
    response.json.return_value = {
        "error": {
            "message": "private",
            "details": [
                {"violations": [{"quotaId": "RequestsPerMinutePerProject"}]},
                {
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "32.1s",
                },
            ],
        }
    }
    assert quota_info(response) == ("per-minute", 33)


def test_direct_reference_on_quota(monkeypatch):
    import requests
    from agents import web_search

    def unavailable(*a, **kw):
        raise web_search.ProviderError("Limit (429)", 429)

    def fetch(url, **kw):
        assert url == "https://www.mathworks.com/help/matlab/ref/readtable.html"
        assert kw["allow_redirects"] is False
        response = requests.Response()
        response.status_code = 200
        response._content = b'<h1>readtable</h1><p itemprop="purpose">Read table</p><code class="synopsis">T = readtable(filename)</code><p>.csv</p><strong>Introduced in R2013b</strong>'
        return response

    monkeypatch.setattr(web_search, "generate", unavailable)
    monkeypatch.setattr(requests, "get", fetch)
    result = web_search.search(
        "previous question about plot", "When was readtable introduced? CSV example"
    )
    assert result["source_provider"] == "MathWorks"
    assert "429" in result["notice"]
    assert "R2013b" in result["answer"] and "readtable('data.csv')" in result["answer"]
    with pytest.raises(web_search.ProviderError):
        web_search.search("readtable", "https://example.org")
