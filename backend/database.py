import os
import secrets
import uuid
from datetime import UTC, datetime
from pathlib import Path

from agents.autocompleteAgent import get_matlab_suggestions
from agents.cloud import configured, provider
from agents.gemini import ProviderError
from agents.imageQueryAgent import generate_query_from_image
from bson import ObjectId
from dotenv import load_dotenv
from flask import Flask, abort, g, jsonify, request
from itsdangerous import BadSignature, URLSafeTimedSerializer
from main import run_qna_workflow
from pymongo import MongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError
from werkzeug.exceptions import HTTPException
from werkzeug.security import check_password_hash, generate_password_hash

load_dotenv(Path(__file__).with_name(".env"))
app = Flask(__name__)
app.config.update(
    MAX_CONTENT_LENGTH=9 * 1024 * 1024,
    SECRET_KEY=os.getenv("SECRET_KEY") or secrets.token_hex(32),
)
client = MongoClient(
    os.getenv("MONGODB_URI") or "mongodb://127.0.0.1:27017",
    serverSelectionTimeoutMS=4000,
    connect=False,
)
db = client["troubleshooter"]


def field(name, limit=100, default=None, strip=True):
    value = g.data.get(name, default)
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        abort(400, f"Invalid or missing {name}.")
    return value.strip() if strip else value


def signer():
    return URLSafeTimedSerializer(app.secret_key, salt="chat-session")


@app.before_request
def authorize():
    g.data = {}
    if request.method == "POST" and request.endpoint != "image_to_query":
        g.data = request.get_json(silent=True)
        if not isinstance(g.data, dict):
            abort(400, "Expected a JSON object.")
    if request.endpoint in (None, "authenticate_user", "signup_user", "health"):
        return
    token = request.headers.get("Authorization", "")
    if not token.startswith("Bearer "):
        abort(401)
    try:
        g.uid, g.admin = signer().loads(token[7:], max_age=28800)
    except BadSignature:
        abort(401)
    if (
        request.endpoint in {"users", "logs", "add_qna", "get_answer", "get_qna"}
        and not g.admin
    ):
        abort(403)
    uid = (request.view_args or {}).get("user_id", g.data.get("user_id", g.uid))
    if not g.admin and uid != g.uid:
        abort(403)


@app.errorhandler(HTTPException)
def http_error(exc):
    return jsonify(error=exc.description, message=exc.description), exc.code


@app.errorhandler(PyMongoError)
def database_error(exc):
    return jsonify(error="Database unavailable. Check MongoDB and its indexes."), 503


@app.errorhandler(ProviderError)
def ai_error(exc):
    return jsonify(error=str(exc)), exc.status


@app.get("/health")
def health():
    db.command("ping")
    return jsonify(
        database="ok",
        ai_provider=provider(),
        ai_configured=configured(),
        gemini_configured=bool(os.getenv("GEMINI_API_KEY")),
    )


def session(uid, admin=False):
    return jsonify(
        status="success",
        user_id=uid,
        is_admin=admin,
        token=signer().dumps([uid, admin]),
    )


def new_chat(name="Welcome Chat"):
    return {"chat_id": str(uuid.uuid4()), "chat_name": name, "messages": []}


def ensure_history(uid):
    db.user.update_one(
        {"user_id": uid}, {"$setOnInsert": {"chat_history": [new_chat()]}}, upsert=True
    )


@app.post("/signup")
def signup_user():
    name = field("username")
    password = field("password", 1024, strip=False)
    uid = str(uuid.uuid4())
    db.user_credentials.create_index("username", unique=True)
    db.user.create_index("user_id", unique=True)
    try:
        db.user_credentials.insert_one(
            {
                "username": name,
                "user_id": uid,
                "password_hash": generate_password_hash(password),
            }
        )
    except DuplicateKeyError:
        abort(409, "Username already exists.")
    ensure_history(uid)
    return session(uid)


@app.post("/auth")
def authenticate_user():
    name = field("username")
    password = field("password", 1024, strip=False)
    if g.data.get("admin") is True:
        secret = os.getenv("ADMIN_PASSWORD")
        if (
            secret
            and name == os.getenv("ADMIN_USERNAME")
            and secrets.compare_digest(password.encode(), secret.encode())
        ):
            return session("admin", True)
        abort(401, "Invalid admin credentials.")
    user = db.user_credentials.find_one({"username": name})
    if not user:
        abort(401, "Invalid credentials.")
    if user.get("password_hash"):
        valid = check_password_hash(user["password_hash"], password)
    else:
        valid = isinstance(user.get("password"), str) and secrets.compare_digest(
            password.encode(), user["password"].encode()
        )
        if valid:
            db.user_credentials.update_one(
                {"_id": user["_id"]},
                {
                    "$set": {"password_hash": generate_password_hash(password)},
                    "$unset": {"password": ""},
                },
            )
    if not valid:
        abort(401, "Invalid credentials.")
    ensure_history(user["user_id"])
    return session(user["user_id"])


def history(uid):
    return db.user.find_one(
        {"user_id": uid}, {"_id": 0, "chat_history": 1, "user_id": 1}
    )


def find_chat(uid, cid):
    doc = db.user.find_one(
        {"user_id": uid},
        {"_id": 0, "chat_history": {"$elemMatch": {"chat_id": cid}}},
    )
    if doc and doc.get("chat_history"):
        return doc["chat_history"][0]
    abort(404, "Chat not found.")


@app.get("/user/chats/<user_id>")
def chats(user_id):
    # Streamlit refreshes the sidebar on each interaction. Omit message bodies.
    doc = db.user.find_one(
        {"user_id": user_id},
        {"_id": 0, "chat_history.chat_id": 1, "chat_history.chat_name": 1},
    )
    return jsonify(
        chats=[
            {"chat_id": c["chat_id"], "chat_name": c.get("chat_name", "Chat")}
            for c in (doc or {}).get("chat_history", [])
            if c.get("chat_id")
        ]
    )


@app.get("/user/chat/<user_id>/<chat_id>")
def get_chat(user_id, chat_id):
    return jsonify(find_chat(user_id, chat_id))


@app.post("/create-chat")
def create_chat():
    chat = new_chat(field("chat_name", default="Welcome Chat"))
    if not db.user.update_one(
        {"user_id": g.uid}, {"$push": {"chat_history": chat}}
    ).matched_count:
        abort(404)
    return jsonify(chat)


@app.post("/delete-chat")
def delete_chat():
    if not db.user.update_one(
        {"user_id": g.uid}, {"$pull": {"chat_history": {"chat_id": field("chat_id")}}}
    ).modified_count:
        abort(404, "Chat not found.")
    return jsonify(status="success")


@app.post("/ask")
def ask_question():
    question = field("question", 16000)
    cid = field("chat_id")
    mode = field("mode", default="MATLAB Troubleshooting")
    if mode not in ("Web Search", "MATLAB Troubleshooting"):
        abort(400, "Unknown mode.")
    chat = find_chat(g.uid, cid)
    answer = run_qna_workflow(question, chat.get("messages", []), mode)
    qid = str(uuid.uuid4())
    entry = {
        "ques_id": qid,
        "question": question,
        "answer": answer,
        "mode": mode,
        "timestamp": datetime.now(UTC),
    }
    result = db.user.update_one(
        {"user_id": g.uid, "chat_history": {"$elemMatch": {"chat_id": cid}}},
        {"$push": {"chat_history.$.messages": entry}},
    )
    if not result.matched_count:
        abort(404, "Chat was deleted.")
    return jsonify(status="success", answer=answer, questionId=qid)


@app.get("/history/<user_id>")
@app.get("/hist/<user_id>")
def get_history(user_id):
    doc = history(user_id)
    return jsonify([doc] if doc else [])


@app.get("/user/questions/<user_id>")
def questions(user_id):
    return jsonify(
        user_id=user_id,
        questions=[
            m["question"]
            for c in (history(user_id) or {}).get("chat_history", [])
            for m in c.get("messages", [])
            if "question" in m
        ],
    )


@app.get("/admin/users")
def users():
    return jsonify(
        users=list(
            db.user_credentials.find({}, {"_id": 0, "user_id": 1, "username": 1})
        )
    )


@app.get("/admin/raw_logs")
def logs():
    return jsonify(list(db.user.find({}, {"_id": 0, "user_id": 1, "chat_history": 1})))


@app.get("/qna/<ques_id>")
def get_qna(ques_id):
    return jsonify(db.qna.find_one({"ques_id": ques_id}, {"_id": 0}) or abort(404))


@app.get("/get-answer")
def get_answer():
    oid = request.args.get("objectId")
    if not ObjectId.is_valid(oid):
        abort(400, "Invalid objectId.")
    return jsonify(db.qna.find_one({"_id": ObjectId(oid)}, {"_id": 0}) or abort(404))


@app.post("/add-qna")
def add_qna():
    answer = g.data.get("answer")
    if not isinstance(answer, (dict, str)) or not answer:
        abort(400)
    qid = str(uuid.uuid4())
    result = db.qna.insert_one(
        {"question": field("question", 16000), "answer": answer, "ques_id": qid}
    )
    return jsonify(objectId=str(result.inserted_id), ques_id=qid), 201


@app.get("/suggest")
def suggest():
    query = request.args.get("q", "").strip()
    if len(query) > 500:
        abort(400)
    return jsonify(suggestions=get_matlab_suggestions(query) if query else [])


@app.post("/image-to-query")
def image_to_query():
    if "file" not in request.files:
        abort(400, "Image required.")
    try:
        return jsonify(query=generate_query_from_image(request.files["file"].read()))
    except ValueError as exc:
        abort(400, str(exc))


if __name__ == "__main__":
    app.run(threaded=True, port=int(os.getenv("PORT", "5000")))
