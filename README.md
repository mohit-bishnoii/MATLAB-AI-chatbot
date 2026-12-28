# MATLAB Troubleshooting Chatbot

[Step-by-step setup, code walkthrough, data flow and verification](GUIDE.md)

The Streamlit client talks to Flask. MongoDB stores accounts and conversations.
LangGraph handles chat reuse, documentation retrieval and web searches.
Only same-mode entries among the three most recent turns in the active chat are used for context. An immediate repeat of the same long question in
troubleshooting mode can reuse that chat’s last answer. The old shared qnaDB
index is no longer used.

## Run locally

Use Python 3.12 and a running MongoDB server or an Atlas connection.
From a checkout of this branch, in the repository root, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n backend/.env.example backend/.env
```

For generated answers, set GEMINI_API_KEY or configure Ollama as described below. Adjust MONGODB_URI if needed.
Choose a GEMINI_MODEL available to your key that supports generateContent and images. Google Search is optional. Set SECRET_KEY to a random private value shared
across workers. Without it, sessions expire on server restart. Set both
ADMIN_USERNAME and ADMIN_PASSWORD to enable admin login. Never commit .env.
The app uses the troubleshooter database and creates unique username and user
ID indexes on signup. Resolve any duplicate records before upgrading.

Start the API and UI in separate terminals from the repository root.

```bash
.venv/bin/python backend/database.py
```

```bash
.venv/bin/python -m streamlit run frontend/app.py
```

Open http://localhost:8501 and sign up. Check http://127.0.0.1:5000/health
for database connectivity and key presence. For another port, set PORT in
backend/.env and export BACKEND_URL in the Streamlit shell.
Use HTTPS if deploying beyond localhost. The built-in Flask server is for development.

## Choosing a cloud provider

The default remains Gemini. To switch to [Groq](https://console.groq.com/keys), add the following settings in backend/.env and restart Flask. Keep real keys out of Git. No new Python packages are required.

```dotenv
AI_PROVIDER=groq
GROQ_API_KEY=
GROQ_MODEL=qwen/qwen3.8-27b
TAVILY_API_KEY=
RAG_SEARCH=lexical
RAG_EXPAND_QUERIES=false
```

Fill in GROQ_API_KEY to send model requests including screenshots to Groq. With this selection the app does not send requests to Gemini. If you want broader web results beyond direct public references, fill in [TAVILY_API_KEY](https://app.tavily.com/). When configured, Tavily receives unmatched web questions and supplies an answer and sources in place of Google grounding. Each service has its own quota. Check `ai_provider` and `ai_configured` on /health. These fields show settings only. Verify with `python backend/smoke.py --kalman` and `python backend/smoke.py --image` from an activated environment with retrieval and MongoDB enabled.

## Using the app without a Gemini key

- In Web Search, try `readmatrix` or `Tell me about One Piece`. The app can show live MathWorks references and short Wikipedia overviews with source links. General Google results require Gemini with available search quota.
- For generated answers and screenshot recognition, install [Ollama](https://ollama.com/download/mac), open the app, then run `ollama pull gemma3:4b`. Set `OLLAMA_MODEL=gemma3:4b` in backend/.env and restart Flask. Leave `GEMINI_API_KEY=` blank and unset it in your shell to use only Ollama for generation. Web Search still contacts external sites.
- With both configured, Gemini is tried first. For non-search generation, Ollama can take over on a rate limit, timeout or temporary provider outage. The local model can be slower and answer differently. Use a vision-capable model for screenshots.
- Set `WIKIPEDIA_ENABLED=false` to disable external encyclopedia lookups. Include the subject in each general web question.

## Features and data

- MATLAB Troubleshooting uses Gemini by default. Enable documentation retrieval below for local citations.
- Web Search can check MathWorks references, Wikipedia overviews and MathWorks topic guides. Try “How do I plot two y axes?” without a Google Search quota. Google remains a fallback for unmatched requests.
- Image troubleshooting sends a PNG or JPEG to the configured vision model and submits the extracted question to the selected chat.
- Autocomplete runs on demand. Chat history and answers persist in MongoDB. Admins can export sensitive logs, so restrict that role.
- Sessions last eight hours. Reloading Streamlit can require login. External API clients must send the token from /auth or /signup as an Authorization bearer token. Admin login uses /auth with admin set to true. The legacy Q&A endpoints are admin-only.
- Existing plaintext passwords migrate on successful login. Back up data before upgrading and rotate any credentials previously shared or exposed. Old inactive accounts still need migration or reset.

## Optional documentation retrieval

```bash
.venv/bin/python -m pip install -r requirements-rag.txt
```

Set ENABLE_RAG=true and restart Flask. A distinctive match to a bundled article
can use its text directly. Other questions use an in-memory term index over the bundled passages. The default uses one model generation per fresh text answer, excluding provider retries. Set RAG_SEARCH=vector to opt into semantic retrieval or RAG_EXPAND_QUERIES=true for additional model-generated searches.
If no supporting passage is identified, the app labels model guidance and omits source links.
Chat messages never update the documentation index.
The first vector search downloads
BAAI/bge-base-en-v1.5 and uses CPU. Allow time and disk space for PyTorch
and model files. The bundled FAISS data covers a subset of MathWorks
documentation, with an emphasis on Simulink Real-Time. Each bundled file is checked against its Git blob ID before use. Only use trusted indexes because metadata uses pickle.
To build a separate local index from MathWorks documentation, run
`python backend/agents/scrapingAgent.py` with the environment active, then
set RAG_INDEX=local and restart. The original files stay untouched.

## Verification

```bash
.venv/bin/python -m pip install -r requirements-test.txt
.venv/bin/python -m pytest -q
```

Tests run without credentials, with mongomock and simulated Gemini responses.
Streamlit AppTest exercises a real local HTTP server. The FAISS test uses
small deterministic vectors and skips if its optional packages are absent.

For a live check, run `.venv/bin/python backend/smoke.py` against a development
MongoDB server where the account may create and drop a temporary database.
It sends a sample MATLAB question to the configured provider, which may incur charges, verifies
the stored reply, checks for citations when retrieval is enabled and removes
only the uniquely named test database. It does not start Streamlit. Use --image and --web for separate live checks. See [the guide](GUIDE.md) for the verification sequence.

[Original examples](results/) · [Original UI diagram](Frontend_UI.jpg) · [Original backend diagram](Backend.jpg)
