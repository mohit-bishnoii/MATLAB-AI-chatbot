# Run and understand the MATLAB Troubleshooting Chatbot

## 1. Reproduce the verified setup

Use a fresh checkout of main. The commands below use macOS or Linux with Bash or Zsh. Install Git, Python 3.12 and either MongoDB or Docker first. You can also supply an Atlas URI. The chatbot explains MATLAB issues without launching MATLAB or executing submitted code.

```bash
git clone https://github.com/mohit-bishnoii/MATLAB-AI-chatbot.git
cd MATLAB-AI-chatbot
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-rag.txt -r requirements-test.txt
cp -n backend/.env.example backend/.env
python -c "import secrets; print(secrets.token_hex(32))"
```

On Linux with a CPU-only machine, install the CPU build before the requirements to avoid downloading GPU libraries. The GitHub runner uses `python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu`. On Windows PowerShell, use `py -3.12 -m venv .venv`, activate with `.\.venv\Scripts\Activate.ps1` and use `Copy-Item backend/.env.example backend/.env` only if the destination is absent. Use the activated Python in both terminals.

### Start MongoDB

Skip this command when using an existing server. For a new local development database with persistent storage, run once

```bash
docker run -d --name matlab-chat-mongo -p 127.0.0.1:27017:27017 -v matlab-chat-data:/data/db mongo:7
```

On subsequent starts use `docker start matlab-chat-mongo`. Stop it with `docker stop matlab-chat-mongo`. Keep this unauthenticated development instance bound to localhost.

### Configure the backend

Open `backend/.env` in an editor. Do not commit this file. The GitHub Actions secret is available only to the runner. For generation, choose Gemini, Groq or a local Ollama model. See [the local setup](README.md#using-the-app-without-a-gemini-key).

| Setting | What to put there |
| --- | --- |
| GEMINI_API_KEY | Your private key for generation and image processing. Google Search access is optional. The direct documentation check works without a key. |
| AI_PROVIDER | Default gemini. Set groq to send text and images to Groq instead. |
| GROQ_API_KEY and GROQ_MODEL | Supply your Groq key and a model that supports images and JSON, such as qwen/qwen3.8-27b. |
| TAVILY_API_KEY | Optional. Uses Tavily for broad web searches. Without it, broad searches require Gemini mode and Google grounding quota. |
| RAG_SEARCH | Default lexical. Set vector to load BGE and FAISS. |
| OLLAMA_MODEL | Optional model served at 127.0.0.1:11434. Leave GEMINI_API_KEY blank to use Ollama alone. With both configured, Ollama backs up non-search generation for 429, 503 and 504 errors. |
| WIKIPEDIA_ENABLED | Defaults to true. Set false to disable Wikipedia lookups. |
| GEMINI_MODEL | Keep the example value unless your account requires a different compatible model |
| SECRET_KEY | The random value printed by the Python command above. Keep it stable and private |
| MONGODB_URI | Use mongodb://127.0.0.1:27017 for the container or your Atlas connection string |
| ENABLE_RAG | Set true for the bundled documentation and citations |
| RAG_INDEX | Keep bundled for the repository index |
| RAG_EXPAND_QUERIES | Defaults to false. Set true to start with multi-query retrieval. This adds API calls and CPU work. |
| ADMIN_USERNAME and ADMIN_PASSWORD | Optional. Set both for dashboard access |
| PORT | Default 5000. On a Mac, try 5001 if another service occupies 5000 |

For a lighter installation, install only requirements.txt and leave ENABLE_RAG=false. That skips local documentation search. With retrieval enabled, distinctive article matches can skip the BGE model entirely. The first vector search can take longer while it downloads BGE from Hugging Face.

### Launch

In terminal one, from the repository root with the virtual environment active, run

```bash
python backend/database.py
```

Open http://127.0.0.1:5000/health and check for database status ok and gemini_configured true. This checks key presence only. In terminal two, from the same folder, run

```bash
source .venv/bin/activate
python -m streamlit run frontend/app.py
```

If you changed the port, set `export BACKEND_URL=http://127.0.0.1:5001` in terminal two first and adjust the health URL too. Visit http://localhost:8501, choose Sign Up and create an account. Stop either process with Ctrl+C.

### Try the features

1. In MATLAB Troubleshooting, ask how to troubleshoot a firewall blocking a Simulink Real-Time target. With retrieval enabled, check that the response contains a concrete remedy and a MathWorks source. Use a new chat to time a fresh answer. Streamlit shows elapsed time during the request and below the new reply. An immediate repeat may just reuse the saved answer.
2. Open Image troubleshooting, upload a PNG or JPEG and click Generate Answer from Image. The extracted question and answer appear in the selected chat. Check that code and error identifiers retain their case.
3. Start a new chat, select Web Search and ask which MATLAB release introduced readmatrix. Request a CSV example and check the linked sources.
4. Switch chats, log out and log back in. Each answer and its references should still belong to the original chat.

## 2. How a request moves through the code

```mermaid
flowchart TD
    A[Streamlit] --> B{Input}
    B -->|Screenshot| C[Vision model]
    C --> D[Extracted question]
    D --> E[Flask ask]
    B -->|Text| E
    E --> F[Check session and owned chat]
    F --> G[LangGraph router]
    G -->|Web| W[Check MathWorks or Wikipedia]
    W -->|Matching reference or guide| O[Store answer and links]
    W -->|No useful match| H[Tavily or Google Search]
    G -->|Immediate repeat| I[Reuse last answer]
    G -->|MATLAB| K{Retrieval enabled}
    K -->|Default| Q{Unique article match}
    Q -->|Yes| M[Model with excerpts]
    Q -->|No| L[Term index or optional vectors]
    L --> M[Model with excerpts]
    K -->|Vector enabled| L
    K -->|No| N[Direct model answer]
    H -->|Grounded answer| O
    I --> O
    M --> O
    N --> O
    O --> P[Render chat]
```

### UI and API

[Background requests](frontend/libs/jobs.py) capture the chat ID, mode and session token at submission. Each Streamlit session keeps at most one pending job per conversation. A worker runs the API request while you can visit another chat. Flask saves to the original chat before returning. A small fragment polls the active job once a second. The UI reads the saved message after completion. Switching chats is supported. Restarting the servers can interrupt active work and logging out clears pending indicators. This is an in-process pool, not a durable queue.

- [frontend/app.py](frontend/app.py) selects login, chat or admin. [auth.py](frontend/libs/auth.py) posts credentials and retains a signed token in Streamlit session state. [api.py](frontend/libs/api.py) attaches it to requests, handles timeouts and clears expired sessions.
- [chat.py](frontend/libs/chat.py) uses chat IDs for selection. It loads the selected conversation from Flask, handles uploads and suggestions and displays answers and source buttons. Choosing a suggestion fills the input for editing. A new chat has independent history.
- [database.py](backend/database.py) handles Flask routes and MongoDB. Signup hashes passwords and creates a welcome chat. Login verifies the password, migrates legacy plaintext credentials on successful login and issues an eight-hour signed token. The server checks ownership and admin privileges. A URL parameter cannot grant access.
- [admin.py](frontend/libs/admin.py) combines account names and chat logs to calculate nonempty session counts and last activity. It filters by date, user and message text and offers CSV and raw JSON exports. Admins have access to private messages.

### Answer selection

[main.py](backend/main.py) builds a prompt from the current question and matching-mode messages from the last three turns in this chat. Each old question is capped at 700 characters and each old answer at 1,300. No global conversation is shared between users.

1. Web Search checks MathWorks function references, eligible Wikipedia overviews and MathWorks guides. Unmatched requests use Tavily if configured or Google grounding in Gemini mode. See the search details below.
2. For an immediate repeat of at least 20 characters in the same troubleshooting mode, qnaDbAgents.py and answerQnaAgent.py can return the last successful answer. Exact case matters for MATLAB identifiers. This is separate from the old shared qnaDB files.
3. The mode selected in the UI determines the route. The answer prompt handles subject scope without a separate model classification call.
4. For MATLAB queries, answerRagAgent.py answers directly when retrieval is off. When enabled it fetches excerpts before generating an answer.
5. [gemini.py](backend/agents/gemini.py) sends stateless REST requests. It handles text, image bytes and Google grounding. [imageQueryAgent.py](backend/agents/imageQueryAgent.py) validates image dimensions and format before sending image data to the configured model. The second request uses the extracted text in the selected mode. The original screenshot is not saved in the MongoDB message.
6. autocompleteAgent.py suggests up to three matching completions on demand. queryAnnotatorAgent.py is a separate categorization utility outside the current answer graph.

### How Web Search works without a Google Search quota

[web_search.py](backend/agents/web_search.py) looks for a named MATLAB function in the current question. For an exact match it reads the live MathWorks page and builds a reference card with the purpose, syntax, release and link where available. This does not call Gemini. Explicit syntax like `size()` helps distinguish a function from a common word.

For short requests such as “can u tell me about one piece”, [overview.py](backend/agents/overview.py) sends a candidate topic to English Wikipedia. It requires a matching article title, skips disambiguation pages and shows a labeled opening excerpt with a link to the article and its contributors. Coverage is limited. Include the topic in each general search. General Google grounding receives the current question without the previous chat. MathWorks topic summarization can still use chat context.

For topics such as “How do I plot two y axes?” or “incompatible array sizes”, [mathworks.py](backend/agents/mathworks.py) ranks the words in [1,322 public documentation paths](backend/agents/mathworks_paths.txt). The list combines the original project’s visited URLs with links from MathWorks MATLAB and Simulink category pages. The list is a snapshot, not a full copy of the documentation. The search normalizes common variants, gives distinctive words more weight and prefers a concise match. It tries up to two topic pages. Only a public path is requested from the fixed MathWorks host. User prompts, previous turns and uploaded images are not sent to MathWorks. The server caches up to 48 successful public page downloads for up to 15 minutes.

Matching passages and short code examples can be summarized using the configured model, which is separate from Google Search. When summarization is unavailable, the app shows labeled excerpts and the live source link. The feature works independently of the FAISS index and ENABLE_RAG. The chat displays which provider supplied the sources.

When the docs do not cover a request, the app can still ask Google through Gemini. Only responses with HTTPS sources are accepted. A Google 429 pauses further Google attempts in that server process for one minute. Documentation lookups keep working. This does not increase your Google quota. Broad searches that require Google may still fail, and the UI reports the failure rather than recording an unverified answer.

## 3. What retrieval does

[RAG](backend/agents/answerRagAgent.py) means retrieval-augmented generation. BGE produces a numerical representation of a search query. FAISS compares it with the saved document vectors. The configured model writes the answer. There is no training step at startup.

- The bundled index has 3,631 vectors of dimension 768 from 249 source URLs. Many passages repeat. Most of the material concerns Simulink Real-Time and related topics. It is not a complete MATLAB manual. Use Web Search for broader or newer information.
- The default search checks the Git blob ID of the bundled document file and groups passages by source in memory. It compares the current question to words from each article URL. A single match must cover at least half the title, share at least two terms and include a term in at most three titles. The backend sends passages from that article, including the symptom and available workaround, directly to the model. If generation is unavailable for a strong article match, the app can display labeled excerpts instead. These can be incomplete and an immediate repeat tries generation again.
- For unmatched titles, [passage_search.py](backend/agents/passage_search.py) looks up normalized terms in a cached inverted index. Rare terms and matches in headings receive more weight. Results must meet a coverage threshold and come from diverse passages. The index includes an additional local note on linear Kalman filtering with a MathWorks reference. Keyword retrieval may miss paraphrases. Set RAG_SEARCH=vector for semantic matching. Custom indexes use vector retrieval and should come only from trusted sources.
- Search uses the current question alone. RAG_EXPAND_QUERIES=true opts into BGE and FAISS with up to four extra generated queries. The initial model download may take time. The default path avoids these network and CPU costs.
- Reciprocal rank fusion adds 1/(60 + position) for each different search in which an excerpt appears, starting at position zero. This rewards passages that rank well across queries. One repeated passage can contribute only once per search.
- The top six passages may describe symptoms while the fix is filed elsewhere in the same article. The backend adds matching solution or workaround sections, removes repeats, passes at most five excerpts of up to 2,400 characters each and asks the model to identify supporting excerpt numbers. The backend rejects invalid numbers. If the model indicates insufficient evidence or references missing passage numbers, the app labels the answer as general guidance and omits document links. A broken index still raises an error. The app does not automatically send troubleshooting questions to web search or write answers into the index. The UI shows up to five distinct source links. A source link indicates retrieval and does not guarantee that every statement is correct.
- [scrapingAgent.py](backend/agents/scrapingAgent.py) is a separate builder. It starts from MathWorks troubleshooting documentation, follows related links, extracts sections, splits the text, embeds it and writes a separate local index. It is not part of normal startup.

### Trace a screenshot from upload to answer

Suppose a Simulink Real-Time dialog says it cannot connect to TargetPC1. Streamlit sends the file as multipart form data to `POST /image-to-query`. The vision model reads the text and preserves the identifier. The UI then posts the extracted question, selected mode and chat ID to `POST /ask`. In troubleshooting mode, retrieval can find a matching error dialog and its workaround on the same MathWorks page. In Web Search mode the extracted question goes through the documentation-first search described above. Opening the chat again reads the saved question and answer without submitting the image a second time.

A new MATLAB text question normally needs one request. Optional vector query expansion adds a generation request. An image adds one more vision request. A Web Search turn skips classification and vector retrieval. Exact repeats can avoid model calls in troubleshooting mode. Requests rejected with a short retry delay can be retried once. If a quota limit persists, wait before submitting again.

## 4. Storage and error handling

MongoDB keeps three collections in the troubleshooter database.

| Collection | Purpose |
| --- | --- |
| user_credentials | Username, generated user ID and password hash |
| user | One document per user with chat_history, each chat containing its name, ID and messages |
| qna | Legacy admin-only question store, separate from normal chat memory |

A message stores its question ID, question, structured answer, mode and UTC timestamp. Flask appends it only after generation succeeds and the target chat still exists. The update matches the user and chat together. If a request fails, no placeholder answer is added. The one-document-per-user design will eventually need a separate messages collection for very large histories.

| Symptom | Check |
| --- | --- |
| Login or signup fails | Check /health, the MongoDB URI and duplicate usernames. After a backend restart with a new signing key, sign in again. |
| Image rejected | Use a readable PNG or JPEG up to 16 megapixels. The complete request must fit within 9 MiB. Crop out personal data before uploading. |
| Retrieval unavailable | Check both bundled files, the optional dependencies and the first BGE download. Use the same Python environment for installation and launch. |
| No model answer | Check API key, model availability, quota and network. A configured key can still be rejected by the provider. |
| Old source code after cloning | Run git branch --show-current and verify main. |

### API map

| Method and route | Behavior |
| --- | --- |
| GET /health | Ping MongoDB and check for a configured key |
| POST /signup and /auth | Create an account or start a session. Send the returned token as a Bearer token on subsequent requests |
| GET /user/chats/{user_id} | List chat IDs and names |
| GET /user/chat/{user_id}/{chat_id} | Read one chat with its saved messages |
| POST /create-chat and /delete-chat | Create a named chat or remove a chat by ID |
| POST /ask | Submit question, chat_id and mode. Returns the structured answer and questionId |
| POST /image-to-query | Read the uploaded file field and return a question |
| GET /suggest?q=... | Return up to three completions |
| GET /history/{user_id}, /hist/{user_id} and /user/questions/{user_id} | Retrieve account history or its questions |
| GET /admin/users and /admin/raw_logs | Provide administrator data |
| POST /add-qna and GET /get-answer or /qna/{ques_id} | Maintain legacy Q&A records as an admin |

## 5. Verify after changes

From the repository root with the virtual environment active, run

```bash
python -m pip check
python -m pytest -q
python backend/smoke.py --web
python -c "import time; time.sleep(65)"
python backend/smoke.py
python -c "import time; time.sleep(65)"
python backend/smoke.py --image
```

The first two commands need no Gemini key. The automated suite uses simulated provider responses and MongoDB, and the Streamlit tests talk to a local Flask server. The three smoke commands use a running MongoDB server. The --web check can run with GEMINI_API_KEY blank. The chat and image checks need a model, and the image check requires vision support. They create and remove a uniquely named test database, so use a development connection with the corresponding permissions. Gemini and Search usage may incur charges.

The web check verifies a One Piece Wikipedia overview and a two-axis plot lookup and checks the release and source metadata against the [MathWorks readmatrix version history](https://www.mathworks.com/help/matlab/ref/readmatrix.html). The plain smoke command checks the stored answer and, with retrieval enabled, a firewall article and remedy. The image check uses the Simulink window from the original screenshot under results, verifies the target name and requests troubleshooting. All three compare the stored chat with the returned answer. The pauses separate bursts of requests on rate-limited keys. They cannot reset a daily quota. Use `--features` to run the image and web checks together when capacity allows.

The Flask development server is intended for local use. Before public deployment, plan for HTTPS, rate limits, access controls, backups and retention of prompts and chat logs. The selected provider receives question context and uploaded images. Web Search can send topics to Wikipedia and questions to Tavily or Google. Avoid entering secrets.
