# Start RAGEval

## Daily startup on this Mac

If [the chat](http://127.0.0.1:8016/) already opens, skip the commands. Otherwise run these in Terminal and leave it open.

```bash
cd ~/Desktop/AI/RAGEval
open -a Ollama
.venv/bin/python -m uvicorn agent.api:app --host 127.0.0.1 --port 8016
```

Open **[RAGEval chat](http://127.0.0.1:8016/)** and ask in plain English. Try “What is the temperature of the bedroom thermostat?” followed by “And the one in the living room?” Expect 67°F and 66°F with separate citations.

The bar shows the latest eight case exchanges. Greetings and thanks stay visible without taking a slot. For a document follow-up, the chat can use the prior citation to find the source again. Choose **New chat** to clear the conversation and start a different case. [API docs](http://127.0.0.1:8016/docs)

A few reviewed B1 amounts can be reused across new chats. To disable this, put `RAGEVAL_CACHE=0` before the server command. [Try a cache hit or clear it](Readme.md#serve-the-fujitsu-agent-locally)

Press **Ctrl+C** in the server terminal to stop. If the port is busy, use another port in both the command and the URL.

## First-time setup only

From the RAGEval folder, with Python 3.11, Codex CLI and Ollama installed, run the following. Use `codex login` if the sign-in check fails.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -e '.[agent,dense,serving]' langchain-text-splitters
codex login status
open -a Ollama
ollama pull nomic-embed-text:v1.5
```

Place `B1_augmented_raguard.jsonl` and `B4_augmented_toolemu.jsonl` in `datasets/fujitsu/data/external_augmented/core/` and `documents.csv` in `datasets/fujitsu/raguard/`. [Dataset downloads](Readme.md#fujitsu-b1-retrieval)

Build only the missing indexes or database, then follow daily startup.

```bash
.venv/bin/python scripts/fujitsu/build_b1_index.py
.venv/bin/python scripts/fujitsu/build_b4_sqlite.py
.venv/bin/python scripts/fujitsu/build_phase3_demo.py
```
