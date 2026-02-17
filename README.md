# Soccer Discord Agents

AI-powered multi-agent Discord bot for soccer data analysis and engagement.

Four specialized agents — Coach (orchestrator), Wiki Man (researcher), Hype Man (creative), and Critic (reviewer) — collaborate to answer soccer queries with factual accuracy and optional high-energy formatting.

## Tech Stack

- Python 3.11+
- LangGraph — multi-agent orchestration and state management
- LangChain + Ollama (llama3.1) — local LLM, no paid APIs
- ChromaDB — persistent vector store for RAG pipeline
- discord.py — Discord bot interface with slash commands
- soccerdataapi.com — live soccer data via MCP server/client
- RAGAS — RAG evaluation metrics (optional)
- LangSmith — tracing and observability (optional)
- Promptfoo — adversarial prompt injection testing

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.ai) running locally with the `llama3.1` model pulled
- A Discord bot token ([Discord Developer Portal](https://discord.com/developers/applications))
- A Soccer Data API key ([soccerdataapi.com](https://soccerdataapi.com))

```bash
ollama pull llama3.1
```

## Setup

1. Clone the repo and create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
pip3 install -e '.[dev]'
# or if pip3 isn't on your PATH:
python3 -m pip install -e '.[dev]'
```

3. Copy `.env.example` to `.env` and fill in your values:

```bash
cp .env.example .env
```

4. Start the ChromaDB server:

```bash
chroma run --path ./chroma_data --port 8000
```

Keep this running in a separate terminal. Both the bot and chromadb-admin connect to it.

5. Ingest the soccer datasets into ChromaDB:

```bash
python3 ingest_data.py
```

This reads the CSV/JSON files in `data/datasets/` and stores them as vector embeddings via the ChromaDB server.

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `OLLAMA_MODEL` | No | Ollama model name (default: `llama3.1`) |
| `OLLAMA_BASE_URL` | No | Ollama server URL (default: `http://localhost:11434`) |
| `DISCORD_BOT_TOKEN` | Yes | Discord bot token |
| `DISCORD_GUILD_ID` | Yes | Discord server ID (for instant slash command sync) |
| `DISCORD_MONITORED_CHANNELS` | Yes | Comma-separated channel IDs to listen on |
| `DISCORD_HYPE_CHANNEL` | Yes | Channel ID for hype posts |
| `SOCCER_DATA_API_KEY` | Yes | soccerdataapi.com API key |
| `CHROMA_URL` | No | ChromaDB server URL (default: `http://localhost:8000`) |
| `LEAGUE_MAPPINGS_PATH` | No | Custom league mappings JSON file path |
| `HYPE_ALLOWED_USERS` | No | Comma-separated Discord user IDs allowed to use `/hype` (empty = everyone) |
| `LANGSMITH_API_KEY` | No | LangSmith API key (enables tracing) |

## Discord Bot Setup

1. Create an application at the [Discord Developer Portal](https://discord.com/developers/applications)
2. Under Bot, enable these Privileged Gateway Intents:
   - Message Content Intent
3. Generate an invite URL under OAuth2 > URL Generator with scopes `bot` and `applications.commands`, and permissions: Send Messages, Read Message History, Use Slash Commands
4. Invite the bot to your server using the generated URL
5. Copy the bot token into your `.env`

## Usage

Start the ChromaDB server (keep running in a separate terminal):

```bash
chroma run --path ./chroma_data --port 8000
```

Start the bot:

```bash
python3 main.py
```

The bot responds to two types of interaction:

- Regular messages in monitored channels are treated as factual soccer queries. The Wiki Man researches the answer using RAG (historical data) and the live Soccer Data API via MCP, then responds directly.
- The `/hype` slash command generates a high-energy hype post about a team or match. The Hype Man formats it with flair, and the Critic validates it for accuracy and adds a responsible gambling disclaimer. The result is posted to the designated hype channel.

## Project Structure

```
soccer-discord-agents/
├── agents/
│   ├── state.py            Shared AgentState TypedDict
│   ├── coach.py            Coach (orchestrator, intent classification, prompt injection guard)
│   ├── wiki_man.py         Wiki Man (researcher, RAG + live MCP data retrieval)
│   ├── hype_man.py         Hype Man (creative, high-energy formatting)
│   ├── critic.py           Critic (reviewer, fact-checking, disclaimer enforcement)
│   └── graph.py            LangGraph state machine wiring
├── tools/
│   ├── soccer_search.py    RAG search tool (ChromaDB vector store)
│   ├── mcp_server.py       MCP server (soccerdataapi.com, FastMCP)
│   └── mcp_client.py       MCP client (calls mcp_server via stdio)
├── data/
│   ├── models.py           Data models (documents, API responses, evaluation)
│   ├── rag_pipeline.py     Data ingestion and embedding pipeline
│   └── datasets/           Static soccer data files (CSV, JSON)
├── bot/
│   └── discord_bot.py      Discord bot (message routing, slash commands, channel management)
├── evaluation/
│   ├── ragas_eval.py       RAGAS evaluation (faithfulness, relevancy, precision, recall)
│   ├── golden_dataset.json Pre-prepared Q&A test pairs
│   └── promptfoo/
│       └── promptfooconfig.yaml  Adversarial prompt injection test config
├── ingest_data.py          Dataset ingestion script
├── clear_vectorstore.py    Vector store cleanup script
├── bootstrap.py            Shared initialization (LLM, ChromaDB, agents, graph)
├── run_agent.py            CLI runner for promptfoo eval
├── run_ragas.py            RAGAS evaluation runner
├── run_promptfoo.py        Promptfoo security test runner
├── main.py                 Entry point
├── architecture.mmd        System architecture diagram (Mermaid)
├── pyproject.toml          Dependencies and project config
└── .env.example            Environment variable template
```

## Scripts

| Script | Description |
|--------|-------------|
| `main.py` | Main entry point — starts the Discord bot |
| `ingest_data.py` | Ingests CSV/JSON datasets into ChromaDB vector store |
| `clear_vectorstore.py` | Clears all documents from ChromaDB |
| `run_ragas.py` | Runs RAGAS evaluation for RAG quality metrics (requires `pip install ragas datasets`) |
| `run_promptfoo.py` | Runs promptfoo security tests (requires Node.js) |
| `run_agent.py` | CLI runner for single queries (used by promptfoo); supports `--hype` flag |

## Evaluation

```bash
# RAGAS evaluation (RAG quality metrics)
python3 run_ragas.py

# Promptfoo security tests (requires Node.js)
python3 run_promptfoo.py
```

## Data Management

```bash
# Ingest datasets into ChromaDB
python3 ingest_data.py

# Clear vector store
python3 clear_vectorstore.py
```

## ChromaDB Admin

[chromadb-admin](https://github.com/flanker/chromadb-admin) is a lightweight web UI for browsing and managing your ChromaDB collections. Useful for inspecting ingested documents, checking embeddings, and debugging RAG retrieval.

Install and run (requires Node.js):

```bash
npx chromadb-admin
```

It starts on `http://localhost:3000` by default. Point it at your ChromaDB server (`http://localhost:8000`) to browse the `soccer_data` collection.

## Data Ingestion

The bot connects to a ChromaDB server (default `http://localhost:8000`). The server stores data persistently at the `--path` you provide. Three datasets are included:

- `data/datasets/world_cup_history.json` — World Cup match narratives (2006-2022)
- `data/datasets/premier_league_records.csv` — Premier League statistical records (1992-2022)
- `data/datasets/club_histories.json` — Club history profiles (1878-2024)
- `data/datasets/league_mappings.json` — Team-to-league ID mappings (configurable)

To re-ingest or update the data:

```bash
python3 ingest_data.py
```

You can add more CSV or JSON files to `data/datasets/` and register them in the `DATASETS` list in `ingest_data.py`.
