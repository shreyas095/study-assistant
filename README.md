# Study Assistant

An AI study assistant for learning RAG, LangChain, LangGraph, embeddings, tokens, and context engineering. It answers questions from your own notes, quizzes you on them, and tracks your weak spots. The project uses each concept it teaches, so building it is part of the studying.

## Features

- **RAG over your notes:** markdown files are chunked, embedded, and stored in a local Chroma vector database.
- **Transparent retrieval:** shows retrieved chunks, distance scores, and token counts.
- **LangGraph workflow:** retrieve, grade, then generate, rewrite the query and retry, or give up.
- **Quiz mode:** generates short-answer questions from your notes and grades your answers.
- **Weak-spot tracking:** logs quiz results and aims future quizzes at the files you miss most.

## How it works

    question -> route --+-- explain -> retrieve -> grade --+-- generate -> answer
                        |                  ^              +-- rewrite --+ (retry loop)
                        |                  +--------------+-- give up
                        +-- quiz -> pick chunk -> write question -> you answer -> evaluate -> log

| Concept | Where it appears |
|---|---|
| Embeddings | `ingest.py` embeds chunks with a local sentence-transformers model |
| RAG | `ask.py` retrieves top-k chunks and answers with citations |
| Chunking | `RecursiveCharacterTextSplitter` (size and overlap set in `ingest.py`) |
| Tokens | tiktoken estimates vs. actual usage reported by the API |
| Context engineering | graders and question writers see only the chunks they need |
| LangGraph | `graph_ask.py` and `study.py` use state, nodes, conditional edges, and a retry loop |

## Project structure

    study-assistant/
    ├── notes/            # your source material (markdown)
    ├── src/
    │   ├── ingest.py     # load, split, embed, store in Chroma
    │   ├── ask.py        # plain RAG with distances and token counts
    │   ├── graph_ask.py  # RAG as a LangGraph with grading and retries
    │   ├── study.py      # router + explain + quiz + weak-spot tracking
    │   └── experiment.py # optional: compare chunk sizes
    ├── requirements.txt
    └── .env              # your API key (not committed)

## Setup

Requires Python 3.12 or 3.13 and an Anthropic API key.

    git clone https://github.com/shreyas095/study-assistant.git
    cd study-assistant
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    echo 'ANTHROPIC_API_KEY=your-key-here' > .env

Add markdown notes to `notes/`, then build the vector database:

    python src/ingest.py

Re-run `ingest.py` whenever your notes change.

## Usage

Main app (explain, quiz, and weak-spot tracking):

    python src/study.py

Commands inside the app:

- Ask any question to get a cited answer from your notes
- `quiz me` or `quiz me on tokens` to get a practice question
- `weak` to see your miss rate per file
- `quit` to exit

Other scripts:

    python src/ask.py         # plain RAG
    python src/graph_ask.py   # LangGraph version
    python src/experiment.py  # chunk-size comparison (optional)

## Things to experiment with

- Change `CHUNK_SIZE` in `ingest.py`, re-run it, and compare retrieval distances.
- Ask an off-topic question and watch the graph reject it instead of guessing.
- Tune `DISTANCE_CUTOFF` and `TOP_K` and see how answers change.
- Swap the LLM router for a keyword check and compare cost and accuracy.

## Notes

- Embeddings run locally on the CPU (`all-MiniLM-L6-v2`, 384 dimensions). CPU is forced because PyTorch's Mac GPU backend (MPS) crashed on some setups.
- Distances are L2, so lower means closer.
- `chroma_db/`, `.env`, and `progress.json` are git-ignored.

## Roadmap

- Conversation memory with history trimming or summarization
- Streamlit UI showing retrieved context and token usage
- Retrieval evaluation set
