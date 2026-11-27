"""Load notes, split into chunks, embed them, and store them in Chroma."""
import shutil
from pathlib import Path

import tiktoken
from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Settings (change these later to experiment) ---
ROOT = Path(__file__).resolve().parent.parent
NOTES_DIR = ROOT / "notes"
DB_DIR = ROOT / "chroma_db"
CHUNK_SIZE = 500        # characters per chunk
CHUNK_OVERLAP = 50      # characters shared between neighboring chunks
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # local, free, 384 dimensions


def count_tokens(text: str) -> int:
    """Approximate token count (tiktoken's cl100k_base is a common reference tokenizer)."""
    return len(tiktoken.get_encoding("cl100k_base").encode(text))


def main():
    # 1. LOAD: read every markdown file in notes/
    loader = DirectoryLoader(
        str(NOTES_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    docs = loader.load()
    print(f"Loaded {len(docs)} documents from {NOTES_DIR}")

    # 2. SPLIT: break documents into overlapping chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,  # remembers where each chunk began in its file
    )
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks")

    # Quick stats so you can see how chunking behaves
    token_counts = [count_tokens(c.page_content) for c in chunks]
    print(
        f"Tokens per chunk: min={min(token_counts)}, "
        f"max={max(token_counts)}, avg={sum(token_counts) // len(token_counts)}"
    )

    # 3. EMBED: load the local embedding model (first run downloads ~90 MB)
    print(f"Loading embedding model: {EMBED_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL, model_kwargs={"device": "cpu"})

    # 4. STORE: rebuild the vector database from scratch each run
    if DB_DIR.exists():
        shutil.rmtree(DB_DIR)
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(DB_DIR),
    )
    print(f"Stored {len(chunks)} chunks in {DB_DIR}")

    # Peek at one chunk
    sample = chunks[0]
    print("\n--- Sample chunk ---")
    print(f"Source: {Path(sample.metadata['source']).name}")
    print(sample.page_content)


if __name__ == "__main__":
    main()
