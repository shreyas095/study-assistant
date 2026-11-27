"""Ask questions about your notes using RAG."""
from pathlib import Path

import tiktoken
from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DB_DIR = ROOT / "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "claude-sonnet-4-6"
TOP_K = 4

PROMPT_TEMPLATE = """You are a study assistant. Answer the question using ONLY the context below.
Cite the source file name in brackets after each claim, like [rag.md].
If the context does not contain the answer, say you don't know based on the notes.

Context:
{context}

Question: {question}

Answer:"""


def count_tokens(text: str) -> int:
    return len(tiktoken.get_encoding("cl100k_base").encode(text))


def main():
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL, model_kwargs={"device": "cpu"}
    )
    db = Chroma(persist_directory=str(DB_DIR), embedding_function=embeddings)
    llm = ChatAnthropic(model=LLM_MODEL, max_tokens=1000)

    print("Study assistant ready. Type a question, or 'quit' to exit.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            break
        if not question:
            continue

        # RETRIEVE: lower score = closer match (this is distance, not similarity)
        results = db.similarity_search_with_score(question, k=TOP_K)

        print("\n--- Retrieved chunks ---")
        context_parts = []
        for i, (doc, score) in enumerate(results, 1):
            source = Path(doc.metadata["source"]).name
            print(f"[{i}] {source} | distance={score:.3f} | tokens={count_tokens(doc.page_content)}")
            print(f"    {doc.page_content[:120].replace(chr(10), ' ')}...")
            context_parts.append(f"[{source}]\n{doc.page_content}")

        # AUGMENT: build the prompt
        prompt = PROMPT_TEMPLATE.format(
            context="\n\n".join(context_parts), question=question
        )
        print(f"\nPrompt size: {count_tokens(prompt)} tokens (approx.)")

        # GENERATE
        response = llm.invoke(prompt)
        print(f"\nAssistant: {response.content}\n")
        usage = response.usage_metadata or {}
        print(
            f"[Actual usage: {usage.get('input_tokens')} in, "
            f"{usage.get('output_tokens')} out]\n"
        )


if __name__ == "__main__":
    main()
