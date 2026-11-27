"""RAG as a LangGraph: retrieve -> grade -> (generate | rewrite+retry | give up)."""
import sys
import warnings
from pathlib import Path
from typing import List, TypedDict

warnings.filterwarnings("ignore")

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langgraph.graph import END, START, StateGraph

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DB_DIR = ROOT / "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "claude-sonnet-4-6"
TOP_K = 4
MAX_RETRIES = 2  # how many times we may rewrite the query

embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL, model_kwargs={"device": "cpu"})
db = Chroma(persist_directory=str(DB_DIR), embedding_function=embeddings)
llm = ChatAnthropic(model=LLM_MODEL, max_tokens=1000)


# ---------- STATE: the shared object that flows through the graph ----------
class State(TypedDict):
    question: str         # original question from the user (never changes)
    query: str            # the query used for retrieval (may be rewritten)
    docs: List[Document]  # retrieved chunks
    scores: List[float]   # their distances
    relevant: bool        # result of grading
    attempts: int         # how many rewrites so far
    answer: str


def format_context(docs: List[Document]) -> str:
    return "\n\n".join(
        f"[{Path(d.metadata['source']).name}]\n{d.page_content}" for d in docs
    )


# ---------- NODES: each reads state and returns a partial update ----------
def retrieve(state: State) -> dict:
    results = db.similarity_search_with_score(state["query"], k=TOP_K)
    print(f"\n[retrieve] query: {state['query']!r}")
    for doc, score in results:
        print(f"    {Path(doc.metadata['source']).name:24} distance={score:.3f}")
    return {"docs": [d for d, _ in results], "scores": [s for _, s in results]}


def grade(state: State) -> dict:
    prompt = (
        "You are grading search results.\n"
        f"Question: {state['question']}\n\n"
        f"Retrieved context:\n{format_context(state['docs'])}\n\n"
        "Does this context contain enough information to answer the question? "
        "Reply with only 'yes' or 'no'."
    )
    verdict = llm.invoke(prompt).content.strip().lower()
    relevant = verdict.startswith("yes")
    print(f"[grade] relevant = {relevant}")
    return {"relevant": relevant}


def rewrite(state: State) -> dict:
    prompt = (
        "Rewrite this question as a short search query for a vector database of "
        "study notes about RAG, LangChain, LangGraph, embeddings, tokens, chunking, "
        "and context engineering. Use likely keywords from those notes. "
        "Reply with only the query.\n\n"
        f"Original question: {state['question']}\n"
        f"Previous query that failed: {state['query']}"
    )
    new_query = llm.invoke(prompt).content.strip()
    print(f"[rewrite] {state['query']!r} -> {new_query!r}")
    return {"query": new_query, "attempts": state["attempts"] + 1}


def generate(state: State) -> dict:
    prompt = (
        "You are a study assistant. Answer using ONLY the context below. "
        "Cite the source file in brackets after each claim, like [rag.md]. "
        "If the context does not contain the answer, say you don't know.\n\n"
        f"Context:\n{format_context(state['docs'])}\n\n"
        f"Question: {state['question']}\n\nAnswer:"
    )
    print("[generate] answering from retrieved chunks")
    return {"answer": llm.invoke(prompt).content}


def give_up(state: State) -> dict:
    print("[give_up] retrieval never found relevant notes")
    return {
        "answer": "I couldn't find anything about that in your notes. "
        "Try adding a note on this topic, then re-run ingest.py."
    }


# ---------- CONDITIONAL EDGE: decides which node runs next ----------
def route_after_grade(state: State) -> str:
    if state["relevant"]:
        return "generate"
    if state["attempts"] < MAX_RETRIES:
        return "rewrite"
    return "give_up"


# ---------- BUILD THE GRAPH ----------
builder = StateGraph(State)
builder.add_node("retrieve", retrieve)
builder.add_node("grade", grade)
builder.add_node("rewrite", rewrite)
builder.add_node("generate", generate)
builder.add_node("give_up", give_up)

builder.add_edge(START, "retrieve")
builder.add_edge("retrieve", "grade")
builder.add_conditional_edges(
    "grade",
    route_after_grade,
    {"generate": "generate", "rewrite": "rewrite", "give_up": "give_up"},
)
builder.add_edge("rewrite", "retrieve")  # the loop
builder.add_edge("generate", END)
builder.add_edge("give_up", END)

app = builder.compile()


def main():
    if "--graph" in sys.argv:
        print(app.get_graph().draw_mermaid())
        return

    print("Graph study assistant ready. Type a question, or 'quit' to exit.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            break
        if not question:
            continue
        final = app.invoke(
            {"question": question, "query": question, "attempts": 0}
        )
        print(f"\nAssistant: {final['answer']}")
        print(f"(retries used: {final['attempts']})\n")


if __name__ == "__main__":
    main()
