"""Study assistant: router + explain path + quiz path + weak-spot tracking."""
import json
import random
import time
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
PROGRESS_FILE = ROOT / "progress.json"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "claude-sonnet-4-6"
TOP_K = 4
MAX_RETRIES = 2
DISTANCE_CUTOFF = 1.5  # best distance above this = skip the LLM grader

embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL, model_kwargs={"device": "cpu"})
db = Chroma(persist_directory=str(DB_DIR), embedding_function=embeddings)
llm = ChatAnthropic(model=LLM_MODEL, max_tokens=1000)


# ---------- STATE ----------
class State(TypedDict, total=False):
    question: str
    query: str
    docs: List[Document]
    scores: List[float]
    relevant: bool
    attempts: int
    answer: str
    quiz_question: str
    student_answer: str
    verdict: str
    feedback: str


# ---------- HELPERS ----------
def source_name(doc: Document) -> str:
    return Path(doc.metadata["source"]).name


def format_context(docs: List[Document]) -> str:
    return "\n\n".join(f"[{source_name(d)}]\n{d.page_content}" for d in docs)


def load_progress() -> list:
    if PROGRESS_FILE.exists():
        return json.loads(PROGRESS_FILE.read_text())
    return []


def save_progress(entries: list) -> None:
    PROGRESS_FILE.write_text(json.dumps(entries, indent=2))


def weak_stats() -> dict:
    """{file: [attempts, miss_points]} where incorrect=1 and partial=0.5."""
    stats: dict = {}
    for e in load_progress():
        for src in e["sources"]:
            s = stats.setdefault(src, [0, 0.0])
            s[0] += 1
            s[1] += {"incorrect": 1.0, "partial": 0.5}.get(e["verdict"], 0.0)
    return stats


# ---------- ROUTER ----------
def entry(state: State) -> str:
    if state.get("student_answer"):
        return "evaluate"
    verdict = llm.invoke(
        "Classify the user's message. Reply with one word: 'quiz' if they want to be "
        "quizzed, tested, or given practice questions; otherwise 'explain'.\n\n"
        f"Message: {state['question']}"
    ).content.strip().lower()
    mode = "quiz" if verdict.startswith("quiz") else "explain"
    print(f"[route] {mode}")
    return mode


# ---------- EXPLAIN PATH ----------
def retrieve(state: State) -> dict:
    results = db.similarity_search_with_score(state["query"], k=TOP_K)
    print(f"[retrieve] query: {state['query']!r}")
    for doc, score in results:
        print(f"    {source_name(doc):24} distance={score:.3f}")
    return {"docs": [d for d, _ in results], "scores": [s for _, s in results]}


def grade(state: State) -> dict:
    best = min(state["scores"])
    if best > DISTANCE_CUTOFF:
        print(f"[grade] best distance {best:.3f} > {DISTANCE_CUTOFF}, skipping LLM grader")
        return {"relevant": False}
    verdict = llm.invoke(
        f"Question: {state['question']}\n\nRetrieved context:\n"
        f"{format_context(state['docs'])}\n\n"
        "Does this context contain enough information to answer the question? "
        "Reply with only 'yes' or 'no'."
    ).content.strip().lower()
    print(f"[grade] relevant = {verdict.startswith('yes')}")
    return {"relevant": verdict.startswith("yes")}


def rewrite(state: State) -> dict:
    new_query = llm.invoke(
        "Rewrite this question as a short search query for study notes about RAG, "
        "LangChain, LangGraph, embeddings, tokens, chunking, and context engineering. "
        "Reply with only the query.\n\n"
        f"Original question: {state['question']}\n"
        f"Previous query that failed: {state['query']}"
    ).content.strip()
    print(f"[rewrite] {state['query']!r} -> {new_query!r}")
    return {"query": new_query, "attempts": state["attempts"] + 1}


def generate(state: State) -> dict:
    print("[generate] answering from retrieved chunks")
    return {"answer": llm.invoke(
        "You are a study assistant. Answer using ONLY the context below. "
        "Cite the source file in brackets after each claim, like [rag.md]. "
        "If the context does not contain the answer, say you don't know.\n\n"
        f"Context:\n{format_context(state['docs'])}\n\n"
        f"Question: {state['question']}\n\nAnswer:"
    ).content}


def give_up(state: State) -> dict:
    print("[give_up] retrieval never found relevant notes")
    return {"answer": "I couldn't find anything about that in your notes."}


def route_after_grade(state: State) -> str:
    if state["relevant"]:
        return "generate"
    return "rewrite" if state["attempts"] < MAX_RETRIES else "give_up"


# ---------- QUIZ PATH ----------
def quiz_retrieve(state: State) -> dict:
    topic = llm.invoke(
        "The user wants a quiz. If they named a topic, reply with it as a short "
        "search query. If they did not name one, reply with exactly NONE.\n\n"
        f"Message: {state['question']}"
    ).content.strip()

    if not topic.upper().startswith("NONE"):
        print(f"[quiz] topic: {topic!r}")
        return {"docs": db.similarity_search(topic, k=2)}

    # No topic given: target your weakest file if you have one, else go random
    everything = db.get(include=["documents", "metadatas"])
    pairs = list(zip(everything["documents"], everything["metadatas"]))
    stats = {k: v for k, v in weak_stats().items() if v[1] > 0}
    if stats:
        target = max(stats, key=lambda k: stats[k][1] / stats[k][0])
        print(f"[quiz] targeting your weak area: {target}")
        pairs = [p for p in pairs if Path(p[1]["source"]).name == target] or pairs
    else:
        print("[quiz] no weak spots yet, picking a random chunk")
    text, meta = random.choice(pairs)
    return {"docs": [Document(page_content=text, metadata=meta)]}


def make_question(state: State) -> dict:
    question = llm.invoke(
        "Write ONE short-answer study question that can be answered using only the "
        "context below. Test understanding, not trivia. Reply with only the question.\n\n"
        f"Context:\n{format_context(state['docs'])}"
    ).content.strip()
    return {"quiz_question": question}


def evaluate(state: State) -> dict:
    text = llm.invoke(
        "You are grading a student's answer using ONLY the context below.\n\n"
        f"Context:\n{format_context(state['docs'])}\n\n"
        f"Question: {state['quiz_question']}\n"
        f"Student answer: {state['student_answer']}\n\n"
        "First line: exactly one of CORRECT, PARTIAL, or INCORRECT.\n"
        "Then 2-3 sentences of feedback that explain what was right or missing."
    ).content.strip()
    first, _, feedback = text.partition("\n")
    low = first.lower()
    verdict = "partial" if "partial" in low else "incorrect" if "incorrect" in low else "correct"

    entries = load_progress()
    entries.append({
        "time": time.strftime("%Y-%m-%d %H:%M"),
        "question": state["quiz_question"],
        "verdict": verdict,
        "sources": sorted({source_name(d) for d in state["docs"]}),
    })
    save_progress(entries)
    return {"verdict": verdict, "feedback": feedback.strip()}


# ---------- BUILD THE GRAPH ----------
builder = StateGraph(State)
for name, fn in [
    ("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite),
    ("generate", generate), ("give_up", give_up),
    ("quiz_retrieve", quiz_retrieve), ("make_question", make_question),
    ("evaluate", evaluate),
]:
    builder.add_node(name, fn)

builder.add_conditional_edges(
    START, entry,
    {"explain": "retrieve", "quiz": "quiz_retrieve", "evaluate": "evaluate"},
)
builder.add_edge("retrieve", "grade")
builder.add_conditional_edges(
    "grade", route_after_grade,
    {"generate": "generate", "rewrite": "rewrite", "give_up": "give_up"},
)
builder.add_edge("rewrite", "retrieve")
builder.add_edge("generate", END)
builder.add_edge("give_up", END)
builder.add_edge("quiz_retrieve", "make_question")
builder.add_edge("make_question", END)
builder.add_edge("evaluate", END)
app = builder.compile()


# ---------- TERMINAL LOOP ----------
def show_weak_spots():
    stats = weak_stats()
    if not stats:
        print("No quiz history yet. Try: quiz me\n")
        return
    print("\nFile                      Attempts  Miss rate")
    for src, (n, miss) in sorted(stats.items(), key=lambda kv: -kv[1][1] / kv[1][0]):
        print(f"{src:25} {n:8}  {miss / n:8.0%}")
    print()


def main():
    print("Study assistant ready.")
    print("Ask a question, say 'quiz me' (or 'quiz me on tokens'), 'weak' for stats, 'quit' to exit.\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in {"quit", "exit", "q"}:
            break
        if not question:
            continue
        if question.lower() == "weak":
            show_weak_spots()
            continue

        result = app.invoke({"question": question, "query": question, "attempts": 0})

        if result.get("quiz_question"):
            print(f"\nQuiz: {result['quiz_question']}")
            student = input("Your answer (or 'skip'): ").strip()
            if not student or student.lower() == "skip":
                print()
                continue
            graded = app.invoke({
                "question": question,
                "docs": result["docs"],
                "quiz_question": result["quiz_question"],
                "student_answer": student,
            })
            print(f"\n[{graded['verdict'].upper()}] {graded['feedback']}\n")
        else:
            print(f"\nAssistant: {result['answer']}\n")


if __name__ == "__main__":
    main()
