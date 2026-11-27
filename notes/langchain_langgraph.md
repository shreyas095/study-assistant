# LangChain and LangGraph

LangChain is a framework of building blocks for LLM apps: document loaders, text splitters,
embedding wrappers, vector store integrations, retrievers, prompt templates, and model interfaces.

LangGraph is a library for building stateful, multi-step workflows as graphs.
- State: a shared object that flows through the graph.
- Nodes: functions that read the state and return updates.
- Edges: connections between nodes. Conditional edges choose the next node based on the state.

LangGraph is useful when a simple linear chain is not enough, for example when you want to
route questions, grade retrieved documents, retry with a rewritten query, or loop until a condition is met.
