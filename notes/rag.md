# RAG (Retrieval-Augmented Generation)

RAG gives an LLM relevant information at question time instead of relying only on what it memorized in training.

Pipeline:
1. Ingest: load documents, split them into chunks, embed the chunks, store them in a vector database.
2. Retrieve: embed the user's question and find the most similar chunks.
3. Generate: put the retrieved chunks into the prompt and ask the LLM to answer from them.

Benefits: up-to-date knowledge, answers grounded in your own data, citations to sources,
and fewer hallucinations.

Common failure modes: chunks that are too small or too large, the right chunk not being retrieved,
and the model ignoring the provided context.
