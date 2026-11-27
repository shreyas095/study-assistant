# Embeddings

An embedding is a list of numbers (a vector) that represents the meaning of a piece of text.
Texts with similar meanings end up close together in vector space.

Similarity is usually measured with cosine similarity, which compares the angle between two vectors.
A score near 1 means very similar; near 0 means unrelated.

Embedding models are separate from chat models. They take text in and return a fixed-size vector,
for example 384 or 1536 dimensions depending on the model.

Embeddings power semantic search: instead of matching keywords, you find text with similar meaning.
