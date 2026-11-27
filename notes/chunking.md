# Chunking

Chunking splits long documents into smaller pieces before embedding.

Chunk size is a tradeoff. Small chunks are precise but can lose surrounding context.
Large chunks keep context but dilute meaning and use more tokens in the prompt.

Chunk overlap repeats a little text between neighboring chunks so ideas that cross a boundary are not cut in half.

Common starting point: 500 to 1000 characters with 10 to 20 percent overlap.
Recursive splitters try to break on paragraphs first, then sentences, then words.
