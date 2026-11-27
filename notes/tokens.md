# Tokens

LLMs do not read characters or words. They read tokens, which are pieces of text produced by a tokenizer.
A token can be a whole word, part of a word, or punctuation.
In English, one token is roughly 4 characters or about 0.75 words.

Tokens matter for three reasons:
1. Cost: APIs charge per input token and per output token.
2. Context window: every model has a maximum number of tokens it can handle in one request.
3. Latency: more tokens generally means slower responses.

Different models use different tokenizers, so the same text can have different token counts.
