# Context Engineering

Context engineering is the practice of deciding what goes into the model's context window
and in what form. It goes beyond writing a single prompt.

The context can include: system instructions, retrieved documents, conversation history,
tool definitions and tool results, and examples.

Key ideas:
- The context window is limited, so every token needs to earn its place.
- More context is not always better. Irrelevant text can distract the model.
- Long conversations need trimming or summarization to stay within budget.
- Ordering matters: models can pay less attention to information buried in the middle of long contexts.
- Retrieval, memory, and tools are all ways of choosing what to put in context at the right time.
