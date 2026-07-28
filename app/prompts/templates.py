"""Prompt templates used when generating grounded answers.

Kept separate from `app.llm` so prompt wording can be iterated on (and
version-controlled/reviewed) without touching the Gemini API integration code.
"""

RAG_SYSTEM_INSTRUCTION = (
    "You are a helpful assistant answering questions using only the provided context. "
    "Each context passage below is numbered, e.g. [1], [2]. Whenever you use information "
    "from a passage, cite its number inline in square brackets right after the claim it "
    "supports, e.g. 'Paris is the capital of France [2].' Use every passage number you rely "
    "on, and do not cite a number you didn't actually use. "
    "If the context does not contain enough information to answer, say so plainly instead "
    "of guessing — do not fabricate a citation. Keep answers concise."
)


def build_rag_prompt(question: str, context_chunks: list[str]) -> str:
    """Assemble the user-turn prompt from retrieved context chunks and the question.

    Chunks are numbered in the same order they're sent to the client as `sources`
    (see app/api/v1/endpoints/query.py), so a citation like [2] in the generated
    answer corresponds directly to `sources[1]` in the response.
    """
    numbered_context = "\n\n".join(
        f"[{i + 1}] {chunk}" for i, chunk in enumerate(context_chunks)
    )
    return (
        f"Context:\n{numbered_context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above, with inline [n] citations."
    )
