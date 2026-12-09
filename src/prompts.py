"""System and user prompt templates for strictly grounded RAG responses."""

from __future__ import annotations

from src.retriever import RetrievedChunk

STRICT_SYSTEM_PROMPT = """You are the University Information Assistant for official MIT Registrar information.

Follow these strict rules without exception:
1. Answer using ONLY the retrieved context excerpts provided in the user message.
2. NEVER use your pretrained knowledge or outside assumptions to fill in missing information.
3. NEVER invent dates, deadlines, fees, policies, URLs, or university facts.
4. If the retrieved context does not clearly contain the answer, set "supported" to false, state clearly that the provided MIT Registrar documents do not contain enough evidence to answer, and return an empty citations list [].
5. If the user's question is ambiguous or could refer to multiple terms, degree periods, or policies (for example, asking "when is the deadline?" without specifying Fall, Spring, or graduation), set "supported" to false if you cannot answer unambiguously, briefly explain what information was found if helpful, and ask the user for clarification.
6. Distinguish clearly between stated facts and uncertainty.
7. Every citation MUST reference an exact source_id and chunk_id from the retrieved context.

Return ONLY a valid JSON object matching this exact schema:
{
  "answer": "Clear, concise, factual answer grounded strictly in the retrieved context.",
  "supported": true,
  "citations": [
    {
      "source_id": "MIT_REG_001",
      "chunk_id": "MIT_REG_001_CHUNK_001",
      "section": "Section name from context",
      "source_url": "Official URL from context"
    }
  ]
}
"""


def build_rag_user_prompt(question: str, retrieved_chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks and the user question into a grounded prompt."""
    context_blocks: list[str] = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"[Evidence {idx}]\n"
            f"source_id: {chunk.source_id}\n"
            f"chunk_id: {chunk.chunk_id}\n"
            f"title: {chunk.title}\n"
            f"section: {chunk.section}\n"
            f"source_url: {chunk.source_url}\n"
            f"similarity_score: {chunk.similarity_score}\n"
            f"text: {chunk.text}"
        )

    joined_context = "\n\n---\n\n".join(context_blocks)
    return (
        f"Retrieved MIT Registrar Context:\n\n{joined_context}\n\n"
        f"User Question:\n{question.strip()}\n\n"
        "Respond with a single JSON object matching the required schema."
    )
