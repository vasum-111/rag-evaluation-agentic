"""
RAG answer generator — grounds response in retrieved context.
"""
from langchain_openai import ChatOpenAI
from langchain.schema import Document
from typing import List


SYSTEM_PROMPT = """You are a precise, factual assistant.
Answer the question based ONLY on the provided context.
If the context does not contain enough information, say "I don't know based on the provided documents."
Do not make up information."""


def generate_answer(query: str, context_docs: List[Document],
                    model: str = "gpt-4o-mini", temperature: float = 0.0) -> dict:
    llm = ChatOpenAI(model=model, temperature=temperature)
    context = "\n\n---\n\n".join([d.page_content for d in context_docs])
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
    ]
    response = llm.invoke(messages)
    return {
        "answer": response.content,
        "source_chunks": [d.metadata for d in context_docs]
    }
