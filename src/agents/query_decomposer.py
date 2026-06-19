"""
Agentic query decomposition for multi-part questions.
Decomposes complex queries, retrieves independently, then synthesizes.
"""
from langchain_openai import ChatOpenAI
from typing import List
import json


DECOMPOSE_PROMPT = """Given a complex question, decompose it into 2-4 simpler sub-questions
that can each be answered independently from a document corpus.
Return a JSON array of strings. Example: ["sub-question 1", "sub-question 2"]
Question: {question}"""


def decompose_query(question: str, model: str = "gpt-4o-mini") -> List[str]:
    llm = ChatOpenAI(model=model, temperature=0.0)
    response = llm.invoke(DECOMPOSE_PROMPT.format(question=question))
    try:
        return json.loads(response.content)
    except json.JSONDecodeError:
        return [question]  # fallback: treat as single query


def agentic_rag(question: str, vectorstore, generate_fn,
                max_steps: int = 4) -> dict:
    """Multi-step RAG: decompose → retrieve per sub-query → synthesize."""
    sub_questions = decompose_query(question)
    sub_answers = []

    for sq in sub_questions[:max_steps]:
        from src.rag.retriever import retrieve
        docs = retrieve(vectorstore, sq, k=5)
        result = generate_fn(sq, docs)
        sub_answers.append({"question": sq, "answer": result["answer"]})

    # Synthesize final answer
    synthesis_prompt = f"""Based on these partial answers, synthesize a complete response to: "{question}"

Partial answers:
{chr(10).join([f"Q: {sa['question']}" + chr(10) + f"A: {sa['answer']}" for sa in sub_answers])}"""

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    final = llm.invoke(synthesis_prompt)
    return {
        "final_answer": final.content,
        "sub_questions": sub_questions,
        "sub_answers": sub_answers,
        "llm_calls": len(sub_questions) + 1
    }
