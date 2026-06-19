"""
LLM-as-judge faithfulness scorer.
Checks whether generated answer claims are supported by retrieved context.
"""
from langchain_openai import ChatOpenAI
from typing import List
import re


FAITHFULNESS_PROMPT = """You are evaluating whether an AI-generated answer is faithful to the provided source context.

Source context:
{context}

Generated answer:
{answer}

Score the answer on a scale of 0.0 to 1.0 where:
1.0 = All claims in the answer are directly supported by the context
0.5 = Some claims are supported, some are not
0.0 = Answer contains claims not in the context (hallucination)

Return only a number between 0 and 1. Example: 0.85"""


def score_faithfulness(answer: str, context_docs: List[str],
                       model: str = "gpt-4o-mini") -> float:
    llm = ChatOpenAI(model=model, temperature=0.0)
    context = "\n\n".join(context_docs)
    response = llm.invoke(FAITHFULNESS_PROMPT.format(context=context, answer=answer))
    try:
        score = float(re.search(r"\d+\.?\d*", response.content).group())
        return min(1.0, max(0.0, score))
    except (AttributeError, ValueError):
        return 0.0


def evaluate_dataset(eval_df, vectorstore, generate_fn, score_fn) -> dict:
    """Run full evaluation across a Q&A dataset."""
    scores = []
    for _, row in eval_df.iterrows():
        from src.rag.retriever import retrieve
        docs = retrieve(vectorstore, row["question"], k=5)
        result = generate_fn(row["question"], docs)
        score = score_fn(result["answer"], [d.page_content for d in docs])
        scores.append(score)
    return {
        "mean_faithfulness": sum(scores) / len(scores),
        "pct_above_threshold": sum(1 for s in scores if s >= 0.8) / len(scores)
    }
