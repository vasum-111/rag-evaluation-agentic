# RAG System with Evaluation Harness and Agentic Workflow

> Production-grade RAG Q&A system over domain documents (SEC 10-K filings) with a rigorous evaluation framework measuring retrieval quality + answer faithfulness, plus an agentic decomposition layer for complex multi-part queries.

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Portfolio](https://img.shields.io/badge/portfolio-vasumekala--portfolio.netlify.app-orange)](https://vasumekala-portfolio.netlify.app)

## Business Problem

Internal knowledge assistants (policy docs, compliance manuals, filings) are increasingly built on RAG — but most prototypes skip rigorous evaluation, leading to **hallucination and low trust** from end users, especially in regulated industries where a wrong answer has real consequences.

## Solution

Build a RAG pipeline over SEC 10-K filings with:
1. **Retrieval evaluation**: Precision@K, Recall@K, MRR against a ground-truth Q&A set
2. **Faithfulness scoring**: LLM-as-judge checks whether generated answers are grounded in retrieved context
3. **Agentic extension**: Multi-step retrieval for complex multi-part queries — compare single-pass vs. agentic on hard eval questions

## Architecture

```
SEC 10-K PDFs (EDGAR)
       ↓
Document Chunking (512 tokens, 64 overlap)
       ↓
Sentence-Transformer Embeddings
       ↓
FAISS Vector Store
       ↓
Query → Single-pass RAG ──────────────────────→ Answer
     ↘                                          ↗
      → Agent: Decompose → Sub-queries → Synthesize

       ↓
Evaluation Harness
  ├── Retrieval: Precision@5, Recall@5, MRR
  └── Generation: Faithfulness Score (LLM-as-judge)
```

## Key Components

| Component | Description |
|-----------|-------------|
| `src/ingestion/document_loader.py` | PDF/text loading + chunking |
| `src/rag/retriever.py` | FAISS vector store retrieval |
| `src/rag/generator.py` | Grounded answer generation |
| `src/agents/query_decomposer.py` | Multi-step agentic RAG |
| `src/evaluation/retrieval_metrics.py` | Precision@K, Recall@K, MRR |
| `src/evaluation/faithfulness_scorer.py` | LLM-as-judge faithfulness |

## Dataset

**SEC EDGAR 10-K Filings** (public, free):
- API: https://efts.sec.gov/LATEST/search-index?q=%2210-K%22&dateRange=custom
- Or use: `edgar-tool` Python package

Documents placed in `data/docs/`. Ground-truth Q&A eval set in `data/eval_set/eval_qa.csv`.

## Quickstart

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here

# Ingest documents + build vector store
python src/ingestion/ingest.py --doc_dir data/docs/ --output data/vectorstore/

# Single-pass RAG
python src/rag/query.py --question "What are the main risk factors for Apple in 2023?"

# Agentic RAG (multi-part question)
python src/agents/run_agent.py --question "Compare Apple and Microsoft's revenue growth and R&D spend in 2023."

# Run full evaluation
python src/evaluation/run_eval.py --eval_set data/eval_set/eval_qa.csv
```

## Results (TBD)

| Mode | Faithfulness | Precision@5 | Recall@5 | LLM Calls |
|------|-------------|------------|---------|----------|
| Single-pass RAG | — | — | — | 1 |
| Agentic decomposition | — | — | — | ~4 |

## Expected Impact

> "The agentic decomposition approach improved faithfulness scores by X percentage points on multi-part questions (Y% of the eval set) compared to single-pass RAG, at a cost of Z× more LLM calls — a tradeoff worth making for complex analytical queries but not for simple factual lookups."

## Skills Demonstrated

- RAG pipeline engineering (LangChain, FAISS, sentence-transformers)
- LLM evaluation methodology (retrieval metrics + LLM-as-judge)
- Agentic query decomposition
- Production cost/quality tradeoff reasoning
- Applied to a regulated-industry domain (SEC filings)

---
*Part of Vasu Mekala's Data Science Portfolio — [vasumekala-portfolio.netlify.app](https://vasumekala-portfolio.netlify.app)*
