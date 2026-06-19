"""
Vector store retriever using FAISS + sentence-transformers.
"""
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from typing import List


def build_vectorstore(chunks: List[Document],
                      model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> FAISS:
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    return FAISS.from_documents(chunks, embeddings)


def retrieve(vectorstore: FAISS, query: str, k: int = 5) -> List[Document]:
    return vectorstore.similarity_search(query, k=k)
