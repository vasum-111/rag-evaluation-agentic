"""
Document ingestion and chunking pipeline.
Supports PDF, TXT, and HTML. Designed for SEC 10-K filings via EDGAR.
"""
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from typing import List
import os


def load_documents(doc_dir: str) -> List[Document]:
    docs = []
    for fname in os.listdir(doc_dir):
        path = os.path.join(doc_dir, fname)
        if fname.endswith(".pdf"):
            loader = PyPDFLoader(path)
        elif fname.endswith(".txt"):
            loader = TextLoader(path)
        else:
            continue
        docs.extend(loader.load())
    return docs


def chunk_documents(docs: List[Document], chunk_size: int = 512,
                    chunk_overlap: int = 64) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(docs)
