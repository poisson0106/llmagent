from langchain_community.retrievers import BM25Retriever
from langchain_core.vectorstores import VectorStoreRetriever

from dataclasses import dataclass


@dataclass
class Context:
    bm25Retriever: BM25Retriever
    denseRetriever: VectorStoreRetriever