from langchain.tools import ToolRuntime, tool
from langchain_community.retrievers import BM25Retriever
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document

from llmagent.core.context import Context
from llmagent.core.llm_core import LLMCore
from llmagent.core.logging_config import setup_logging


logger = setup_logging("llmagent.rag_tools")


@tool(description="Search documents using hybrid BM25 and dense retrieval with RRF fusion. Use this for any question about the knowledage base.")
def hybridSearch(query: str, runtime: ToolRuntime[Context]) -> str: # type: ignore
    logger.info(f"Hybrid search invoked with query: {query}")
    bm25Results = runtime.context.bm25Retriever.invoke(query)
    denseResults = runtime.context.denseRetriever.invoke(query)
    fusedResults = reciprocalRankFusion([bm25Results, denseResults], k=5)
    logger.debug(f"Hybrid search returned {len(fusedResults)} results")
    return "\n".join([doc.page_content for doc in fusedResults[:5]])

def reciprocalRankFusion(resultsList, k: int = 5):
    scores: dict[str, float] = {}
    docMap: dict[str, Document] = {}
    for results in resultsList:
        for rank, doc in enumerate(results):
            key = doc.page_content
            scores[key] = scores.get(key, 0) + 1 / (k + rank + 1)
            docMap[key] = doc
    return [docMap[key] for key in sorted(scores, key=scores.__getitem__, reverse=True)]