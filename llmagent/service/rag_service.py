from typing import List

from langchain.agents import create_agent
from langchain_classic.retrievers import bm25
from langchain_core.documents import Document
from sqlalchemy import desc

from llmagent.core.context import Context
from llmagent.core.llm_core import LLMCore
from llmagent.core.logging_config import setup_logging
from langchain_community.retrievers import BM25Retriever
from langchain.tools import tool

from llmagent.tools.rag_tools import hybridSearch

logger = setup_logging("llmagent.rag_service")


class RAGService:
    def __init__(self, llmCore: LLMCore):
        logger.info("Initializing RAGService")
        self.__llmCore = llmCore
        self.docs = [
            Document(page_content="Telsa Model 3 Long Range costs $45,990."),
            Document(page_content="Telsa Model Y starts at $54,990."),
            Document(page_content="Electric cars are better for the environment than gasoline cars."),
        ]
        logger.debug(f"Loaded {len(self.docs)} documents into knowledge base")



    async def chatWithRAG(self, userMessage: str):
        logger.info(f"Chat with RAG invoked with message: {userMessage}")
        agent = create_agent(tools=[hybridSearch],
            model=self.__llmCore.getLLMModel(),
            system_prompt="You are a helpful assistant for answering questions about the knowledge base. Use the provided tool to search for relevant information in the knowledge base to answer the user's question. Always use the tool to retrieve information before answering, and base your answer solely on the retrieved information. If the retrieved information does not contain the answer, respond with 'I don't know.'",
            context_schema=Context
        )

        vectorStore = self.__llmCore.getVectorStore()
        vectorStore.add_documents(self.docs) # type: ignore
        bm25Retriever = BM25Retriever.from_documents(self.docs, k=5)
        denseRetriever = vectorStore.as_retriever(search_kwargs={"k": 5}) # type: ignore
        response = await agent.ainvoke({
            "messages": [{"role": "user", "content": userMessage}],
        }, context=Context(bm25Retriever=bm25Retriever, denseRetriever=denseRetriever)) # type: ignore
        logger.info("Chat with RAG completed")

        return response["messages"][-1].content
        