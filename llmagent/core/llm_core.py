from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.checkpoint.memory import MemorySaver

from llmagent.core.logging_config import setup_logging

logger = setup_logging("llmagent.llm_core")


class LLMCore:
    __llmModel = ChatOpenAI
    __checkPointer = MemorySaver
    __llmEmbeddingModel = OpenAIEmbeddings
    __vectorStore = InMemoryVectorStore

    def __init__(self):
        logger.info("Initializing LLMCore")
        self.__llmModel = ChatOpenAI(
            model="google/gemma-4-e4b",
            api_key="sk-xxx",  # type: ignore
            base_url="http://localhost:1234/v1",
            temperature=0.1
        )
        logger.debug("LLM model initialized: google/gemma-4-e4b")

        self.__llmEmbeddingModel = OpenAIEmbeddings(
            model="text-embedding-nomic-embed-text-v1.5",
            api_key="sk-xxx",  # type: ignore
            base_url="http://localhost:1234/v1",
            check_embedding_ctx_length=False
        )
        logger.debug("Embedding model initialized: jina-embeddings-v5-text-small-retrieval")

        self.__vectorStore = InMemoryVectorStore(
            self.__llmEmbeddingModel # type: ignore
        ) # type: ignore
        logger.info("LLMCore initialized successfully")

    def getLLMModel(self) -> ChatOpenAI:
        return self.__llmModel # pyright: ignore[reportReturnType]

    def getLLMEmbeddingModel(self):
        return self.__llmEmbeddingModel

    def getVectorStore(self):
        return self.__vectorStore