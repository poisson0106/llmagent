from dependency_injector import containers, providers
from langchain_classic.chains import llm

from llmagent.core.llm_core import LLMCore
from llmagent.service.rag_service import RAGService


class Container(containers.DeclarativeContainer):
    wiring_config = containers.WiringConfiguration(packages=["llmagent.api.v1"])
    llmCore = providers.Singleton(LLMCore)
    ragService = providers.Singleton(RAGService, llmCore=llmCore)

