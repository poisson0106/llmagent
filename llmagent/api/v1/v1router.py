from typing import Annotated

from dependency_injector.wiring import Provide, inject
from fastapi import APIRouter, Depends

from llmagent.core.container import Container
from llmagent.core.logging_config import setup_logging
from llmagent.model.user_message import UserMessage
from llmagent.service.rag_service import RAGService

logger = setup_logging("llmagent.api")

router = APIRouter()

@router.post("/v1/chat/rag")
@inject
async def chatRAG(userMessage: UserMessage,
                  ragService: Annotated[RAGService, Depends(Provide[Container.ragService])]):
    logger.info(f"Received chat request: {userMessage.message}")
    result = await ragService.chatWithRAG(userMessage.message)
    logger.info("Chat request completed")
    return result