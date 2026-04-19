import re

from fastapi import FastAPI

from llmagent.core.container import Container
from llmagent.core.logging_config import setup_logging
from llmagent.api.v1 import v1router

logger = setup_logging("llmagent")


def createAPP():
    logger.info("Creating FastAPI application")
    fastApi = FastAPI()
    fastApi.container = Container() # type: ignore
    logger.info("Container initialized")
    fastApi.include_router(v1router.router)
    logger.info("Router included")

    return fastApi

app = createAPP()
