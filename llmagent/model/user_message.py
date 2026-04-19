from email import message

from pydantic import BaseModel


class UserMessage(BaseModel):
    threadId: str | None
    userId: str | None
    message: str