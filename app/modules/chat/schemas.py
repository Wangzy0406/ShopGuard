from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class Ask(BaseModel):
    thread_id: UUID
    query: str = Field(min_length=1, max_length=500)
    action: Literal["confirm", "cancel"] | None = None
