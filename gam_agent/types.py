"""
Contiene i tipi di dati che possono essere contenuti nell'ExecutionContext:
-  Message : messaggi di testo in una conversazione tra utente umano e llm
- tool_calls : invocazione di un tool da parte dell'llm
- tool_response : risultato dell'invocazione del tool che viene restituito all'llm
"""

from __future__ import annotations

import uuid
from typing import List, Literal, Union

from pydantic import BaseModel, Field
from datetime import datetime


class Message(BaseModel):
    """A text message in the conversation."""
    type: Literal["message"] = "message"
    role: Literal["system", "user", "assistant"]
    content: str


class ToolCall(BaseModel):
    """LLM's request to execute a tool."""
    type: Literal["tool_call"] = "tool_call"
    tool_call_id: str # consente di collegare la chiamata al tool con corrispondente risultato
    name: str
    arguments: dict


class ToolResult(BaseModel):
    """Result from tool execution."""
    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str
    status: Literal["success", "error"]
    content: list


ContentItem = Union[Message, ToolCall, ToolResult]

# I content types sopra riportati sono wrappati dalla classe Event che serve per tracciare a scopo di analisi
# sia CHI ha prodotto l'evento che QUANDO è stato prodotto

class Event(BaseModel):
    """A recorded occurrence during agent execution."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    execution_id: str
    timestamp: float = Field(default_factory=lambda: datetime.now().timestamp())
    author: str  # "user" or agent name
    content: List[ContentItem] = Field(default_factory=list)