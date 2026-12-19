"""CH04 snapshot: Basic context
Differences from final version:
  - PendingToolCall/ToolConfirmation not present
  - ExecutionContext session/code_env/transfer_to not present
  - AgentResult status/pending_tool_calls not present

    L'ExecutionContext rappresenta il contenitore di tutte le informazioni
    che rappresentano lo stato dell'agente nel corso di una esecuzione
    
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

#from scratch_agents.types import Event
from .types import Event

@dataclass
class ExecutionContext:
    """Central storage for all execution state."""

    # Identifica una execution session
    execution_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    # Lista cronologica di tutti gli eventi durante l'esecuzione
    events: List[Event] = field(default_factory=list)
    # per evitare loops infiniti si tiene conto del conto degli step effettuati
    current_step: int = 0
    # key-value store per memorizzare dati che possono servire nel corso dell'esecuzione (ad es. api keys)
    state: Dict[str, Any] = field(default_factory=dict)
    # Risposta finale al termine dell'esecuzione
    final_result: Optional[str | BaseModel] = None

    def add_event(self, event: Event):
        """Append an event to the execution history."""
        self.events.append(event)

    def increment_step(self):
        """Move to the next execution step."""
        self.current_step += 1


@dataclass
class AgentResult:
    """Result of an agent execution."""
    output: Any  # str | BaseModel
    context: ExecutionContext