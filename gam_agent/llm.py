"""LLM communication layer for the scratch_agents framework."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Type, Union

from litellm import acompletion
from pydantic import BaseModel, Field

from .types import ContentItem, Message, ToolCall, ToolResult
from .tools.base import BaseTool

"""
Serve come area di passaggio tra quanto presente in ExecutionContext e quanto viene passato all'llm
E' qui che avviene il context engieering
"""
class LlmRequest(BaseModel):
    """Request object for LLM calls."""
    model_config = {"arbitrary_types_allowed": True}

    # Contiene una lista di SystemPrompt (più flessibile di un'unica stringa)
    instructions: List[str] = Field(default_factory=list)
    # Contiene la storia delle conversazioni come Lista di ContentItem (messages+toolcall+toolResult)
    contents: List[ContentItem] = Field(default_factory=list)
    # Lista dei tools disponibili (come BaseTool)
    tools: List[BaseTool] = Field(default_factory=list)
    # Controlla come avviene la selezione dei tools da parte dell'llm 
    # serve per forzare l'uso dei tool in caso di output strutturato (che richiede l'utilizzo del tool dedicato)
    # "auto" = decide llm
    # "required" = richiede tool use
    tool_choice: Optional[str] = None
    # nome del modello
    model_id: Optional[str] = None

    def append_instructions(self, text: str) -> None:
        """Append a single instruction string to the instructions list."""
        self.instructions.append(text)

    """
    Serve per standardizzare la risposta dell'llm prima di ritornarla all'agent.
    """
class LlmResponse(BaseModel):
    """Response object from LLM calls."""

    # Contiene una lista di ConterItem
    content: List[ContentItem] = Field(default_factory=list)
    # Serve per gestire gli errori (network error, rate limits...)
    error_message: Optional[str] = None
    # Traccia l'utilizzo di token da parte dell'llm
    usage_metadata: Dict[str, Any] = Field(default_factory=dict)

"""
    Metodo che trasforma il contenuto di LlmRequest nel formato atteso da LLM API.
    La complessità è data dal fatto che OpenAI API vuole assistant messages + tool in un singolo messaggio
    mentre si trovano in 2 distinti ContentItems.

"""
def build_messages(request: LlmRequest) -> List[dict]:
    """Convert LlmRequest to API message format."""
    messages = []

    for instruction in request.instructions:
        messages.append({"role": "system", "content": instruction})

    # Itera su tutti i contentItems e a seconda della tipologia li gestisce in modo specifico
    for item in request.contents:
        if isinstance(item, Message):
            messages.append({"role": item.role, "content": item.content})

        elif isinstance(item, ToolCall):
            tool_call_dict = {
                "id": item.tool_call_id,
                "type": "function",
                "function": {
                    "name": item.name,
                    "arguments": json.dumps(item.arguments),
                },
            }
            # I toolCalls vengono uniti al precedente assistant messagge (sono consecutivi)
            # se c'è un toolcall senza un precedente assistant message ne viene creato uno con content=null
            if messages and messages[-1]["role"] == "assistant":
                messages[-1].setdefault("tool_calls", []).append(tool_call_dict)
            else:
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [tool_call_dict],
                })

        elif isinstance(item, ToolResult):
            messages.append({
                "role": "tool",
                "tool_call_id": item.tool_call_id,
                "content": str(item.content[0]) if item.content else "",
            })

    return messages

"""
Gestisce il raccordo tra LlmRequest, LlmResponse e l'effettiva LLM API.
Grazie all'utilizzo di Litellm è possibile gestire più provider
"""
class LlmClient:
    """Client for LLM API calls using LiteLLM."""

    def __init__(self, model: str, **config):
        self.model = model
        self.config = config

    # Serve ad orchestrare l'API Call
    
    async def generate(self, request: LlmRequest) -> LlmResponse:
        """Generate a response from the LLM."""
        try:
            # Crea la lista dei messaggi da LlmRequest
            messages = build_messages(request)
            # Estrae i tools
            tools = [t.tool_definition for t in request.tools] if request.tools else None

            # Invoca il metodo acompletion di litellm e fa il parsing della risposta    
            response = await acompletion(
                model=self.model,
                messages=messages,
                tools=tools,
                **({"tool_choice": request.tool_choice} if request.tool_choice else {}),
                **self.config,
            )

            return self._parse_response(response)
        except Exception as e:
            return LlmResponse(error_message=str(e))

    async def ask(
        self,
        prompt: str,
        response_format: Optional[Type[BaseModel]] = None,
    ) -> Union[str, BaseModel]:
        """Convenience method for one-shot prompts with optional structured output."""
        if response_format is not None:
            schema_text = json.dumps(response_format.model_json_schema())
            instruction = (
                f"{prompt}\n\nRespond ONLY with valid JSON matching this schema:\n"
                f"{schema_text}"
            )
        else:
            instruction = prompt

        request = LlmRequest(
            model_id=self.model,
            instructions=[instruction],
            contents=[Message(role="user", content="Please respond.")],
        )
        response = await self.generate(request)
        if response.error_message:
            raise RuntimeError(f"LLM request failed: {response.error_message}")

        text = ""
        for item in response.content:
            if isinstance(item, Message):
                text = item.content
                break

        if response_format is None:
            return text

        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned.rsplit("```", 1)[0]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].lstrip()
        return response_format.model_validate_json(cleaned.strip())

    def _build_messages(self, request: LlmRequest) -> List[dict]:
        """Backwards-compatible thin wrapper around module-level build_messages."""
        return build_messages(request)

    """
        Converte le risposte dell'llm nel formato atteso. Gestisce sia TextResponse che Toolcalls
    """
    def _parse_response(self, response) -> LlmResponse:
        """Convert API response to LlmResponse."""
        choice = response.choices[0]
        content_items = []

        if choice.message.content:
            content_items.append(Message(
                role="assistant",
                content=choice.message.content,
            ))

        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                content_items.append(ToolCall(
                    tool_call_id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments),
                ))

        return LlmResponse(
            content=content_items,
            usage_metadata={
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            },
        )