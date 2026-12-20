"""CH04 snapshot: Basic ReAct agent
Differences from final version:
  - __init__: only output_type (callbacks, session, code_execution, sub_agents not present)
  - run(): session not present, confirmation not present, code_env not present, transfer not present
  - step(): before_llm_callbacks not present
  - act(): callbacks not present, confirmation check not present
  - _setup_tools(): only final_answer (execute_python, transfer, memory not present)
  - _prepare_llm_request(): sandbox/skills prompt not present

  Classe principale che definsce un Agent
"""

from __future__ import annotations

import logging
from typing import Any, List, Optional, Type

from pydantic import BaseModel

from .llm import LlmClient, LlmRequest, LlmResponse
from .types import Event, Message, ToolCall, ToolResult
from .tools.base import BaseTool, FunctionTool
from .tools.helpers import format_tool_definition
from .context import AgentResult, ExecutionContext

logger = logging.getLogger(__name__)


class Agent:
    """Tool-calling agent with ReAct loop."""

    def __init__(
        self,
        model: LlmClient,
        tools: List[BaseTool] | None = None,
        instructions: str = "",
        max_steps: int = 10,
        name: str = "agent",
        description: str = "",
        output_type: Optional[Type[BaseModel]] = None,
    ):
        # l'istanza di LmmClient per gestire la comununicazione con llm
        self.model = model
        # il System prompt
        self.instructions = instructions
        # il numero massimo di step da eseguire
        self.max_steps = max_steps
        # Il nome dell'agent
        self.name = name
        self.description = description
        # Se fornito deve essere un Pydantic model che definisce l'output strutturato desiderato
        self.output_type = output_type
        # viene settato settato dinamicamente se viene settato l'output_type
        self.output_tool_name: str | None = None  

        # In fase di inizializzazione registra i tools che l'agent potrà utilizzare
        self.tools = self._setup_tools(tools or [])

    # ------------------------------------------------------------------ #
    # Core loop
    # Punto di accesso per l'esecuzione dell'agent:
    # - riceve la richiesta dell'utente
    # - gestisce l'esecuzione (Think-Act loop)
    # - restituisce la risposta all'utente come AgentResult (con risultato e ExecutionContext)
    # ------------------------------------------------------------------ #

    async def run(
        self,
        user_input: str | None = None,
        context: ExecutionContext | None = None,
        verbose: bool = False,
    ) -> AgentResult:
        """Execute the agent."""
        if context is None:
            context = ExecutionContext()

        # crea un Event con user_input e lo aggiunge al context
        if user_input:
            user_event = Event(
                execution_id=context.execution_id,
                author="user",
                content=[Message(role="user", content=user_input)],
            )
            context.add_event(user_event)

        # Loop di invocazione al metodo step()
        while not context.final_result and context.current_step < self.max_steps:
            await self.step(context, verbose=verbose)

            # Dopo ogni step verifica se l'ultimo evento rappresenta la risposta finale
            if context.events:
                last_event = context.events[-1]
                if self._is_final_response(last_event):
                    context.final_result = self._extract_final_result(last_event)

        return AgentResult(output=context.final_result, context=context)

    # Gestisce il ciclo Think-Act
    async def step(
        self,
        context: ExecutionContext,
        verbose: bool = False,
    ) -> None:
        """Perform one think-act cycle."""

        # Prepara LlmRequest a partire dal ExecutionContext
        llm_request = self._prepare_llm_request(context)
        # Riceve la risposta dall'llm
        llm_response = await self.think(llm_request)

        if verbose:
            self._log_response(llm_response)

        # wrappa la risposta in un Event che viene inserito nell'ExecutionContext
        response_event = Event(
            execution_id=context.execution_id,
            author=self.name,
            content=llm_response.content,
        )
        context.add_event(response_event)

        # Se la risposta contiene tool_call viene invocato act() x eseguire il tool
        tool_calls = [c for c in llm_response.content if isinstance(c, ToolCall)]
        if tool_calls:
            await self.act(context, tool_calls)

        context.increment_step()

    # Riceve LlmRequest, la passa ad LlmClient e ritorna la LlmResponse preparata da LlmClient
    async def think(self, llm_request: LlmRequest) -> LlmResponse:
        """Call the LLM to decide the next action."""
        return await self.model.generate(llm_request)

    # Esegue il tool richiesto dall'llm 
    async def act(
        self,
        context: ExecutionContext,
        tool_calls: List[ToolCall],
    ) -> None:
        """Execute the tools requested by the LLM."""
        # Effettua il mapping tra i nomi dei tools e le istanze degli stessi x il lookup
        tools_dict = {t.name: t for t in self.tools}
        results = []

        # Per ciascuna tool_call estrae il tool corrispondente, lo esegue e salva il risultato
        for tool_call in tool_calls:
            if tool_call.name not in tools_dict:
                results.append(ToolResult(
                    tool_call_id=tool_call.tool_call_id,
                    name=tool_call.name,
                    status="error",
                    content=[f"Tool '{tool_call.name}' not found"],
                ))
                continue

            # Fa il lookup del tool a partire dal nome
            tool_obj = tools_dict[tool_call.name]

            # Esegue il tool passando ad ognuno l'ExecutionContext e gli argomenti 
            try:
                output = await tool_obj(context, **tool_call.arguments)
                results.append(ToolResult(
                    tool_call_id=tool_call.tool_call_id,
                    name=tool_call.name,
                    status="success",
                    content=[output],
                ))
            except Exception as e:
                # In caso di errore, il risultato riporta l'errore riscontrato x essere ritornato all'agent
                results.append(ToolResult(
                    tool_call_id=tool_call.tool_call_id,
                    name=tool_call.name,
                    status="error",
                    content=[str(e)],
                ))

        # Il risultato viene wrappato in un Event che viene aggiunto all'ExecutionContext
        if results:
            tool_event = Event(
                execution_id=context.execution_id,
                author=self.name,
                content=results,
            )
            context.add_event(tool_event)

    # ------------------------------------------------------------------ #
    # Internal methods
    # ------------------------------------------------------------------ #

    # Estrae le informazioni dall'ExecutionContext e crea LlmRequest
    # Questo rappresenta in punto in cui può avvenire il ContextEngieering:
    #
    def _prepare_llm_request(self, context: ExecutionContext) -> LlmRequest:
        """Build an LlmRequest from the current context."""
        flat_contents = []
        for event in context.events:
            flat_contents.extend(event.content)

        instructions = []
        if self.instructions:
            instructions.append(self.instructions)

        # Setta il parametro tool_choice in caso venga richiesto l'output strutturato
        if self.output_tool_name:
            tool_choice = "required"
        elif self.tools:
            tool_choice = "auto"
        else:
            tool_choice = None

        return LlmRequest(
            instructions=instructions,
            contents=flat_contents,
            tools=self.tools,
            tool_choice=tool_choice,
        )

    # Verifica se la risposta contiene la risposta finale (non contiene tool calls o tool result)
    def _is_final_response(self, event: Event) -> bool:
        """Check if this event contains a final response."""
        if self.output_tool_name:
            # For structured output: check if final_answer tool succeeded
            for item in event.content:
                if (
                    isinstance(item, ToolResult)
                    and item.name == self.output_tool_name
                    and item.status == "success"
                ):
                    return True
            return False

        has_tool_calls = any(isinstance(c, ToolCall) for c in event.content)
        has_tool_results = any(isinstance(c, ToolResult) for c in event.content)
      
        return not has_tool_calls and not has_tool_results

    # Itera il contenuto degli eventi per trovare l'assistant message
    def _extract_final_result(self, event: Event) -> Any:
        """Extract the final result from an event."""
        if self.output_tool_name:
            # Extract structured output from final_answer tool result
            for item in event.content:
                if (
                    isinstance(item, ToolResult)
                    and item.name == self.output_tool_name
                    and item.status == "success"
                    and item.content
                ):
                    return item.content[0]

        for item in event.content:
            if isinstance(item, Message) and item.role == "assistant":
                return item.content
        return None

    # Gestisce la logica di valorizzazione della lista dei BaseTool da passare all'llm
    def _setup_tools(self, tools: List[BaseTool]) -> List[BaseTool]:
        """Prepare the tools list, including dynamic tools."""
        tools = list(tools)

        # Se l'output_type è valorizzato (con Pydantic model) viene creato dinalicamente un final_answer_tool
        # che riceve in input il Pydantic model 
        # Questo nuovo tool viene aggiunto alla lista dei tool che vengono passati al modello
        if self.output_type is not None:
            output_schema = self.output_type.model_json_schema()
            output_schema.pop("title", None)
            output_schema.pop("$defs", None)

            tool_definition = format_tool_definition(
                "final_answer",
                "Return the final structured answer matching the required schema.",
                {
                    "type": "object",
                    "properties": {"output": output_schema},
                    "required": ["output"],
                },
            )

            # E' una closure (??)
            captured_type = self.output_type

            def _parse_output(output) -> str:
                if isinstance(output, dict):
                    return captured_type.model_validate(output)
                return output

            # Ritorna lo stesso output strutturato che riceve 
            final_answer_tool = FunctionTool(
                func=_parse_output,
                name="final_answer",
                description="Return the final structured answer matching the required schema.",
                tool_definition=tool_definition,
            )
            tools.append(final_answer_tool)
            self.output_tool_name = "final_answer"

        return tools

    def _log_response(self, response: LlmResponse):
        """Log LLM response for verbose mode."""
        for item in response.content:
            if isinstance(item, Message):
                logger.info(f"[{self.name}] {item.content}")
            elif isinstance(item, ToolCall):
                logger.info(f"[{self.name}] Tool call: {item.name}({item.arguments})")