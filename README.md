# ai-agent

Progetto didattico per costruire **AI Agent da zero** in Python, sviluppato capitolo per capitolo (vedi i notebook `Ch2`–`Ch4`). Il framework interno si chiama `gam_agent`.

## Struttura

### Notebook didattici
- `Ch2_LLM_API.ipynb` — chiamate base alle LLM API
- `Ch3_Tools_call.ipynb` — function/tool calling
- `Ch4_ReAct-agent.ipynb` — agente ReAct completo

### `gam_agent/` — il mini-framework
- **`types.py`** — tipi base Pydantic: `Message`, `ToolCall`, `ToolResult` (unione `ContentItem`), tracciati in `Event` (autore + timestamp).
- **`context.py`** — `ExecutionContext`: stato di una esecuzione (id, cronologia eventi, contatore step anti-loop, store key-value, risultato finale) e `AgentResult`.
- **`llm.py`** — layer di comunicazione con l'LLM via **LiteLLM** (multi-provider): `LlmRequest`/`LlmResponse`, conversione in formato API (`build_messages`), `generate()` per l'agente e `ask()` per prompt one-shot con output strutturato.
- **`agent.py`** — classe `Agent`: loop **ReAct** (think → act) con `max_steps`, esecuzione tool con gestione errori, supporto a `output_type` Pydantic tramite il tool dinamico `final_answer`.
- **`tools/base.py`** — astrazione `BaseTool` + `FunctionTool` (wrappa funzioni Python) e decoratore `@tool`.
- **`tools/helpers.py`** — generazione automatica dello schema parametri dalla firma/type hints, formato tool definition OpenAI.
- **`tools/mcp.py`** — integrazione **MCP (Model Context Protocol)**: carica i tool remoti da un MCP server e li wrappa come `FunctionTool` locali.

### Altro
- **`tavily_mcp_server.py`** — server MCP di esempio (FastMCP, trasporto stdio) che espone un tool `search_web` basato sull'API **Tavily**.

## Flusso di esecuzione

1. L'utente passa un input → `ExecutionContext` riceve un evento `user`.
2. L'`Agent` costruisce un `LlmRequest` (instructions + storia + tools) e chiama l'LLM.
3. Se l'LLM risponde con `ToolCall`, l'agente esegue i tool (locali o MCP) e aggiunge i `ToolResult` al contesto.
4. Il ciclo si ripete finché l'LLM produce una risposta finale senza tool call (o invoca `final_answer` con `output_type`), rispettando `max_steps`.

## Setup

```bash
# richiede uv (https://docs.astral.sh/uv/) e Python >= 3.12
uv sync

# se sei dietro proxy aziendale con certificato non riconosciuto:
uv sync --native-tls        # oppure: uv settings set native-tls true

# variabili d'ambiente (.env): chiavi per LLM provider e Tavily
# es. OPENAI_API_KEY=... / TAVILY_API_KEY=...
```

## Esecuzione

> **Nota:** eseguire sempre i moduli con `-m` dalla root del progetto.
> Lanciare direttamente `python gam_agent/test2.py` mette `gam_agent/` sul
> `sys.path` e il file `types.py` del package va a mascherare il modulo
> standard `types`, rompendo l'interprete.

### Con uv

```bash
uv run python -m gam_agent.test2
```

### Con Python (usando il .venv creato da uv, o il proprio ambiente)

```bash
# dalla root del progetto
.venv/Scripts/python.exe -m gam_agent.test2     # Windows
.venv/bin/python -m gam_agent.test2             # Linux/macOS

# oppure con un ambiente che abbia già le dipendenze installate
python -m gam_agent.test2
```

### Avvio del server MCP Tavily

```bash
uv run tavily_mcp_server.py
```
