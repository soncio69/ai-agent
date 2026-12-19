import asyncio
import os

from dotenv import load_dotenv

from gam_agent.llm import LlmClient, LlmRequest
from gam_agent.types import Message

load_dotenv()

# Configurazione letta interamente dal .env (nome variabili senza riferimenti
# a specifici ambienti). Due esempi di configurazione:
#
#   Gateway LiteLLM remoto (protocollo OpenAI-compatible):
#     LLM_API_BASE_URL=http://<host>:4000/v1
#     LLM_MODEL_NAME=hosted_vllm/<model>
#     LLM_API_KEY=sk-...
#
#   Ollama locale:
#     LLM_API_BASE_URL=http://localhost:11434
#     LLM_MODEL_NAME=ollama_chat/<model>
#     LLM_API_KEY=ollama

model_name = os.getenv("LLM_MODEL_NAME")
api_base = os.getenv("LLM_API_BASE_URL")

# Il gateway LiteLLM (prefisso hosted_vllm/) richiede il wrap openai/ e /v1;
# per Ollama (prefisso ollama_chat/) LiteLLM gestisce già il provider.
model = f"openai/{model_name}" if model_name.startswith("hosted_vllm/") else model_name

client = LlmClient(
    model=model,
    api_base=api_base,
    api_key=os.getenv("LLM_API_KEY"),
    timeout=float(os.getenv("LLM_TIMEOUT", 120)),
    max_tokens=int(os.getenv("LLM_MAX_TOKENS", 8192)),
    temperature=float(os.getenv("LLM_TEMPERATURE", 0)),
)

# Build request
request = LlmRequest(
    instructions=["You are a helpful assistant."],
    contents=[Message(role="user", content="What is 2 + 2?")],
)


# generate() è async: serve asyncio.run per eseguire la coroutine
async def main():
    response = await client.generate(request)

    if response.error_message:
        print(f"LLM error: {response.error_message}")
        return

    # Response contains the answer
    for item in response.content:
        if isinstance(item, Message):
            print(item.content)  # "4"


asyncio.run(main())
