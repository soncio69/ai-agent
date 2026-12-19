import asyncio
import os

from dotenv import load_dotenv

from gam_agent.llm import LlmClient, LlmRequest
from gam_agent.types import Message

load_dotenv()

# Il prefisso "openai/" dice a LiteLLM di usare il protocollo OpenAI-compatible
# e di passare al proxy il nome del modello INTATTO (senza strip del prefisso).
# Il prefisso "hosted_vllm/", invece, viene rimosso da LiteLLM e il gateway
# non riconoscerbbe il modello.
# api_base richiede il suffisso "/v1" per l'endpoint OpenAI-compatible.
client = LlmClient(
    model=f"openai/{os.getenv('LLM_MODEL_NAME')}",
    api_base=f"{os.getenv('LLM_API_BASE_URL')}/v1",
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
