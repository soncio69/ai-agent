import asyncio
import os
from typing import List, Literal

from dotenv import load_dotenv
from pydantic import BaseModel

from gam_agent.agent import Agent
from gam_agent.llm import LlmClient

load_dotenv()


class SentimentAnalysis(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float
    key_phrases: List[str]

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
agent = Agent(
    model=client,
    tools=[],
    instructions="Analyze the sentiment of the provided text.",
    output_type=SentimentAnalysis
)

async def main():

    result = await agent.run("This product exceeded my expectations! Highly recommend.")
    print(f"Sentiment: {result.output.sentiment}")  
    print(f"Confidence: {result.output.confidence}") 
    print(f"Key phrases: {result.output.key_phrases}")

asyncio.run(main())