import asyncio
import os
from dotenv import load_dotenv

from pydantic import BaseModel
from typing import Literal, List

from gam_agent.agent import Agent
from gam_agent.llm import LlmClient
load_dotenv()


class SentimentAnalysis(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float
    key_phrases: List[str]

client = LlmClient(
model=f"openai/{os.getenv('LLM_MODEL_NAME')}",
api_base=f"{os.getenv('LLM_API_BASE_URL')}/v1",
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

    print("cacca")
    result = await agent.run("This product exceeded my expectations! Highly recommend.")
    print(f"Sentiment: {result.output.sentiment}")      # "positive"
    print(f"Confidence: {result.output.confidence}")    # 0.92
    print(f"Key phrases: {result.output.key_phrases}")  # ["exceeded expectations", "highly recommend"]

asyncio.run(main())