import asyncio
import os

from datasets import load_dataset

from gam_agent.agent import Agent, AgentResult
from gam_agent.eval.gaia import GaiaOutput, gaia_prompt
from gam_agent.llm import LlmClient

#from gam_agent.eval.gaia import GaiaOutput, gaia_prompt, run_experiment
from gam_agent.tools.mcp import load_mcp_tools
from gam_agent.utils import display_trace

# Per gestire sia il modello locale che quello aziendale
model_name = os.getenv("LLM_MODEL_NAME")
api_base = os.getenv("LLM_API_BASE_URL")
model = f"openai/{model_name}" if model_name.startswith("hosted_vllm/") else model_name

# Creo LlmClient da passare all'agent
client = LlmClient(
    model=model,
    api_base=api_base,
    api_key=os.getenv("LLM_API_KEY"),
    timeout=float(os.getenv("LLM_TIMEOUT", 120)),
    max_tokens=int(os.getenv("LLM_MAX_TOKENS", 8192)),
    temperature=float(os.getenv("LLM_TEMPERATURE", 0)),
)

# Definisco il metodo per creare l'agent che poi verrà utilizzato per il test sul gaia dataset
def create_gaia_agent(tools: list) -> Agent:
    return Agent(
        model=client,
        tools=tools,
        instructions=gaia_prompt,
        output_type=GaiaOutput,
        max_steps=15,
    )

# Per gestire la contemporaneità delle chiamate creo un semaforo che consente
# l'esecuzione di massimo 3 processi
SEMAPHORE = asyncio.Semaphore(3)
async def solve_problem(agent: Agent, question: str) -> AgentResult:
    async with SEMAPHORE:
        return await agent.run(question)

async def main():
    print("cacca")
    level1_problems = load_dataset("gaia-benchmark/GAIA", "2023_level1", split="validation")
    problems = level1_problems.select(range(10))

    for problem in problems:
        print(problem)

    # Ora creo i tool da tavily 
    tavily_connection = {
        "command": "npx",
        "args": ["-y", "tavily-mcp@latest"],
        "env": {"TAVILY_API_KEY": os.getenv("TAVILY_API_KEY")}
    }

    mcp_tools = await load_mcp_tools(tavily_connection)
    
    agent = create_gaia_agent(mcp_tools)
    result = await agent.run(
        "If Eliud Kipchoge could maintain his marathon pace, "
        "how many thousand hours to reach the Moon?"
    )

    print(f"Answer: {result.output.final_answer}")
    print(f"Steps: {result.context.current_step}")

    display_trace(result.context)

asyncio.run(main())