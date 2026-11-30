import os, asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI
from semantic_kernel import Kernel
from semantic_kernel.functions import kernel_function

load_dotenv()

ENDPOINT = ""
AGENT_NAME = ""
API_KEY = ""

client = AsyncOpenAI(
    base_url=f"{ENDPOINT}/openai/v1/",
    api_key=API_KEY,
    default_headers={"api-key":API_KEY },
)

class FoundryAgentPlugin:
    def __init__(self):
        self.last_response_id = None

    @kernel_function(description="Ask the Foundry agent a question.")
    async def ask_agent(self, question: str) -> str:
        if self.last_response_id is None:
            resp = await client.responses.create(
                input=question,
                extra_body={"agent_reference": {"name": AGENT_NAME, "type": "agent_reference"}},
            )
        else:
            resp = await client.responses.create(
                input=question,
                previous_response_id=self.last_response_id,
                extra_body={"agent_reference": {"name": AGENT_NAME, "type": "agent_reference"}},
            )
        self.last_response_id = resp.id
        return resp.output_text

async def main():
    kernel = Kernel()
    kernel.add_plugin(FoundryAgentPlugin(), plugin_name="foundry")

    for q in ["how many gold medals indai won in asain games 2026"]:
        result = await kernel.invoke(plugin_name="foundry", function_name="ask_agent", question=q)
        print(f"User: {q}\nAgent: {result}\n")

asyncio.run(main())