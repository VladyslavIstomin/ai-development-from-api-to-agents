import os
import sys
import asyncio
import json
from pathlib import Path

from mcp import Resource
from mcp.types import Prompt

from commons.constants import OPENAI_API_KEY, OPENAI_TERRA_MODEL
from commons.models.message import Message
from commons.models.role import Role
from t9_mcp_fundamentals.agent.agent import AgentMCPFundamentals
from t9_mcp_fundamentals.agent.mcp_clients.http import HttpMCPClient
from t9_mcp_fundamentals.agent.mcp_clients.stdio import StdioMCPClient
from t9_mcp_fundamentals.agent.mcp_clients.multi import MultiMCPClient
from t9_mcp_fundamentals.agent.prompts import SYSTEM_PROMPT, WEB_SEARCH_PROMPT


async def main():
    #TODO:
    # 1. Create `HttpMCPClient(mcp_server_url="http://localhost:8005/mcp")` as an async context manager
    #    (`async with ... as mcp_client:`) — all steps below happen inside this block
    # 2. Print Available Resources
    # 3. Print Available Tools
    # 4. Create `AgentMCPFundamentals`
    # 5. Create `messages` list with a single system prompt
    # 6. Print Available Prompts
    # 7. Run an infinite loop:
    #    - get user input with `input("\n> ").strip()`
    #    - if user_input.lower() == 'exit': break
    #    - append Message(role=Role.USER, content=user_input) to `messages`
    #    - call `await agent.get_response(messages)` and append the returned `ai_message` to `messages`

    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    STDIO_SERVER_PATH = PROJECT_ROOT / "t9_mcp_fundamentals" / "mcp_server" / "stdio_server.py"
    client = StdioMCPClient(
        command=sys.executable,
        args=[str(STDIO_SERVER_PATH)],
        env={**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
    )
    # client = HttpMCPClient(mcp_server_url="http://localhost:8005/mcp")

    # Two MCP servers at once: users-management (above) + ddg-mcp-server (web search, docker-compose, :8010)
    ddg_client = HttpMCPClient(mcp_server_url="http://localhost:8010/mcp")
    client = MultiMCPClient([client, ddg_client])

    async with client as mcp_client:
        resources = await mcp_client.get_resources()
        print("Available resources:")
        for resource in resources:
            print(f"  - {resource.uri} ({resource.mime_type})")

        tools = await mcp_client.get_tools()
        print("Available tools:")
        for tool in tools:
            print(f"  - {tool['function']['name']}")

        agent = AgentMCPFundamentals(
            api_key=OPENAI_API_KEY,
            model=OPENAI_TERRA_MODEL,
            tools=tools,
            mcp_client=mcp_client
        )
        messages = [Message(role=Role.SYSTEM, content=SYSTEM_PROMPT + WEB_SEARCH_PROMPT)]

        prompts = await mcp_client.get_prompts()
        print("Available prompts:")
        for prompt in prompts:
            print(f"  - {prompt.name}: {prompt.description}")

        while True:
            user_input = input("\n> ").strip()
            if user_input.lower() == "exit":
                break
            messages.append(Message(role=Role.USER, content=user_input))
            ai_message = await agent.get_response(messages)
            messages.append(ai_message)


if __name__ == "__main__":
    asyncio.run(main())
