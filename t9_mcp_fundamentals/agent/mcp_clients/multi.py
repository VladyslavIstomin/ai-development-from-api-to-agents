from contextlib import AsyncExitStack
from typing import Any

from t9_mcp_fundamentals.agent.mcp_clients.base import MCPClient


class MultiMCPClient(MCPClient):
    """Combines several MCP clients (MCP is 1 client <-> 1 server) behind the single MCPClient interface.

    The agent keeps talking to ONE client; this class knows which server owns which tool
    and routes every call to the right one (`tool name -> client` map, like `_tools_dict` in t8).
    """

    def __init__(self, clients: list[MCPClient]) -> None:
        super().__init__()
        self.clients = clients
        self._tool_to_client: dict[str, MCPClient] = {}
        self._stack: AsyncExitStack | None = None

    async def __aenter__(self):
        self._stack = AsyncExitStack()
        for client in self.clients:
            await self._stack.enter_async_context(client)  # connect to every server
        # `self.client` stays None on purpose: the real sessions live inside the wrapped clients
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._stack:
            await self._stack.__aexit__(exc_type, exc_val, exc_tb)  # disconnect from all servers
            self._stack = None

    async def get_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        self._tool_to_client = {}
        for client in self.clients:
            for tool in await client.get_tools():
                name = tool["function"]["name"]
                if name in self._tool_to_client:
                    print(f"⚠️ Tool name collision: '{name}' is already provided by another server, skipping this one")
                    continue
                self._tool_to_client[name] = client
                tools.append(tool)
        return tools

    async def call_tool(self, tool_name: str, tool_args: dict[str, Any]) -> Any:
        client = self._tool_to_client.get(tool_name)
        if client is None:
            raise ValueError(f"Unknown tool: {tool_name}")
        return await client.call_tool(tool_name, tool_args)

    async def get_resources(self):
        return [r for client in self.clients for r in await client.get_resources()]

    async def get_prompts(self):
        return [p for client in self.clients for p in await client.get_prompts()]

    async def get_prompt(self, name: str) -> str:
        for client in self.clients:
            if any(p.name == name for p in await client.get_prompts()):
                return await client.get_prompt(name)
        raise ValueError(f"Unknown prompt: {name}")
