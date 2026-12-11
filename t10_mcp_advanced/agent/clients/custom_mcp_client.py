import base64
import json
import uuid
from typing import Optional, Any
import aiohttp


PROTOCOL_VERSION = "2026-07-28"
CLIENT_INFO = {
    "name": "my-custom-mcp-client",
    "version": "1.0.0"
}

class CustomMCPClient:
    """Pure Python MCP client without external MCP libraries (stateless MCP, protocol version 2026-07-28)"""

    def __init__(self, mcp_server_url: str) -> None:
        self.server_url = mcp_server_url
        self.http_session: Optional[aiohttp.ClientSession] = None

    @classmethod
    async def create(cls, mcp_server_url: str) -> 'CustomMCPClient':
        """Async factory method to create and connect CustomMCPClient"""
        instance = cls(mcp_server_url)
        await instance.connect()
        return instance

    @staticmethod
    def _encode_header_value(value: str) -> str:
        """Header values must be plain visible ASCII, otherwise they are sent as `=?base64?{value}?=`"""
        is_plain_ascii = value.isascii() and value.isprintable() and value == value.strip()
        looks_like_base64_sentinel = value.startswith("=?base64?") and value.endswith("?=")
        if is_plain_ascii and not looks_like_base64_sentinel:
            return value
        return f"=?base64?{base64.b64encode(value.encode('utf-8')).decode('ascii')}?="

    async def _send_request(self, method: str, params: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Send JSON-RPC request to MCP server"""
        #TODO:
        # 1. Check session is present
        # 2. Prepare request body and don't forget to add parameters there if they are present. Sample of request body see in README (MCP Protocol Details -> Request Format)
        #    There is no session, so `params` of every request must contain `_meta` with:
        #       - "io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION
        #       - "io.modelcontextprotocol/clientInfo": CLIENT_INFO
        #       - "io.modelcontextprotocol/clientCapabilities": {}
        # 3. Prepare headers dict. Remember that according to protocol MCP Server Accept application/json and text/event-stream
        #    Protocol version and method must be mirrored into `MCP-Protocol-Version` and `Mcp-Method` headers
        # 4. For `tools/call` add `Mcp-Name` header with tool name (use `self._encode_header_value`)
        # 5. Make POST request using `self.http_session.post()` as `response` with:
        #       - url: self.server_url
        #       - json: request_data
        #       - headers: headers
        #    And:
        #       - Get `content_type` from `response.headers.get('content-type', '').lower()`
        #       - If `'text/event-stream' in content_type`:
        #           - call `await self._parse_sse_response_streaming(response)` and assign to `response_data`
        #       - Elif `'application/json' in content_type`:
        #           - call `await response.json()` and assign to `response_data` (errors with 4xx status are also JSON)
        #       - Otherwise raise RuntimeError(f"Unexpected response (HTTP {response.status}): {await response.text()}")
        #       - If "error" in `response_data`, extract `error = response_data["error"]` and raise RuntimeError(f"MCP Error {error['code']}: {error['message']}")
        #       - If `resultType` of the result is not "complete" raise RuntimeError(f"Unsupported resultType: {result_type}")
        #       - Return `response_data`
        request_params = dict(params or {})
        request_params["_meta"] = {
            "io.modelcontextprotocol/protocolVersion": PROTOCOL_VERSION,
            "io.modelcontextprotocol/clientInfo": CLIENT_INFO,
            "io.modelcontextprotocol/clientCapabilities": {},
        }
        request_data = {"jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": method, "params": request_params}

        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                   "MCP-Protocol-Version": PROTOCOL_VERSION, "Mcp-Method": method}
        if method == "tools/call":
            headers["Mcp-Name"] = self._encode_header_value(request_params["name"])

        async with self.http_session.post(self.server_url, json=request_data, headers=headers) as response:
            content_type = response.headers.get("content-type", "").lower()
            if "text/event-stream" in content_type:
                response_data = await self._parse_sse_response_streaming(response)
            elif "application/json" in content_type:
                response_data = await response.json()  # 4xx-ошибки тоже JSON
            else:
                raise RuntimeError(f"Unexpected response (HTTP {response.status}): {await response.text()}")
            if "error" in response_data:
                error = response_data["error"]
                raise RuntimeError(f"MCP Error {error['code']}: {error['message']}")
            result_type = response_data.get("result", {}).get("resultType")
            if result_type != "complete":
                raise RuntimeError(f"Unsupported resultType: {result_type}")
            return response_data

    async def _parse_sse_response_streaming(self, response: aiohttp.ClientResponse) -> dict[str, Any]:
        """Parse Server-Sent Events response with streaming"""
        #TODO:
        # Response stream sample:
        # event: message
        # data: {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "some tool call result"}], "resultType": "complete"}}
        # ---
        # 1. Make async loop from the `response.content`
        #       - create `line_str` from `line.decode('utf-8').strip()`
        #       - if line doesn't start with 'data:' skip iteration (with continue). This skips empty lines, comments (`:`) and `event:` lines
        #       - extract data part: `data_part = line_str[5:].strip()` (remove 'data:' prefix), if it is empty skip iteration
        #       - in try block parse it: `message = json.loads(data_part)`, on json.JSONDecodeError skip iteration
        #       - if "id" in `message`, return `message`. The server may send notifications (e.g. progress) before
        #         the final response, only the response has `id`
        # 2. raise RuntimeError("No JSON-RPC response found in SSE stream")
        async for line in response.content:
            line_str = line.decode("utf-8").strip()
            if not line_str.startswith("data:"):
                continue
            data_part = line_str[5:].strip()
            if not data_part:
                continue
            try:
                message = json.loads(data_part)
            except json.JSONDecodeError:
                continue
            if "id" in message:  # уведомления (прогресс) id не имеют
                return message
        raise RuntimeError("No JSON-RPC response found in SSE stream")

    async def connect(self) -> None:
        """Create HTTP session and discover MCP server (no handshake and no session in stateless MCP)"""
        #TODO:
        # 1. Set up aiohttp.ClientTimeout with `total=30, connect=10`
        # 2. Set up aiohttp.TCPConnector with `limit=100, limit_per_host=10`
        # 3. Set up HTTP session: `self.http_session = aiohttp.ClientSession(timeout=timeout, connector=connector)`
        # 4. Try-except block:
        #       - Call `await self._send_request("server/discover")`, get "result" from response and assign to `discover_result`
        #       - Get `supported_versions` from `discover_result.get("supportedVersions", [])`
        #       - If PROTOCOL_VERSION not in `supported_versions` raise
        #         RuntimeError(f"Server doesn't support {PROTOCOL_VERSION}, supported versions: {supported_versions}")
        #       - Print `discover_result` (capabilities and info of MCP Server): `print(json.dumps(discover_result, indent=2))`
        # 5. Catch Exception as `e`, call `await self.close()` and raise RuntimeError(f"Failed to connect to MCP server: {e}")
        self.http_session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=30, connect=10),
            connector=aiohttp.TCPConnector(limit=100, limit_per_host=10),
        )
        try:
            response = await self._send_request("server/discover")
            discover_result = response.get("result")
            supported_versions = discover_result.get("supportedVersions", [])
            if PROTOCOL_VERSION not in supported_versions:
                raise RuntimeError(f"Server doesn't support {PROTOCOL_VERSION}, supported versions: {supported_versions}")
            print(json.dumps(discover_result, indent=2))
        except Exception as e:
            await self.close()
            raise RuntimeError(f"Failed to connect to MCP server: {e}")

    async def close(self) -> None:
        """Close HTTP session"""
        if self.http_session:
            await self.http_session.close()
            self.http_session = None

    async def get_tools(self) -> list[dict[str, Any]]:
        """Get available tools from MCP server"""
        #TODO:
        # 1. Check if session is present
        # 2. Send request with method `tools/list`
        # 3. Extract tools from response. See response sample in the spec: https://modelcontextprotocol.io/specification/2026-07-28/server/tools#listing-tools
        # 4. Return list with dicts with tool schemas. It should be provided according to OpenAI specification
        # https://platform.openai.com/docs/guides/function-calling#defining-functions
        if not self.http_session:
            return []
        response = await self._send_request(method="tools/list")
        tools_result = response.get("result", []).get('tools')
        return [{
            "type": "function",
            "function": {
                "name": tool.get("name"),
                "description": tool.get("description"),
                "parameters": tool.get("inputSchema")
            }
        } for tool in tools_result]

    async def call_tool(self, tool_name: str, tool_args: dict[str, Any]) -> Any:
        """Call a specific tool on the MCP server"""
        #TODO:
        # 1. Check if `self.http_session` is None, raise RuntimeError("MCP client not connected. Call connect() first.") if so
        # 2. print(f"    Calling `{tool_name}` with {tool_args}")
        # 3. Create `params` dictionary with:
        #       - "name": tool_name
        #       - "arguments": tool_args
        # 4. Call `await self._send_request("tools/call", params)` and assign to `response`
        #       response sample:
        #       {
        #           "jsonrpc": "2.0",
        #           "id": 1,
        #           "result": {
        #               "content": [
        #                   {
        #                       "type": "text",
        #                       "text": "some tool call result"
        #                   }
        #                ],
        #               "isError": false,
        #               "resultType": "complete"
        #           }
        #       }
        # 5. Extract content using walrus operator: `if content:= response["result"].get("content", [])`
        # 6. Extract first item using walrus operator: `if item := content[0]`
        # 7. Extract text result: `text_result = item.get("text", "")`
        # 8. print(f"    ⚙️: {text_result}\n")
        # 9. Return `text_result`
        # 10. If no content found, return "Unexpected error occurred!"
        if self.http_session is None:
            raise RuntimeError("MCP client not connected. Call connect() first.")

        print(f"Calling `{tool_name}` with {tool_args}")
        params = {"name": tool_name, "arguments": tool_args}
        response = await self._send_request(method="tools/call", params=params)
        if content := response["result"].get("content", []):
            if item := content[0]:
                text_result = item.get("text", "")
                print(f"    ⚙️: {text_result}\n")
                return text_result
        else:
            return "Unexpected error occurred!"
