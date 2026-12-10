import json
from typing import Any

import requests

from commons.constants import ANTHROPIC_ENDPOINT
from commons.models.message import Message
from commons.models.role import Role
from t8_agent.task.agents._base import BaseAgent
from t8_agent.task.tools.base import BaseTool


class AnthropicBasedAgent(BaseAgent):

    def __init__(self, model: str, api_key: str, tools: list[BaseTool] | None = None, system_prompt: str | None = None):
        super().__init__(model, api_key, tools, system_prompt)
        #TODO:
        # 1. Set `self._endpoint` to `ANTHROPIC_ENDPOINT`
        # 2. Build `self._tools_schemas` using `tool.anthropic_schema` for each tool in `tools`
        #    Note: Anthropic uses a flat schema format — see `BaseTool.anthropic_schema`
        # 3. Print `self._endpoint` and `self._tools_schemas` (use json.dumps with indent=4)
        self._endpoint = ANTHROPIC_ENDPOINT
        self._tools_schemas = [tool.anthropic_schema for tool in (tools or [])]
        self._trace("INIT", f"AnthropicBasedAgent model={model}, endpoint={self._endpoint}")
        self._trace("INIT", f"tools registered: {list(self._tools_dict)}; system prompt: {len(system_prompt or '')} chars")

    def get_response(self, messages: list[Message], print_request: bool = True, _round: int = 1) -> Message:
        #TODO:
        # 1. Build headers: `x-api-key: self._api_key`, `anthropic-version: 2023-06-01`,
        #    `Content-Type: application/json`
        # 2. Convert messages to Anthropic format using `_to_anthropic_messages(messages)`
        # 3. Build request_data: model, max_tokens=8096, messages, tools
        # 4. If `self._system_prompt` is set — add `"system": self._system_prompt` to request_data
        # 5. If `print_request` — print `self._endpoint` and the REQUEST payload
        # 6. POST to `self._endpoint` with headers and json body
        # 7. On HTTP 200:
        #    a. Get `content` blocks and `stop_reason`, print RESPONSE
        #    b. Extract text: first block where type == "text" (use next() with default None)
        #    c. Extract tool_use blocks: filter blocks where type == "tool_use"
        #    d. Build `ai_response` as Message(role=Role.ASSISTANT, content=text,
        #       tool_calls=content_blocks if tool_use_blocks else None)
        #    e. If `stop_reason == "tool_use"`:
        #       - Append `ai_response` to `messages`
        #       - Call `_process_tool_calls(tool_use_blocks)` and extend `messages`
        #       - Recurse: return `self.get_response(messages, print_request)`
        #    f. Otherwise return `ai_response`
        # 8. On error — raise Exception with status code and response text
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        request_data = {
            "model": self._model,
            "max_tokens": 8096,
            "messages": self._to_anthropic_messages(messages),
            "tools": self._tools_schemas,
        }
        if self._system_prompt:
            request_data["system"] = self._system_prompt

        if print_request:
            internal = [m.role.value for m in messages]
            sent = [m["role"] for m in request_data["messages"]]
            self._trace(f"ROUND {_round} | шаг 1 SEND", f"POST {self._endpoint}, {len(self._tools_schemas)} tool schemas, system prompt separate")
            self._trace("   internal history", f"{internal}")
            self._trace("   sent to API     ", f"{sent}  (TOOL -> 'user' with tool_result blocks)")

        response = requests.post(self._endpoint, headers=headers, json=request_data)
        if response.status_code == 200:
            data = response.json()
            content_blocks = data["content"]
            stop_reason = data["stop_reason"]
            if print_request:
                kinds = [b["type"] for b in content_blocks]
                self._trace(f"ROUND {_round} | шаг 2 RECEIVE", f"HTTP 200, stop_reason={stop_reason}, content blocks={kinds}")

            text = next((b["text"] for b in content_blocks if b["type"] == "text"), None)
            tool_use_blocks = [b for b in content_blocks if b["type"] == "tool_use"]

            ai_response = Message(
                role=Role.ASSISTANT,
                content=text,
                tool_calls=content_blocks if tool_use_blocks else None,  # храним ВСЕ блоки целиком
            )

            if print_request:
                if text:
                    self._trace(f"ROUND {_round} | шаг 2 RECEIVE", f"model text: {self._short(text)}")
                for b in tool_use_blocks:
                    self._trace(f"ROUND {_round} | шаг 3 TOOL REQUEST", f"{b['name']}({self._short(b['input'])})")

            if stop_reason == "tool_use":
                messages.append(ai_response)
                messages.extend(self._process_tool_calls(tool_use_blocks))
                if print_request:
                    self._trace(f"ROUND {_round} | шаг 5 LOOP", f"history now has {len(messages)} messages -> calling model again")
                return self.get_response(messages, print_request, _round + 1)
            if print_request:
                self._trace("FINAL", "no tool calls -> final answer returned to the app")
            return ai_response

        raise Exception(f"HTTP {response.status_code}: {response.text}")

    def _to_anthropic_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        #TODO: Convert internal Message list to Anthropic API format.
        # Walk the list with an index `i` (while loop):
        # - Role.TOOL: group consecutive TOOL messages into one user message:
        #   {"role": "user", "content": [{"type": "tool_result", "tool_use_id": ..., "content": ...}, ...]}
        # - Role.ASSISTANT: if msg.tool_calls is set use it as content (replays the full content blocks
        #   so Anthropic can correlate tool results), otherwise use msg.content as content
        # - Other roles: {"role": msg.role.value, "content": msg.content}
        # Return the resulting list
        result = []
        i = 0
        while i < len(messages):
            msg = messages[i]

            if msg.role == Role.TOOL:
                tool_results = []
                while i < len(messages) and messages[i].role == Role.TOOL:  # собираем подряд идущие
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": messages[i].tool_call_id,
                        "content": messages[i].content,
                    })
                    i += 1
                result.append({"role": "user", "content": tool_results})
                continue

            if msg.role == Role.ASSISTANT:
                content = msg.tool_calls if msg.tool_calls else msg.content  # воспроизводим блоки как были
                result.append({"role": "assistant", "content": content})
            else:
                result.append({"role": msg.role.value, "content": msg.content})
            i += 1
        return result

    def _process_tool_calls(self, tool_use_blocks: list[dict[str, Any]]) -> list[Message]:
        #TODO:
        # For each block in tool_use_blocks:
        # 1. Extract `tool_use_id` from block["id"]
        # 2. Extract `function_name` from block["name"]
        # 3. Get `arguments` from block["input"] — it is already a dict, no json.loads needed
        # 4. Call `_call_tool(function_name, arguments)` and store the result
        # 5. Append Message(role=Role.TOOL, name=function_name, tool_call_id=..., content=result)
        # 6. Print the function name and result
        # Return the list of tool messages
        tool_messages = []
        for block in tool_use_blocks:
            tool_use_id = block["id"]
            function_name = block["name"]
            arguments = block["input"]  # уже dict, json.loads не нужен
            self._trace("TOOL EXEC", f"{function_name} args={arguments}")
            result = self._call_tool(function_name, arguments)
            tool_messages.append(Message(role=Role.TOOL, name=function_name, tool_call_id=tool_use_id, content=result))
            self._trace("TOOL RESULT", f"{function_name} -> {len(str(result))} chars: {self._short(result)}")
        return tool_messages

    def _call_tool(self, function_name: str, arguments: dict[str, Any]) -> str:
        #TODO:
        # 1. Look up the tool by `function_name` in `self._tools_dict`
        # 2. If found — call `tool.execute(arguments)` and return the result
        # 3. If not found — return `f"Unknown function: {function_name}"`
        tool = self._tools_dict.get(function_name)
        if tool:
            return tool.execute(arguments)
        return f"Unknown function: {function_name}"