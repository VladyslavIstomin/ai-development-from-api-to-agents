import json
from typing import Any

import requests

from commons.constants import OPENAI_CHAT_COMPLETIONS_ENDPOINT
from commons.models.message import Message
from commons.models.role import Role
from t8_agent.task.agents._base import BaseAgent
from t8_agent.task.tools.base import BaseTool


class OpenAIBasedAgent(BaseAgent):

    def __init__(self, model: str, api_key: str, tools: list[BaseTool] | None = None, system_prompt: str | None = None):
        super().__init__(model, api_key, tools, system_prompt)
        #TODO:
        # 1. Format `self._api_key` as a Bearer token: `f"Bearer {api_key}"`
        # 2. Build `self._tools_schemas` using `tool.openai_schema` for each tool in `tools`
        # 3. Set `self._endpoint` to `OPENAI_CHAT_COMPLETIONS_ENDPOINT`
        # 4. Print `self._endpoint` and `self._tools_schemas` (use json.dumps with indent=4)
        self._api_key = f"Bearer {api_key}"
        self._tools_schemas = [tool.openai_schema for tool in (tools or [])]
        self._endpoint = OPENAI_CHAT_COMPLETIONS_ENDPOINT
        self._trace("INIT", f"OpenAIBasedAgent model={model}, endpoint={self._endpoint}")
        self._trace("INIT", f"tools registered: {list(self._tools_dict)}; system prompt: {len(system_prompt or '')} chars")

    def get_response(self, messages: list[Message], print_request: bool = True, _round: int = 1) -> Message:
        #TODO:
        # 1. Build `request_messages`: if `self._system_prompt` is set, prepend a
        #    Message(role=Role.SYSTEM, content=self._system_prompt) to `messages` —
        #    do NOT store it in `messages` itself (local to this API call only)
        # 2. Build headers: `Authorization: self._api_key`, `Content-Type: application/json`
        # 3. Build request_data with `model`, serialized `request_messages` (.to_dict()), `tools`, and
        #    `reasoning_effort="none"` (GPT-5.6 supports function tools in Chat Completions only without reasoning)
        # 4. If `print_request` — print `self._endpoint` and the REQUEST payload
        # 5. POST to `self._endpoint` with headers and json body
        # 6. On HTTP 200:
        #    a. Get `choices[0]`, print RESPONSE
        #    b. Extract `content` and `tool_calls` from `choices[0]["message"]`
        #    c. Build `ai_response` as Message(role=Role.ASSISTANT, content=..., tool_calls=...)
        #    d. If `finish_reason == "tool_calls"`:
        #       - Append `ai_response` to `messages`
        #       - Call `_process_tool_calls(tool_calls)` and extend `messages` with the result
        #       - Recurse: return `self.get_response(messages, print_request)`
        #    e. Otherwise return `ai_response`
        # 7. On error — raise Exception with status code and response text
        # системный промпт живёт только в этом вызове, в `messages` не попадает
        request_messages = list(messages)
        if self._system_prompt:
            request_messages = [Message(role=Role.SYSTEM, content=self._system_prompt)] + request_messages

        headers = {"Authorization": self._api_key, "Content-Type": "application/json"}
        request_data = {
            "model": self._model,
            "messages": [m.to_dict() for m in request_messages],
            "tools": self._tools_schemas,
            "reasoning_effort": "none",  # GPT-5.6 поддерживает function tools в Chat Completions только без reasoning
        }

        if print_request:
            roles = [m.role.value for m in request_messages]
            self._trace(f"ROUND {_round} | шаг 1 SEND", f"POST {self._endpoint}: {len(request_messages)} messages {roles}, "
                                                 f"{len(self._tools_schemas)} tool schemas")

        response = requests.post(self._endpoint, headers=headers, json=request_data)

        if response.status_code == 200:
            data = response.json()
            choice = data["choices"][0]
            if print_request:
                self._trace(f"ROUND {_round} | шаг 2 RECEIVE", f"HTTP 200, finish_reason={choice['finish_reason']}")

            message = choice["message"]
            content = message.get("content")
            tool_calls = message.get("tool_calls")
            ai_response = Message(role=Role.ASSISTANT, content=content, tool_calls=tool_calls)

            if print_request:
                if content:
                    self._trace(f"ROUND {_round} | шаг 2 RECEIVE", f"model text: {self._short(content)}")
                for tc in tool_calls or []:
                    self._trace(f"ROUND {_round} | шаг 3 TOOL REQUEST",
                                f"{tc['function']['name']}({self._short(tc['function']['arguments'])})")

            if choice["finish_reason"] == "tool_calls":
                messages.append(ai_response)  # 1. ответ модели с запросом вызова
                messages.extend(self._process_tool_calls(tool_calls))  # 2. результаты инструментов
                if print_request:
                    self._trace(f"ROUND {_round} | шаг 5 LOOP", f"history now has {len(messages)} messages -> calling model again")
                return self.get_response(messages, print_request, _round + 1)  # 3. рекурсия

            if print_request:
                self._trace("FINAL", "no tool calls -> final answer returned to the app")
            return ai_response

        raise Exception(f"HTTP {response.status_code}: {response.text}")

    def _process_tool_calls(self, tool_calls: list[dict[str, Any]]) -> list[Message]:
        #TODO:
        # For each tool_call in tool_calls:
        # 1. Extract `tool_call_id` from tool_call["id"]
        # 2. Extract `function_name` from tool_call["function"]["name"]
        # 3. Parse `arguments` with `json.loads(tool_call["function"]["arguments"])`
        # 4. Call `_call_tool(function_name, arguments)` and store the result
        # 5. Append Message(role=Role.TOOL, name=function_name, tool_call_id=..., content=result)
        # 6. Print the function name and result
        # Return the list of tool messages
        tool_messages = []
        for tool_call in tool_calls:
            tool_call_id = tool_call["id"]
            function_name = tool_call["function"]["name"]
            arguments = json.loads(tool_call["function"]["arguments"])  # OpenAI даёт аргументы СТРОКОЙ

            self._trace("TOOL EXEC", f"{function_name} args={arguments}")
            result = self._call_tool(function_name, arguments)
            tool_messages.append(
                Message(role=Role.TOOL, name=function_name, tool_call_id=tool_call_id, content=result)
            )
            self._trace("TOOL RESULT", f"{function_name} -> {len(str(result))} chars: {self._short(result)}")
        return tool_messages

    def _call_tool(self, function_name, arguments):
        tool = self._tools_dict.get(function_name)
        if tool:
            return tool.execute(arguments)
        return f"Unknown function: {function_name}"
