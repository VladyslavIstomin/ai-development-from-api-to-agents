from typing import Any

import requests

from commons.constants import OPENAI_RESPONSES_ENDPOINT, OPENAI_TERRA_MODEL
from t8_agent.task.tools.base import BaseTool


class WebSearchTool(BaseTool):

    def __init__(self, open_ai_api_key: str):
        self.__api_key = f"Bearer {open_ai_api_key}"
        self.__endpoint = OPENAI_RESPONSES_ENDPOINT

    @property
    def name(self) -> str:
        #TODO: Provide tool name as `web_search_tool`
        return "web_search_tool"

    @property
    def description(self) -> str:
        #TODO: Provide description of this tool
        return (
            "Searches the web and returns a text summary. Use it to find up-to-date or public information, "
            "for example facts about a person (to fill in a new user's profile)."
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        #TODO: Provide tool params Schema (it applies `request` string to search by)
        return {
            "type": "object",
            "properties": {
                "request": {
                    "type": "string",
                    "description": "The search query or question to search for on the web",
                }
            },
            "required": ["request"],
        }

    def execute(self, arguments: dict[str, Any]) -> str:
        #TODO:
        # https://developers.openai.com/api/docs/guides/tools-web-search
        # 1. Make POST call to `OPENAI_TERRA_MODEL` with request "tools": [{"type": "web_search"}],
        # 4. Check if response status is 200 and if yes then return message content, otherwise return `f"Error: {response.status_code} {response.text}"`
        headers = {"Content-Type": "application/json", "Authorization": self.__api_key}
        body = {
            "model": OPENAI_TERRA_MODEL,
            "input": arguments["request"],
            "tools": [{"type": "web_search"}],
        }
        response = requests.post(self.__endpoint, json=body, headers=headers)
        if response.status_code == 200:
            for item in response.json().get("output", []):
                if item.get("type") == "message":
                    for block in item.get("content", []):
                        if block.get("type") == "output_text":
                            return block["text"]
            return "Error: no text in the web search response"
        return f"Error: {response.status_code}, {response.text}"