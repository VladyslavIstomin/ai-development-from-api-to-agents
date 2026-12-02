import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.openai.base import BaseOpenAIClient


class CustomOpenAIClient(BaseOpenAIClient):
    """
    Custom HTTP client for OpenAI Chat Completions API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, providing more control over the HTTP layer and demonstrating
    how to interact with the API directly.
    """

    def response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a synchronous response using raw HTTP POST request.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The AI's response message.

        Raises:
            ValueError: If the API response contains no choices.
            Exception: If the HTTP request fails (non-200 status code).

        Note:
            The system prompt is automatically prepended to the messages.
            The response is printed to stdout before being returned.
        """
        #TODO:
        # https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
        # - Prepare headers with authorization and content type
        # - Prepare message history with System prompt
        # - Execute post request to AI API (use `requests`)
        # - Parse response
        # - Print response to console
        # - Return ASSISTANT message
        headers = {"Content-Type": "application/json", "Authorization": self._api_key}
        json_body = {
            "model": self._model_name,
            "messages": self._prepare_messages(messages),
        }
        response = requests.post(self._endpoint, json=json_body, headers=headers)
        if response.status_code != 200:
            raise Exception(f"HTTP status code: {response.status_code}, message: {response.text}")
        result = response.json()

        if not result["choices"]:
            raise ValueError("Empty choices in response")
        content = result["choices"][0]["message"]["content"]
        print(content)
        return Message(content=content, role=Role.ASSISTANT)

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with Server-Sent Events (SSE).

        The response is streamed token-by-token using OpenAI's SSE format,
        with each chunk printed immediately as it arrives.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The complete AI response message after all chunks are received.

        Note:
            The system prompt is automatically prepended to the messages.
            Each token is printed to stdout as it arrives.
            Uses Server-Sent Events (SSE) format where each line starts with "data: ".
        """
        #TODO:
        # https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create (Streaming tab)
        # - Prepare headers with authorization and content type
        # - Prepare message history with System prompt
        # - Execute post request to AI API (use `aihttp`)
        # - Handle stream with chunks
        # - Parse response
        # - Print chunks to console
        # - Return ASSISTANT message
        headers = {"Content-Type": "application/json", "Authorization": self._api_key}
        json_body = {
            "model": self._model_name,
            "messages": self._prepare_messages(messages),
            "stream": True,
        }
        contents = []
        async with aiohttp.ClientSession() as session:
            async with session.post(self._endpoint, json=json_body, headers=headers) as response:
                if response.status != 200:
                    raise Exception(f"HTTP status code: {response.status}, message: {await response.text()}")

                # SSE: строки вида `data: {json}`, между событиями пустые строки, в конце `data: [DONE]`
                async for raw_line in response.content:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:"):].strip()
                    if data == "[DONE]":
                        break

                    chunk = json.loads(data)
                    # В служебных чанках `choices` может быть пустым, а `delta.content` отсутствовать/быть None
                    if not chunk.get("choices"):
                        continue
                    delta = chunk["choices"][0].get("delta", {}).get("content")
                    if delta:
                        print(delta, end="", flush=True)
                        contents.append(delta)
        print()
        return Message(role=Role.ASSISTANT, content="".join(contents))

