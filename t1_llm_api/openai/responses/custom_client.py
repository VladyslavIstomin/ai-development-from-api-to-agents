import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.openai.base import BaseOpenAIClient


class CustomOpenAIResponsesClient(BaseOpenAIClient):
    """
    Custom HTTP client for OpenAI Responses API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, demonstrating how to interact with the Responses API directly
    and handle its unique event-based streaming format.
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
            ValueError: If the API response contains no output text.
            Exception: If the HTTP request fails (non-200 status code).

        Note:
            Uses the Responses API format with 'instructions' and 'input' parameters.
            The response is printed to stdout before being returned.
        """
        #TODO:
        # https://developers.openai.com/api/docs/guides/text?lang=curl
        # - Prepare headers with authorization and content type
        # - Prepare input messages
        # - Execute post request to AI API (use `requests`)
        # - Parse response
        # - Print response to console
        # - Return ASSISTANT message
        headers = {"Content-Type": "application/json", "Authorization": self._api_key}
        body = {
            "instructions": self._system_prompt,
            "model": self._model_name,
            "input": [m.to_dict() for m in messages],
        }
        response = requests.post(self._endpoint, json=body, headers=headers)
        if response.status_code != 200:
            raise Exception(f"HTTP status code: {response.status_code}, message: {response.text}")
        result = response.json()
        # В `output` может быть несколько элементов (например, `reasoning` перед `message`),
        # поэтому собираем текст из всех частей `output_text`, а не берём output[0]
        text = "".join(
            part["text"]
            for item in result.get("output", [])
            if item.get("type") == "message"
            for part in item.get("content", [])
            if part.get("type") == "output_text"
        )
        if not text:
            raise ValueError("No output text in response")
        print(text)
        return Message(Role.ASSISTANT, text)

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with event-based streaming.

        The Responses API uses a different SSE format than Chat Completions,
        with explicit event types and data fields.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The complete AI response message after all deltas are received.

        Note:
            Uses event-based Server-Sent Events (SSE) format.
            Listens for 'response.output_text.delta' events to build the response.
            Each line with "event: " specifies the event type, followed by "data: " with the payload.
        """
        #TODO:
        # https://developers.openai.com/api/docs/guides/text?lang=curl
        # - Prepare headers with authorization and content type
        # - Prepare input messages
        # - Execute post request to AI API (use `aiohttp`)
        # - Handle stream with events
        # - Parse response
        # - Print chunks to console
        # - Return ASSISTANT message
        headers = {"Content-Type": "application/json", "Authorization": self._api_key}
        body = {
            "instructions": self._system_prompt,
            "model": self._model_name,
            "input": [m.to_dict() for m in messages],
            "stream": True,
        }
        contents = []
        async with aiohttp.ClientSession() as session:
            async with session.post(self._endpoint, json=body, headers=headers) as response:
                if response.status != 200:
                    raise Exception(f"HTTP status code: {response.status}, message: {await response.text()}")
                async for raw_line in response.content:
                    line = raw_line.decode("utf-8").strip()
                    # Строки `event: ...` и пустые пропускаем: тип события дублируется в JSON в поле `type`
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[len("data:"):].strip())
                    event_type = event.get("type")
                    if event_type == "response.output_text.delta":
                        delta = event.get("delta")
                        if delta:
                            print(delta, end="", flush=True)
                            contents.append(delta)
                    elif event_type == "response.completed":
                        break
                    elif event_type in ("response.failed", "error"):
                        raise Exception(f"Stream error: {event}")
        print()
        return Message(Role.ASSISTANT, "".join(contents))
