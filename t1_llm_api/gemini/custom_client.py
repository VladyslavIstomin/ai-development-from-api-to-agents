import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.base_client import AIClient


class CustomGeminiAIClient(AIClient):
    """
    Custom HTTP client for Google Gemini API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, demonstrating how to interact with Gemini's API directly
    and handle its Server-Sent Events (SSE) streaming format.
    """

    @staticmethod
    def _prepare_contents(messages: list[Message]) -> list[dict]:
        # Gemini: роль ассистента называется "model", текст лежит в списке parts
        return [
            {
                "role": "model" if m.role == Role.ASSISTANT else "user",
                "parts": [{"text": m.content}],
            }
            for m in messages
        ]

    def _build_request(self, messages: list[Message]) -> tuple[dict, dict]:
        headers = {"x-goog-api-key": self._api_key, "Content-Type": "application/json"}
        body = {
            "contents": self._prepare_contents(messages),
            "system_instruction": {"parts": [{"text": self._system_prompt}]},
        }
        return headers, body

    @staticmethod
    def _extract_text(data: dict) -> str:
        # `candidates` может отсутствовать (служебный чанк, блокировка), `parts` тоже
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        parts = (candidates[0].get("content") or {}).get("parts") or []
        return "".join(part.get("text", "") for part in parts)

    def response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a synchronous response using raw HTTP POST request.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters like max_tokens (default: 1024).

        Returns:
            Message: The AI's response message.

        Raises:
            ValueError: If the API response contains no candidates.
            Exception: If the HTTP request fails (non-200 status code).

        Note:
            The URL is constructed by appending ':generateContent' to the model endpoint.
            Uses 'x-goog-api-key' header for authentication.
            Response candidates contain content parts that are concatenated.
        """
        #TODO:
        # https://ai.google.dev/gemini-api/docs/text-generation
        # - Prepare headers with api key and content type
        # - Add System prompt
        # - Execute post request to AI API (use `requests`)
        # - Parse response
        # - Print response to console
        # - Return ASSISTANT message
        url = f"{self._endpoint}/{self._model_name}:generateContent"
        headers, body = self._build_request(messages)
        response = requests.post(url, json=body, headers=headers, timeout=60)
        if response.status_code != 200:
            raise Exception(f"HTTP status code: {response.status_code}, message: {response.text}")
        text = self._extract_text(response.json())
        if not text:
            raise ValueError("No output text in response")
        print(text)
        return Message(Role.ASSISTANT, text)

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with Server-Sent Events (SSE).

        The response is streamed using Gemini's SSE format, with text chunks
        printed immediately as they arrive.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters like max_tokens (default: 1024).

        Returns:
            Message: The complete AI response message after all chunks are received.

        Note:
            The URL is constructed with ':streamGenerateContent?alt=sse' endpoint.
            Uses Server-Sent Events (SSE) format where each line starts with "data: ".
            Each SSE chunk contains candidates with content parts.
            Each text chunk is printed to stdout as it arrives.
        """
        #TODO:
        # https://ai.google.dev/gemini-api/docs/text-generation
        # - Prepare headers with api key and content type
        # - Add System prompt
        # - Execute post request to AI API (use `aiohttp`)
        # - Handle stream with chunks
        # - Parse response
        # - Print chunks to console
        # - Return ASSISTANT message
        url = f"{self._endpoint}/{self._model_name}:streamGenerateContent?alt=sse"
        headers, body = self._build_request(messages)
        contents = []
        async with aiohttp.ClientSession() as session:
            async with session.post(url, json=body, headers=headers) as response:
                if response.status != 200:
                    raise Exception(f"HTTP status code: {response.status}, message: {await response.text()}")
                # SSE: строки `data: {json}`, структура как у обычного ответа; маркера конца нет
                async for raw_line in response.content:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    text = self._extract_text(json.loads(line[len("data:"):].strip()))
                    if text:
                        print(text, end="", flush=True)
                        contents.append(text)
        print()
        return Message(Role.ASSISTANT, "".join(contents))
