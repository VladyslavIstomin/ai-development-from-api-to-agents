import base64
import json
from datetime import datetime
from pathlib import Path

import requests

from commons.constants import OPENAI_API_KEY, OPENAI_HOST


# https://developers.openai.com/api/docs/guides/audio#add-audio-to-your-existing-application

#TODO:
# You need to generate answer in audio format based on the audio message:
#   - Create Client that is similar with OpenAIClients but extracts from message audio (instead of content)
#   - Call API
#   - Get response as base64 content, decode and save as .mp3 file
# ---
# Hints:
#   - Use /v1/chat/completions endpoint
#   - Use gpt-4o-audio-preview model
#   - Use modalities=["text", "audio"]
#   - Use audio={"voice": "ballad", "format": "mp3"}
#   - Use similar method to encode audio as you have done for images encoding
audio_path = Path(__file__).parent / "question.mp3"

def encode_audio(path: Path) -> str:
    with open(path, "rb") as audio_file:
        return base64.b64encode(audio_file.read()).decode("utf-8")

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "input_audio",
                "input_audio": {
                    "data": encode_audio(audio_path),
                    "format": "mp3",
                }
            }
        ]
    }
]

body = {
    "model": "gpt-audio",
    "modalities": ["text", "audio"],
    "audio": {"voice": "ballad", "format": "mp3"},
    "messages": messages,
}

headers = {
    "Content-Type": "application/json",
    "Authorization": "Bearer " + OPENAI_API_KEY,
}

response = requests.post(OPENAI_HOST + "/v1/chat/completions", json=body, headers=headers)
if response.status_code != 200:
    raise Exception(f"HTTP status code: {response.status_code}, message: {response.text}")
result = response.json()
message = result["choices"][0]["message"]
audio = message["audio"]["data"]
transcript = message["audio"].get("transcript")

audio_bytes = base64.b64decode(audio)
filename = Path(__file__).parent / f"answer_{datetime.now().strftime('%Y%m%d-%H%M%S')}.mp3"
with open(filename, "wb") as f:
    f.write(audio_bytes)
print(filename)
print(transcript)
