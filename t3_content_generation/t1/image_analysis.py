import base64
from pathlib import Path

from commons.constants import OPENAI_HOST
from t3_content_generation._openai_client import OpenAIClientT3
from commons.constants import OPENAI_TERRA_MODEL

LOGO_PATH = Path(__file__).parent / "logo.png"


# https://developers.openai.com/api/docs/guides/images-vision?format=url&lang=curl
# https://developers.openai.com/api/docs/guides/images-vision?format=base64-encoded

#TODO:
# You need to analyse these 2 images:
#   - https://a-z-animals.com/media/2019/11/Elephant-male-1024x535.jpg
#   - in this folder we have 'logo.png', load it as encoded data (see documentation)
# ---
# Hints:
#   - Use OpenAIClientT3 to connect to OpenAI API
#   - Use /v1/chat/completions endpoint
#   - Function to encode image to base64 you can find in documentation
# ---
# In the end load both images (url and base64 encoded 'logo.png'), ask "Generate poem based on images" and se what will happen?
def encode_image(path: Path) -> str:
    with open(path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

logo_data_url = f"data:image/png;base64,{encode_image(LOGO_PATH)}"

ELEPHANT_URL = "https://a-z-animals.com/media/2019/11/Elephant-male-1024x535.jpg"

messages = [
    {
        "role": "user",
        "content": [
            {"type": "text", "text": "Сгенирируй стих на основе картинок"},
            {"type": "image_url", "image_url": {"url": ELEPHANT_URL}},
            {"type": "image_url", "image_url": {"url": logo_data_url}},
        ]
    }
]

client = OpenAIClientT3(OPENAI_HOST + "/v1/chat/completions")
data = client.call(
    print_request=False,
    print_response=False,
    model=OPENAI_TERRA_MODEL,
    messages=messages,
)

print(data["choices"][0]["message"]["content"])