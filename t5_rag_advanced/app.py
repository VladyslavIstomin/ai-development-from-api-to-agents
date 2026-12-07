from pathlib import Path

from commons.constants import OPENAI_API_KEY, OPENAI_EMBEDDINGS_ENDPOINT, OPENAI_CHAT_COMPLETIONS_ENDPOINT, OPENAI_EMBEDDINGS_MODEL, OPENAI_TERRA_MODEL
from commons.models.conversation import Conversation
from commons.models.message import Message
from commons.models.role import Role
from t5_rag_advanced.chat.chat_completion_client import ChatCompletionClient
from t5_rag_advanced.embeddings.embeddings_client import EmbeddingsClient
from t5_rag_advanced.embeddings.text_processor import TextProcessor, SearchMode

#TODO:
# Create system prompt with info that it is RAG powered assistant.
# Explain user message structure (firstly will be provided RAG context and the user question).
# Provide instructions that LLM should use RAG Context when answer on User Question, will restrict LLM to answer
# questions that are not related microwave usage, not related to context or out of history scope
SYSTEM_PROMPT = """
You are a helpful assistant for the Microwave Oven DW 395 HCG user manual.

Each user message consists of two blocks:
- `##RAG CONTEXT`: fragments of the manual retrieved for the user's request
- `##USER QUESTION`: the user's actual question

Rules:
- Answer ONLY using information from the RAG CONTEXT and the conversation.
- If the answer is not present in the RAG CONTEXT, do not answer from your own knowledge.
  Reply that you can only help with questions covered by the microwave manual.
- Never answer questions unrelated to the microwave manual.
"""

#TODO:
# Provide structured system prompt, with RAG Context and User Question sections.
USER_PROMPT = """
##RAG CONTEXT:
{context}

##USER QUESTION:
{query}
"""

#TODO:
# - create embeddings client with OPENAI_EMBEDDINGS_MODEL model, OPENAI_EMBEDDINGS_ENDPOINT endpoint and OPENAI_API_KEY
# - create chat completion client with OPENAI_TERRA_MODEL model, OPENAI_CHAT_COMPLETIONS_ENDPOINT endpoint and OPENAI_API_KEY
# - create text processor, DB config: {'host': 'localhost','port': 5433,'database': 'vectordb','user': 'postgres','password': 'postgres'}
# ---
# Create method that will run console chat with such steps:
# - get user input from console
# - retrieve context
# - perform augmentation
# - perform generation
# - it should run in `while` loop (since it is console chat)
embeddings_client = EmbeddingsClient(
    OPENAI_EMBEDDINGS_ENDPOINT,
    OPENAI_EMBEDDINGS_MODEL,
    OPENAI_API_KEY
)
chat_client = ChatCompletionClient(
    OPENAI_CHAT_COMPLETIONS_ENDPOINT,
    OPENAI_TERRA_MODEL,
    OPENAI_API_KEY
)
text_processor = TextProcessor(
    embeddings_client,
    db_config={
        "host": "localhost",
        "port": 5433,
        "database": "vectordb",
        "user": "postgres",
        "password": "postgres",
    }
)



# TODO:
#  PAY ATTENTION THAT YOU NEED TO RUN Postgres DB ON THE 5433 WITH PGVECTOR EXTENSION!
#  RUN docker-compose.yml

if __name__ == "__main__":
    conversation = Conversation()
    conversation.add_message(Message(role=Role.SYSTEM, content=SYSTEM_PROMPT))
    user_input_upload = input("\n Upload document? (y/n): ")
    if user_input_upload.lower() == "y":
        text_processor.process_text_file(
            file_name=str(Path(__file__).parent / "embeddings/microwave_manual.txt"),
            chunk_size=300,
            overlap=40,
            dimensions=384,
            truncate=True,
        )
    while True:
        user_input_search = input("\n Search: ")
        if user_input_search.strip().lower() == "exit":
            break
        if not user_input_search.strip():
            continue

        context = text_processor.search(
            search_mode=SearchMode.COSINE_DISTANCE,
            user_request=user_input_search,
            top_k=5,
            min_score=0.5,
            dimensions=384
        )

        user_prompt = USER_PROMPT.format(context="\n\n".join(context), query=user_input_search)
        conversation.add_message(Message(role=Role.USER, content=user_prompt))
        response = chat_client.get_completion(
            print_request=True,
            messages=conversation.get_messages(),
        )
        print(f"\nAssistant: {response.content}")
        conversation.add_message(response)

