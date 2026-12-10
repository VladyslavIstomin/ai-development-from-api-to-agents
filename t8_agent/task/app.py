from commons.constants import OPENAI_API_KEY, ANTHROPIC_API_KEY, OPENAI_TERRA_MODEL, ANTHROPIC_SONNET_MODEL
from commons.models.conversation import Conversation
from commons.models.message import Message
from commons.models.role import Role
from commons.user_service.client import UserServiceClient

from t8_agent.task.agents.anthropic import AnthropicBasedAgent
from t8_agent.task.agents.openai import OpenAIBasedAgent
from t8_agent.task.prompts import SYSTEM_PROMPT
from t8_agent.task.tools.users.create_user_tool import CreateUserTool
from t8_agent.task.tools.users.delete_user_tool import DeleteUserTool
from t8_agent.task.tools.users.get_user_by_id_tool import GetUserByIdTool
from t8_agent.task.tools.users.search_users_tool import SearchUsersTool
from t8_agent.task.tools.users.update_user_tool import UpdateUserTool
from t8_agent.task.tools.web_search import WebSearchTool


def main():
    #TODO:
    # 1. Create UserClient
    # 2. Create list with all tools (WebSearchTool, GetUserByIdTool, SearchUsersTool, CreateUserTool, UpdateUserTool, DeleteUserTool)
    # 3. Create OpenAIBasedAgent with all tools (or AnthropicBasedAgent)
    # 4. Create Conversation
    # 5. Run infinite loop and in loop and:
    #    - get user input from terminal (`input("> ").strip()`)
    #    - Add User message to Conversation
    #    - Call OpenAIClient with conversation history
    #    - Add Assistant message to Conversation and print its content
    user_client = UserServiceClient()
    tools = [
        WebSearchTool(OPENAI_API_KEY),
        GetUserByIdTool(user_client),
        SearchUsersTool(user_client),
        CreateUserTool(user_client),
        UpdateUserTool(user_client),
        DeleteUserTool(user_client),
    ]
    agent = OpenAIBasedAgent(OPENAI_TERRA_MODEL, OPENAI_API_KEY, tools, SYSTEM_PROMPT)
    # agent = AnthropicBasedAgent(ANTHROPIC_SONNET_MODEL, ANTHROPIC_API_KEY, tools, SYSTEM_PROMPT)
    conversation = Conversation()
    print("[APP] ready. Type a request, or 'exit' to quit.")

    while True:
        user_input = input("> ").strip()
        if user_input.lower() in ("exit", "quit"):
            break
        if not user_input:
            continue
        print(f"[APP] user input: {user_input!r}")
        conversation.add_message(Message(role=Role.USER, content=user_input))
        ai_message = agent.get_response(conversation.get_messages(), print_request=True)
        conversation.add_message(ai_message)
        print(f"[APP] conversation now has {len(conversation.get_messages())} messages")
        print(f"AI: {ai_message.content}")

main()
