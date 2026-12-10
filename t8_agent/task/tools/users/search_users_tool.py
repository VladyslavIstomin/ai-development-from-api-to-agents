from typing import Any

from t8_agent.task.tools.users.base import BaseUserServiceTool


MAX_RESULT_CHARS = 12000  # ~3-4k tokens: protects the model context and provider rate limits


class SearchUsersTool(BaseUserServiceTool):

    @property
    def name(self) -> str:
        #TODO: Provide tool name as `search_users`
        return "search_users"

    @property
    def description(self) -> str:
        #TODO: Provide description of this tool
        return  (
            "Searches users by name, surname, email and/or gender. All parameters are optional and "
            "case-insensitive; a value matches as a substring. Several parameters are combined with AND."
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        #TODO:
        # Provide tool params Schema:
        # - name: str
        # - surname: str
        # - email: str
        # - gender: str
        # None of them are required (see UserClient.search_users method)
        return {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "User first name, e.g. John"},
                "surname": {"type": "string", "description": "User last name, e.g. Smith"},
                "email": {"type": "string", "description": "User email or part of it"},
                "gender": {"type": "string", "description": "User gender, e.g. female, male"},
            },
            "required": [],
        }

    def execute(self, arguments: dict[str, Any]) -> str:
        #TODO:
        # 1. Call user_client search_users (with `**arguments`) and return its results
        # 2. Optional: You can wrap it with `try-except` and return error as string `f"Error while searching users: {str(e)}"`
        try:
            result = self._user_client.search_users(**arguments)
            if len(result) > MAX_RESULT_CHARS:
                cut = result[:MAX_RESULT_CHARS].rsplit("\n", 1)[0]  # do not cut in the middle of a line
                return (
                    f"{cut}\n\n[RESULT TRUNCATED: showing only the first {len(cut)} of {len(result)} characters. "
                    "Many users matched. Tell the user the list is partial and ask to narrow the search "
                    "(name, surname, email).]"
                )
            return result
        except Exception as e:
            return f"Error while searching users: {str(e)}"
