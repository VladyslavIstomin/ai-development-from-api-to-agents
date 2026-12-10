from typing import Any

from t8_agent.task.tools.users.base import BaseUserServiceTool

class DeleteUserTool(BaseUserServiceTool):

    @property
    def name(self) -> str:
        #TODO: Provide tool name as `delete_users`
        return "delete_users"

    @property
    def description(self) -> str:
        #TODO: Provide description of this tool
        return "Deletes a user by the numeric user ID. Irreversible: use only after the user confirmed."

    @property
    def input_schema(self) -> dict[str, Any]:
        #TODO:
        # Provide tool params Schema. This tool applies user `id` (number) as a parameter and it is required
        return {
            "type": "object",
            "properties": {"id": {"type": "number", "description": "ID of the user that should be deleted"}},
            "required": ["id"],
        }

    def execute(self, arguments: dict[str, Any]) -> str:
        #TODO:
        # 1. Get int `id` from arguments
        # 2. Call user_client delete_user and return its results
        # 3. Optional: You can wrap it with `try-except` and return error as string `f"Error while deleting user by id: {str(e)}"`
        try:
            return self._user_client.delete_user(int(arguments["id"]))
        except Exception as e:
            return f"Error while deleting user by id: {str(e)}"