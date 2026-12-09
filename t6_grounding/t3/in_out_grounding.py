import asyncio
import json
from typing import Any, Optional

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from openai import OpenAI
from pydantic import BaseModel, Field

from commons.constants import OPENAI_API_KEY, OPENAI_EMBEDDINGS_MODEL, OPENAI_LUNA_MODEL
from t6_grounding.user_service_client import UserServiceClient

#TODO: Info about app:
# HOBBIES SEARCHING WIZARD
# Searches users by hobbies and provides their full info in JSON format:
#   Input: `I need people who love to go to mountains`
#   Output:
#     ```json
#       "rock climbing": [{full user info JSON},...],
#       "hiking": [{full user info JSON},...],
#       "camping": [{full user info JSON},...]
#     ```
# ---
# 1. Since we are searching hobbies that persist in `about_me` section - we need to embed only user `id` and `about_me`!
#    It will allow us to reduce context window significantly.
# 2. Pay attention that every 5 minutes in User Service will be added new users and some will be deleted. We will at the
#    'cold start' add all users for current moment to vectorstor and with each user request we will update vectorstor on
#    the retrieval step, we will remove deleted users and add new - it will also resolve the issue with consistency
#    within this 2 services and will reduce costs (we don't need on each user request load vectorstor from scratch and pay for it).
# 3. We ask LLM make NEE (Named Entity Extraction) https://cloud.google.com/discover/what-is-entity-extraction?hl=en
#    and provide response in format:
#    {
#       "{hobby}": [{user_id}, 2, 4, 100...]
#    }
#    It allows us to save significant money on generation, reduce time on generation and eliminate possible
#    hallucinations (corrupted personal info or removed some parts of PII (Personal Identifiable Information)). After
#    generation we also need to make output grounding (fetch full info about user and in the same time check that all
#    presented IDs are correct).
# 4. In response we expect JSON with grouped users by their hobbies.
# ---
# This sample is based on the real solution where one Service provides our Wizard with user request, we fetch all
# required data and then returned back to 1st Service response in JSON format.
# ---
# Useful links:
# Chroma DB: https://docs.langchain.com/oss/python/integrations/vectorstores/index#chroma
# Document#id: https://docs.langchain.com/oss/python/langchain/knowledge-base#1-documents-and-document-loaders
# ---
# TASK:
# Implement such application as described on the `flow.png` with adaptive vector based grounding and 'lite' version of
# output grounding (verification that such user exist and fetch full user info)

class HobbyUsers(BaseModel):
    hobby: str = Field(description="Hobby name, e.g. 'hiking'")
    user_ids: list[int] = Field(description="List of user ids associated with this hobby")

class HobbyGroups(BaseModel):
    groups: list[HobbyUsers] = Field(default_factory=list)

SYSTEM_PROMPT = """
You are a hobby extraction assistant (Named Entity Extraction).
The user message has two blocks: `##RAG CONTEXT` (user ids with their `about_me`) and `##USER QUESTION`.

Instructions:
- Find hobbies in `about_me` that are relevant to the question.
- Group user ids by hobby. Use short lowercase English hobby names.
- Use ONLY ids present in the context. Never invent ids.
- Do not return any other user data.
- If nothing is relevant, return an empty list.
"""

USER_PROMPT = """
##RAG CONTEXT:
{context}

##USER QUESTION:
{query}
"""

# Document(
#     page_content=user["about_me"],
#     id=user["id"],
# )

class HobbiesWizard():
    def __init__(self):
        self.vectorstore = Chroma(
            collection_name="users_about_me",
            embedding_function=OpenAIEmbeddings(
                api_key=OPENAI_API_KEY,
                model=OPENAI_EMBEDDINGS_MODEL
            )
        )
        self.user_client = UserServiceClient()
        self.llm_client = OpenAI(api_key=OPENAI_API_KEY)

    async def setup(self):
        await self._sync_vectorstore()

    async def _add_users(self, users):
        docs = [Document(page_content=u["about_me"], id=str(u["id"])) for u in users if u.get("about_me")]
        batches = [docs[i:i + 100] for i in range(0, len(docs), 100)]
        tasks = [self.vectorstore.aadd_documents(b) for b in batches]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, Exception):
                print(f"Batch failed: {r}")
        return results

    async def _sync_vectorstore(self):
        users = self.user_client.get_all_users()
        service_ids = {str(u["id"]) for u in users}
        stored_ids = set(self.vectorstore.get()["ids"])

        new_ids = service_ids - stored_ids
        removed_ids = stored_ids - service_ids

        if removed_ids:
            self.vectorstore.delete(ids=list(removed_ids))
        if new_ids:
            await self._add_users([u for u in users if str(u["id"]) in new_ids])
        print((f"Synced: +{len(new_ids)} added, -{len(removed_ids)} removed"))

    async def retrieve(self, query: str, k: int = 30) -> str:
        await self._sync_vectorstore()
        print("Retrieving context...")
        docs = self.vectorstore.similarity_search(query=query, k=k)
        context_parts = []
        for doc in docs:
            # The LLM must see the id, otherwise it cannot return it
            context_parts.append(f"id: {doc.id}\nabout_me: {doc.page_content}")
            print(f"Retrieved (id={doc.id}): {doc.page_content}")
        print("=" * 100 + "\n")
        return "\n\n".join(context_parts)

    def augment_prompt(self, context: str, query:str):
        return USER_PROMPT.format(context=context, query=query)

    def generate(self, context: str, query: str):
        response = self.llm_client.beta.chat.completions.parse(
            model=OPENAI_LUNA_MODEL,
            temperature=0.0,
            reasoning_effort="none",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self.augment_prompt(context, query)}
            ],
            response_format=HobbyGroups
        )
        groups = response.choices[0].message.parsed.groups
        return groups

    async def _ground(self, groups: list[HobbyUsers]):
        ids = {i for g in groups for i in g.user_ids}
        get_users = [self.user_client.get_user(i) for i in ids]
        results = await asyncio.gather(*get_users, return_exceptions=True)
        users = {}
        for i, r in zip(ids, results):
            if isinstance(r, Exception):
                print(f"Hallucinated or missing user id {i}: {r}")
            else:
                users[i] = r

        output = {}
        for g in groups:
            found = [users[i] for i in g.user_ids if i in users]
            if found:
                output.setdefault(g.hobby, []).extend(found)

        print(json.dumps(output, indent=2, ensure_ascii=False))

async def main():
    wizard = HobbiesWizard()
    await wizard.setup()
    while True:
        user_question = input("> ").strip()
        if user_question.lower() in ['quit', 'exit']:
            break
        context = await wizard.retrieve(user_question)
        groups = wizard.generate(context, user_question)
        await wizard._ground(groups)


if __name__ == "__main__":
    asyncio.run(main())