"""
Lesson 9: keep chat history across turns with RunnableWithMessageHistory.
"""

import warnings
from typing import Dict

from langchain_core._api.deprecation import LangChainDeprecationWarning
from langchain_core.chat_history import (
    BaseChatMessageHistory,
    InMemoryChatMessageHistory,
)
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI

from config import RunConfig, load_config

# RunnableWithMessageHistory and its history classes are deprecated (removal in 2.0.0).
# Silenced on purpose for this lesson; the README notes the trade-off.
warnings.filterwarnings("ignore", category=LangChainDeprecationWarning)


def main() -> None:
    """Run a multi-turn chat loop that remembers previous messages in the session.

    :return: None.
    """

    config: RunConfig = load_config()

    model = ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        use_responses_api=True,
        **config.model_options,
    )

    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful assistant. Answer concisely."),
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}"),
        ]
    )

    chain = prompt_template | model

    store: Dict[str, InMemoryChatMessageHistory] = {}

    def get_session_history(session_id: str) -> BaseChatMessageHistory:
        """Return the chat history for a session, creating one if it does not exist.

        :param session_id: Unique identifier for the conversation session.
        :return: Chat message history for the session.
        """
        if session_id not in store:
            store[session_id] = InMemoryChatMessageHistory()
        return store[session_id]

    chat = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="history",
    )

    session_config = {"configurable": {"session_id": "demo"}}
    question: str = config.prompt

    while True:
        stored_count = len(get_session_history("demo").messages)
        print(f"[debug] {stored_count} earlier messages sent along with this question")

        response = chat.invoke({"question": question}, config=session_config)
        print(f"AI: {response.text}\n")

        question = input("Ask a follow-up (or press Enter to exit): ").strip()
        if not question or question.casefold() in {"exit", "quit"}:
            break


if __name__ == "__main__":
    main()
