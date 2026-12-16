"""
Lesson 13: combine model settings, tools, retries, streaming, and memory in one agent.

- Model settings: create the model with ``init_chat_model`` and shared defaults.
- Tools: give the agent ``get_current_time`` and ``days_until``.
- Error handling: retry temporary model errors with ``ModelRetryMiddleware``.
- Streaming: stream each step as it happens with ``agent.stream(..., stream_mode="updates")``.
- Memory: keep the message history across follow-up turns in a chat loop.
"""

from typing import Dict, List

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRetryMiddleware
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.messages import BaseMessage

from config import DEFAULT_SETTINGS, RunConfig, load_config
from lessons.error_handling import TRANSIENT_ERRORS
from lessons.tools import days_until, get_current_time

RECURSION_LIMIT: int = 10

SYSTEM_PROMPT: str = "You are a helpful assistant. Use a tool when it helps answer the question. Answer briefly."


def run_turn(agent: object, history: List[BaseMessage], question: str) -> None:
    """Send one user turn to the agent, stream each step as it runs, and append messages to history.

    :param agent: Compiled agent returned by ``create_agent``.
    :param history: Running list of messages shared across turns.
    :param question: User question for this turn.
    :return: None.
    """
    history.append(HumanMessage(content=question))

    for chunk in agent.stream(  # type: ignore[attr-defined]
        {"messages": history},
        config={"recursion_limit": RECURSION_LIMIT},
        stream_mode="updates",
    ):
        for update in chunk.values():
            new_messages: List[BaseMessage] = update.get("messages", [])
            history.extend(new_messages)
            for message in new_messages:
                if isinstance(message, AIMessage):
                    if message.tool_calls:
                        for call in message.tool_calls:
                            print(
                                f"Step: model asked for {call['name']} with {call['args']}"
                            )
                    elif message.text:
                        print(f"\nAnswer: {message.text}")
                elif isinstance(message, ToolMessage):
                    print(f"Step: tool replied: {message.content}")


def main() -> None:
    """Run an interactive multi-turn agent with streaming steps, tools, and retries.

    :return: None.
    """
    config: RunConfig = load_config()

    settings: Dict[str, object] = {**DEFAULT_SETTINGS, **config.model_options}
    model = init_chat_model(
        config.model,
        model_provider="openai",
        base_url=config.base_url,
        api_key=config.api_key,
        use_responses_api=config.use_responses_api,
        **settings,
    )

    agent = create_agent(
        model=model,
        tools=[get_current_time, days_until],
        system_prompt=SYSTEM_PROMPT,
        middleware=[
            ModelRetryMiddleware(
                max_retries=2,
                retry_on=TRANSIENT_ERRORS,
                on_failure="error",
            )
        ],
    )

    history: List[BaseMessage] = []
    question: str = config.prompt

    while True:
        run_turn(agent, history, question)
        follow_up: str = input("\nFollow-up (or Enter to exit): ").strip()
        if not follow_up or follow_up.casefold() in {"exit", "quit"}:
            break
        question = follow_up


if __name__ == "__main__":
    main()
