"""
Lesson 12: let the model pick tools in a loop until it has an answer, using create_agent.

The agent calls the model. If the model asks for a tool, the agent runs it, sends the result back,
and repeats. It stops when the model replies without asking for a tool.
"""

from typing import Dict, List

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import AIMessage, ToolMessage
from langchain_core.messages import BaseMessage

from config import DEFAULT_SETTINGS, RunConfig, load_config
from lessons.tools import days_until, get_current_time

# Upper limit on steps (model calls and tool calls). It stops the agent if it keeps looping.
RECURSION_LIMIT: int = 10

SYSTEM_PROMPT: str = "You are a helpful assistant. Use a tool when it helps answer the question. Answer briefly."


def main() -> None:
    """Build an agent with two tools, run the prompt, and print each step the agent took.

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
    )
    result = agent.invoke(
        {"messages": [{"role": "user", "content": config.prompt}]},
        config={"recursion_limit": RECURSION_LIMIT},
    )

    messages: List[BaseMessage] = result["messages"]
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                print(f"Step: model asked for {call['name']} with {call['args']}")
        elif isinstance(message, ToolMessage):
            print(f"Step: tool replied: {message.content}")

    print(f"\nAnswer: {messages[-1].text}")


if __name__ == "__main__":
    main()
