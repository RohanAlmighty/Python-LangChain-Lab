"""
Lesson 8: let the model ask for a Python function to run, then send the result back.
"""

from datetime import datetime, timedelta, timezone
from typing import Dict

from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI

from config import RunConfig, load_config

IST = timezone(timedelta(hours=5, minutes=30), "IST")


@tool
def get_current_time() -> str:
    """Return the current date and time in IST (India Standard Time, UTC+05:30).

    :return: Current date and time in ISO 8601 format, in IST.
    """
    return datetime.now(IST).isoformat(timespec="seconds")


def main() -> None:
    """Let the model call a tool, run it locally, and send the result back for a final answer.

    :return: None.
    """

    config: RunConfig = load_config()

    model = ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
    )

    tools: list[BaseTool] = [get_current_time]
    tools_by_name: Dict[str, BaseTool] = {t.name: t for t in tools}
    model_with_tools = model.bind_tools(tools)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful assistant. You have no clock, so if a tool "
                "can answer the question, call it instead of guessing."
            )
        ),
        HumanMessage(content=config.prompt),
    ]

    ai_message = model_with_tools.invoke(messages)
    messages.append(ai_message)

    if not ai_message.tool_calls:
        print(ai_message.content)
        return

    for tool_call in ai_message.tool_calls:
        print(f"Model asked to run {tool_call['name']} with {tool_call['args']}")
        result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
        messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

    final_message = model_with_tools.invoke(messages)
    print(final_message.content)


if __name__ == "__main__":
    main()
