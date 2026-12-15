"""
Lesson 8: let the model ask for a Python function to run, then send the result back.
"""

from typing import Dict

from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI

from config import RunConfig, load_config


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return the product.

    :param a: First integer.
    :param b: Second integer.
    :return: The product of a and b.
    """
    return a * b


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

    tools: list[BaseTool] = [multiply]
    tools_by_name: Dict[str, BaseTool] = {t.name: t for t in tools}
    model_with_tools = model.bind_tools(tools)

    messages = [
        SystemMessage(
            content=(
                "You are a helpful assistant. When calling a tool, pass actual "
                "argument values, not the parameter schema."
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
