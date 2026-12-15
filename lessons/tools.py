"""
Lesson 8: let the model ask for a Python function to run, then send the result back.
"""

from datetime import datetime
from typing import Dict
from zoneinfo import ZoneInfo

from langchain.messages import HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI

from config import RunConfig, load_config

DEFAULT_TIMEZONE: str = "Asia/Kolkata"  # IST (India Standard Time, UTC+05:30)


@tool
def get_current_time(timezone_name: str = DEFAULT_TIMEZONE) -> str:
    """Return the current date and time in an IANA timezone. Defaults to IST (Asia/Kolkata).

    :param timezone_name: IANA timezone name, for example Asia/Kolkata, America/New_York, or Europe/London.
    :return: Current date and time in ISO 8601 format, or an error message if the timezone is unknown.
    """
    try:
        zone = ZoneInfo(timezone_name or DEFAULT_TIMEZONE)
    except (ValueError, KeyError):
        return f"Unknown timezone '{timezone_name}'. Use an IANA name such as Asia/Kolkata."
    return datetime.now(zone).isoformat(timespec="seconds")


def main() -> None:
    """Let the model call a tool, run it locally, and send the result back for a final answer.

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

    tools: list[BaseTool] = [get_current_time]
    tools_by_name: Dict[str, BaseTool] = {t.name: t for t in tools}
    model_with_tools = model.bind_tools(tools)

    # Experiment: "/no_think" asks Qwen3 to skip its thinking step, which may speed it up.
    # Other models will see this text too, so remove it once the comparison is done.
    messages = [HumanMessage(content=f"{config.prompt} /no_think")]

    ai_message = model_with_tools.invoke(messages)
    messages.append(ai_message)

    if not ai_message.tool_calls:
        print(ai_message.text)
        return

    for tool_call in ai_message.tool_calls:
        print(f"Model asked to run {tool_call['name']} with {tool_call['args']}")
        result = tools_by_name[tool_call["name"]].invoke(tool_call["args"])
        messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

    final_message = model_with_tools.invoke(messages)
    print(final_message.text)


if __name__ == "__main__":
    main()
