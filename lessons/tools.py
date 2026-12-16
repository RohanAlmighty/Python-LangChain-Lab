"""
Lesson 8: let the model ask for a Python function to run, then send the result back.
"""

from datetime import date, datetime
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


@tool
def days_until(target_date: str, today: str) -> str:
    """Count the days from today until a target date. Get today's date from get_current_time first, then pass it here.

    :param target_date: Target date in YYYY-MM-DD format, for example 2027-01-26.
    :param today: Today's date or date-time as returned by get_current_time, for example 2026-12-15T21:35:00+05:30.
    :return: How many days away the target date is, or an error message if an input is not valid.
    """
    try:
        target = date.fromisoformat(target_date.strip())
    except ValueError:
        return f"Invalid target_date '{target_date}'. Use YYYY-MM-DD, for example 2027-01-26."
    try:
        current = datetime.fromisoformat(today.strip()).date()
    except ValueError:
        return f"Invalid today '{today}'. Pass the value returned by get_current_time."

    days = (target - current).days
    if days == 0:
        return f"{target.isoformat()} is today ({current.isoformat()})."
    if days > 0:
        return f"{target.isoformat()} is {days} days from {current.isoformat()}."
    return f"{target.isoformat()} was {-days} days before {current.isoformat()}."


def main() -> None:
    """Let the model call a tool, run it locally, and send the result back for a final answer.

    :return: None.
    """

    config: RunConfig = load_config()

    model = ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        use_responses_api=config.use_responses_api,
        **config.model_options,
    )

    tools: list[BaseTool] = [get_current_time]
    tools_by_name: Dict[str, BaseTool] = {t.name: t for t in tools}
    model_with_tools = model.bind_tools(tools)

    messages = [HumanMessage(content=config.prompt)]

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
