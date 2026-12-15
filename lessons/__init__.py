"""
Lesson modules, one per LangChain topic. Run each with `python -m lessons.<name>`.

To add a lesson, import its module below and register it in LESSONS.
"""

from typing import Callable, Dict

from lessons import (
    agents,
    batch,
    interactive_agent,
    chains,
    chat_model,
    error_handling,
    memory,
    messages,
    model_settings,
    output_parsers,
    prompt_templates,
    structured_output,
    tools,
)

LESSONS: Dict[str, Callable[[], None]] = {
    "chat_model": chat_model.main,
    "messages": messages.main,
    "prompt_templates": prompt_templates.main,
    "chains": chains.main,
    "batch": batch.main,
    "output_parsers": output_parsers.main,
    "structured_output": structured_output.main,
    "tools": tools.main,
    "memory": memory.main,
    "model_settings": model_settings.main,
    "error_handling": error_handling.main,
    "agents": agents.main,
    "interactive_agent": interactive_agent.main,
}
DEFAULT_LESSON: str = "interactive_agent"
