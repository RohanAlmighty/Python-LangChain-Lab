"""
Lesson modules, one per LangChain topic. Run each with `python -m lessons.<name>`.

To add a lesson, add its name and module path to LESSONS. Modules are imported only when
they run, so `python -m lessons.<name>` does not load the same file twice.
"""

from typing import Dict

LESSONS: Dict[str, str] = {
    "chat_model": "lessons.chat_model",
    "messages": "lessons.messages",
    "prompt_templates": "lessons.prompt_templates",
    "chains": "lessons.chains",
    "batch": "lessons.batch",
    "output_parsers": "lessons.output_parsers",
    "structured_output": "lessons.structured_output",
    "tools": "lessons.tools",
    "memory": "lessons.memory",
    "model_settings": "lessons.model_settings",
    "error_handling": "lessons.error_handling",
    "agents": "lessons.agents",
    "interactive_agent": "lessons.interactive_agent",
}

DEFAULT_LESSON: str = "interactive_agent"
