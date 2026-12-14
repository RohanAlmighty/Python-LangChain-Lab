"""
CLI and provider configuration loader for Python-LangChain-Lab.
"""

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional


@dataclass(frozen=True)
class RunConfig:
    """Resolved runtime configuration for a chat model invocation.

    :param prompt: Prompt text to send to the model.
    :param model: Model identifier to invoke.
    :param base_url: OpenAI-compatible API base URL for the selected provider.
    :param api_key: API key used to authenticate with the provider.
    :param model_options: Extra provider-specific keyword arguments passed to the model.
    """

    prompt: str
    model: str
    base_url: str
    api_key: str
    model_options: Dict[str, object]


def load_config() -> RunConfig:
    """Load provider configuration and parse CLI arguments into a RunConfig.

    Reads provider defaults from ``providers.json``, applies CLI overrides and
    environment variables, validates required fields, and resolves the prompt
    (reading interactively if omitted from the command line).

    :return: Populated ``RunConfig`` ready to initialize a chat model.
    :raises ValueError: If the selected provider requires an API key environment
        variable that is not set.
    """

    config_path = Path(__file__).with_name("providers.json")
    with config_path.open(encoding="utf-8") as config_file:
        providers: Dict[str, Dict[str, Optional[str]]] = json.load(config_file)

    parser = argparse.ArgumentParser(description="Send a prompt to a chat model.")
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Prompt to send. If omitted, enter it interactively.",
    )
    parser.add_argument(
        "--provider",
        choices=providers,
        default=os.getenv("LLM_PROVIDER", "ollama").casefold(),
        help="Provider to use (default: LLM_PROVIDER or ollama).",
    )
    parser.add_argument("--model", help="Override the provider's default model.")
    parser.add_argument(
        "--reasoning-effort",
        help="Override the provider's reasoning effort (for example: low, medium, or high).",
    )
    args = parser.parse_args()

    if args.provider not in providers:
        parser.error(f"Unsupported provider '{args.provider}'.")

    prompt: str = args.prompt if args.prompt is not None else input("Ask a question: ")
    if not prompt.strip():
        parser.error("Prompt cannot be empty.")

    if args.model is not None:
        args.model = args.model.strip()
        if not args.model:
            parser.error("--model cannot be empty.")

    if args.reasoning_effort is not None:
        args.reasoning_effort = args.reasoning_effort.strip()
        if not args.reasoning_effort:
            parser.error("--reasoning-effort cannot be empty.")

    provider_config = providers[args.provider]
    model_name: str = args.model if args.model is not None else str(provider_config["model"])
    api_key: Optional[str] = provider_config["api_key"]

    if api_key is None:
        api_key_env = str(provider_config["api_key_env"])
        api_key = os.getenv(api_key_env)
        if not api_key:
            raise ValueError(f"Set {api_key_env} to use the '{args.provider}' provider.")

    reasoning_effort: Optional[str] = (
        args.reasoning_effort
        if args.reasoning_effort is not None
        else provider_config.get("reasoning_effort")
    )
    model_options: Dict[str, object] = (
        {"reasoning": {"effort": reasoning_effort}}
        if reasoning_effort is not None
        else {}
    )

    return RunConfig(
        prompt=prompt,
        model=model_name,
        base_url=str(provider_config["base_url"]),
        api_key=api_key,
        model_options=model_options,
    )
