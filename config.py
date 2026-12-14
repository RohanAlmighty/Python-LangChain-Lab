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


def _parse_args(providers: Dict[str, Dict[str, Optional[str]]]) -> argparse.Namespace:
    """Parse CLI arguments for prompt and provider overrides.

    :param providers: Mapping of supported provider names to their config dicts.
    :return: Parsed CLI argument namespace.
    """

    parser = argparse.ArgumentParser(description="Send a prompt to a chat model.")
    parser.add_argument(
        "prompt", nargs="?", help="Prompt to send (interactive if omitted)."
    )
    parser.add_argument(
        "--provider",
        choices=providers,
        default=os.getenv("LLM_PROVIDER", "ollama").casefold(),
        help="Provider to use (default: LLM_PROVIDER or ollama).",
    )
    parser.add_argument("--model", help="Override the provider's default model.")
    parser.add_argument(
        "--reasoning-effort", help="Override reasoning effort (e.g. low, medium, high)."
    )
    return parser.parse_args()


def load_config() -> RunConfig:
    """Load environment, provider defaults, and CLI overrides into a RunConfig.

    :return: Populated ``RunConfig`` ready to initialize a chat model.
    :raises ValueError: If the prompt is empty or a required API key env var is missing.
    """

    providers_path = Path(__file__).with_name("providers.json")
    providers: Dict[str, Dict[str, Optional[str]]] = json.loads(
        providers_path.read_text(encoding="utf-8")
    )
    args = _parse_args(providers)
    if args.provider not in providers:
        raise ValueError(f"Unsupported provider '{args.provider}'.")

    prompt: str = (
        args.prompt if args.prompt is not None else input("Ask a question: ")
    ).strip()
    if not prompt:
        raise ValueError("Prompt cannot be empty.")

    provider = providers[args.provider]
    model: str = (args.model or str(provider["model"])).strip()
    api_key: Optional[str] = provider["api_key"] or os.getenv(
        str(provider["api_key_env"])
    )
    if not api_key:
        raise ValueError(
            f"Set {provider['api_key_env']} to use the '{args.provider}' provider."
        )

    reasoning_effort: Optional[str] = (
        args.reasoning_effort or provider.get("reasoning_effort") or ""
    ).strip() or None
    model_options: Dict[str, object] = (
        {"reasoning": {"effort": reasoning_effort}} if reasoning_effort else {}
    )

    return RunConfig(
        prompt=prompt,
        model=model,
        base_url=str(provider["base_url"]),
        api_key=api_key,
        model_options=model_options,
    )
