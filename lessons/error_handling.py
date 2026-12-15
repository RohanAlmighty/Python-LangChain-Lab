"""
Lesson 11: handle failures with retries and fallback models.

- ``with_retry`` tries the same model again when a temporary error happens.
- ``with_fallbacks`` switches to another model when the first one still fails.
"""

from dataclasses import replace

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)

from config import RunConfig, create_chat_model, load_config

# A model name that does not exist. The call fails on purpose so the fallback runs.
PRIMARY_MODEL: str = "lesson-model-that-does-not-exist"

# Errors that may go away on their own, so retrying them makes sense.
TRANSIENT_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)


def build_model(config: RunConfig, model_name: str) -> BaseChatModel:
    """Create a chat model for one model name, using the lesson defaults and command-line overrides.

    :param config: Run configuration from the command line and ``providers.json``.
    :param model_name: Model name to create.
    :return: Configured chat model.
    """
    return create_chat_model(replace(config, model=model_name))


def add_retries(model: BaseChatModel) -> Runnable:
    """Retry a model up to three times, but only on temporary errors such as timeouts or rate limits.

    :param model: Chat model to wrap.
    :return: Runnable that retries transient failures.
    """
    return model.with_retry(
        retry_if_exception_type=TRANSIENT_ERRORS, stop_after_attempt=3
    )


def main() -> None:
    """Run a prompt with a failing primary model and a retrying fallback model.

    :return: None.
    """
    config: RunConfig = load_config()

    # A missing model is not a temporary error, so the primary is not retried. It fails straight away.
    primary = add_retries(build_model(config, PRIMARY_MODEL))
    backup = add_retries(build_model(config, config.model))
    # If the primary raises any error, LangChain sends the same input to the backup.
    safe_model: Runnable = primary.with_fallbacks([backup])

    print(f"Primary: {PRIMARY_MODEL} (does not exist, on purpose)")
    print(f"Fallback: {config.model}\n")
    response = safe_model.invoke(config.prompt)
    print(response.text)


if __name__ == "__main__":
    main()
