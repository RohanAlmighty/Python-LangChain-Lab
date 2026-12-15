"""
Lesson 10: set model settings such as temperature and max tokens, and create the model with init_chat_model.
"""

from typing import Dict

from langchain.chat_models import init_chat_model

from config import RunConfig, load_config

# Lesson defaults. Anything passed on the command line (for example --temperature) overrides these.
DEFAULT_SETTINGS: Dict[str, object] = {"temperature": 0.2, "max_tokens": 2048}


def main() -> None:
    """Create a chat model with explicit settings, invoke it, and print the settings and reply.

    :return: None.
    """

    config: RunConfig = load_config()

    settings: Dict[str, object] = {**DEFAULT_SETTINGS, **config.model_options}
    model = init_chat_model(
        config.model,
        # All our providers speak the OpenAI API, so we use the "openai" provider with a custom base_url.
        model_provider="openai",
        base_url=config.base_url,
        api_key=config.api_key,
        use_responses_api=True,
        **settings,
    )

    print(f"Settings: temperature={model.temperature}, max_tokens={model.max_tokens}\n")
    response = model.invoke(config.prompt)
    print(response.text)


if __name__ == "__main__":
    main()
