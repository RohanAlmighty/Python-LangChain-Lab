"""
Lesson 10: set model settings such as temperature and max tokens, and see which values are used.
"""

from typing import Dict

from config import DEFAULT_SETTINGS, RunConfig, create_chat_model, load_config


def main() -> None:
    """Create a chat model with the default and command-line settings, invoke it, and print the settings and reply.

    :return: None.
    """

    config: RunConfig = load_config()

    settings: Dict[str, object] = {**DEFAULT_SETTINGS, **config.model_options}
    model = create_chat_model(config)

    print(f"Settings: temperature={settings['temperature']}, max_tokens={settings['max_tokens']}\n")
    response = model.invoke(config.prompt)
    print(response.text)


if __name__ == "__main__":
    main()
