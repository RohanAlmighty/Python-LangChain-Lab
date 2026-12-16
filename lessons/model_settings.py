"""
Lesson 10: set model settings such as temperature and max tokens. The shared ``create_chat_model`` factory calls ``init_chat_model``.
"""

from config import RunConfig, create_chat_model, load_config


def main() -> None:
    """Create a chat model with explicit settings, invoke it, and print the settings and reply.

    :return: None.
    """

    config: RunConfig = load_config()

    model = create_chat_model(config)

    print(f"Settings: temperature={model.temperature}, max_tokens={model.max_tokens}\n")
    response = model.invoke(config.prompt)
    print(response.text)


if __name__ == "__main__":
    main()
