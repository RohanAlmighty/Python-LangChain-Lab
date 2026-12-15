"""
Lesson 1: create a chat model and invoke it with a single string.
"""

from config import RunConfig, create_chat_model, load_config


def main() -> None:
    """Create a chat model, send one prompt, and print the reply.

    :return: None.
    """

    config: RunConfig = load_config()

    model = create_chat_model(config)

    response = model.invoke(config.prompt)
    print(response.content)


if __name__ == "__main__":
    main()
