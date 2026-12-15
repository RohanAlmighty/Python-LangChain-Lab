"""
Lesson 2: send a system message and a human message as a list.
"""

from langchain.messages import HumanMessage, SystemMessage
from config import RunConfig, create_chat_model, load_config


def main() -> None:
    """Send a system and human message to a chat model and print the reply.

    :return: None.
    """

    config: RunConfig = load_config()

    model = create_chat_model(config)

    messages = [
        SystemMessage(
            content="You are a helpful assistant. Answer in one short sentence."
        ),
        HumanMessage(content=config.prompt),
    ]

    response = model.invoke(messages)
    print(response.content)


if __name__ == "__main__":
    main()
