"""
Lesson 2: send a system message and a human message as a list.
"""

from langchain.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import RunConfig, load_config


def main() -> None:
    """Send a system and human message to a chat model and print the reply.

    :return: None.
    """

    config: RunConfig = load_config()

    model = ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        use_responses_api=config.use_responses_api,
        **config.model_options,
    )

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
