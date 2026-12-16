"""
Lesson 1: create a chat model and invoke it with a single string.
"""

from langchain_openai import ChatOpenAI

from config import RunConfig, load_config


def main() -> None:
    """Create a ChatOpenAI client, send one prompt, and print the reply.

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

    response = model.invoke(config.prompt)
    print(response.content)


if __name__ == "__main__":
    main()
