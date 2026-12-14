"""
LangChain learning entry point.
"""

from langchain_openai import ChatOpenAI

from config import RunConfig, load_config


def main() -> None:
    """Initialize a LangChain chat model, invoke it with a prompt, and print the reply.

    :return: None.
    """

    config: RunConfig = load_config()

    model = ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=config.api_key,
        use_responses_api=True,
        **config.model_options,
    )

    response = model.invoke(config.prompt)
    print(response.content)


if __name__ == "__main__":
    main()
