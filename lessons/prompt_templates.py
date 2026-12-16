"""
Lesson 3: fill a chat prompt template with placeholders.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from config import RunConfig, load_config


def main() -> None:
    """Fill a chat prompt template with the user's question, send it to a model, and print the reply.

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

    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful assistant. Answer in {style}."),
            ("human", "{question}"),
        ]
    )

    prompt_value = prompt_template.invoke(
        {"style": "one short sentence", "question": config.prompt}
    )

    response = model.invoke(prompt_value)
    print(response.content)


if __name__ == "__main__":
    main()
