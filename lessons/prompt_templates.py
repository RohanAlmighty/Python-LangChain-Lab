"""
Lesson 3: fill a chat prompt template with placeholders.
"""

from langchain_core.prompts import ChatPromptTemplate
from config import RunConfig, create_chat_model, load_config


def main() -> None:
    """Fill a chat prompt template with the user's question, send it to a model, and print the reply.

    :return: None.
    """

    config: RunConfig = load_config()

    model = create_chat_model(config)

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
