"""
Lesson 4: join a prompt, a model, and an output parser with the | operator, then stream the reply.
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from config import RunConfig, create_chat_model, load_config


def main() -> None:
    """Build a prompt -> model -> parser chain and stream the reply to the terminal.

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

    chain = prompt_template | model | StrOutputParser()

    inputs = {"style": "one short sentence", "question": config.prompt}
    for text_chunk in chain.stream(inputs):
        print(text_chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
