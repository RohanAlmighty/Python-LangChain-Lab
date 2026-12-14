"""
Lesson 5: run the same chain on a batch of questions in one call.
"""

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from config import RunConfig, load_config


def main() -> None:
    """Build a prompt -> model -> parser chain and run it on a batch of questions.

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

    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful assistant. Answer in {style}."),
            ("human", "{question}"),
        ]
    )

    chain = prompt_template | model | StrOutputParser()

    questions = [
        config.prompt,
        "What is a prompt template?",
        "What is an output parser?",
    ]
    inputs = [{"style": "one short sentence", "question": q} for q in questions]

    answers = chain.batch(inputs)
    for question, answer in zip(questions, answers):
        print(f"Q: {question}\nA: {answer}\n")


if __name__ == "__main__":
    main()
