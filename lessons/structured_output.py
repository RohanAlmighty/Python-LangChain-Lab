"""
Lesson 7: enforce a Pydantic schema on the model's reply with with_structured_output.
"""

from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from config import RunConfig, load_config


class Answer(BaseModel):
    """Structured response schema returned by the chat model.

    :param answer: Concise one-sentence answer to the user's question.
    :param keywords: Three short keywords summarizing the answer.
    """

    answer: str = Field(description="One short sentence answering the question.")
    keywords: List[str] = Field(
        description="Three short keywords related to the answer."
    )


def main() -> None:
    """Invoke a chat model with a Pydantic schema and print the typed fields.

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

    structured_model = model.with_structured_output(Answer)

    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", "You are a helpful assistant."),
            ("human", "{question}"),
        ]
    )

    chain = prompt_template | structured_model

    result: Answer = chain.invoke({"question": config.prompt})
    print(f"Answer: {result.answer}")
    print("Keywords:")
    for keyword in result.keywords:
        print(f"  - {keyword}")


if __name__ == "__main__":
    main()
