"""
Lesson 6: ask the model for JSON and parse the reply into a Python dictionary.
"""

from typing import Any, Dict

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from config import RunConfig, load_config


def main() -> None:
    """Ask the model for a JSON answer, parse it, and print the fields.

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

    parser = JsonOutputParser()

    prompt_template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant. Reply only with a JSON object "
                'containing two keys: "answer" (one short sentence) and '
                '"keywords" (a list of 3 short keywords).\n'
                "{format_instructions}",
            ),
            ("human", "{question}"),
        ]
    ).partial(format_instructions=parser.get_format_instructions())

    chain = prompt_template | model | parser

    result: Dict[str, Any] = chain.invoke({"question": config.prompt})
    print(f"Answer: {result['answer']}")
    print("Keywords:")
    for keyword in result["keywords"]:
        print(f"  - {keyword}")


if __name__ == "__main__":
    main()
