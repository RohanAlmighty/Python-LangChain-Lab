import argparse
import json
import os
from pathlib import Path

from langchain_openai import ChatOpenAI

config_path = Path(__file__).with_name("providers.json")
with config_path.open(encoding="utf-8") as config_file:
    providers = json.load(config_file)

parser = argparse.ArgumentParser(description="Send a prompt to a chat model.")
parser.add_argument(
    "prompt",
    nargs="?",
    help="Prompt to send. If omitted, enter it interactively.",
)
parser.add_argument(
    "--provider",
    choices=providers,
    default=os.getenv("LLM_PROVIDER", "ollama").casefold(),
    help="Provider to use (default: LLM_PROVIDER or ollama).",
)
parser.add_argument("--model", help="Override the provider's default model.")
parser.add_argument(
    "--reasoning-effort",
    help="Override the provider's reasoning effort (for example: low, medium, or high).",
)
args = parser.parse_args()

if args.provider not in providers:
    parser.error(f"Unsupported provider '{args.provider}'.")

prompt = args.prompt if args.prompt is not None else input("Ask a question: ")
if not prompt.strip():
    parser.error("Prompt cannot be empty.")

if args.model is not None:
    args.model = args.model.strip()
    if not args.model:
        parser.error("--model cannot be empty.")

if args.reasoning_effort is not None:
    args.reasoning_effort = args.reasoning_effort.strip()
    if not args.reasoning_effort:
        parser.error("--reasoning-effort cannot be empty.")

provider_config = providers[args.provider]
model_name = args.model if args.model is not None else provider_config["model"]
api_key = provider_config["api_key"]

if api_key is None:
    api_key_env = provider_config["api_key_env"]
    api_key = os.getenv(api_key_env)
    if not api_key:
        raise ValueError(f"Set {api_key_env} to use the '{args.provider}' provider.")

reasoning_effort = (
    args.reasoning_effort
    if args.reasoning_effort is not None
    else provider_config.get("reasoning_effort")
)
model_options = (
    {"reasoning": {"effort": reasoning_effort}}
    if reasoning_effort is not None
    else {}
)

model = ChatOpenAI(
    model=model_name,
    base_url=provider_config["base_url"],
    api_key=api_key,
    use_responses_api=True,
    **model_options,
)

response = model.invoke(prompt)
print(response.content)
