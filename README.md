<div align="center">

# Python-LangChain-Lab

[![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/) [![Python](https://img.shields.io/badge/Python-FFD43B?style=for-the-badge&logo=python&logoColor=blue)](https://www.python.org/)

A hands-on repository for learning LangChain from scratch.

</div>

Each LangChain topic has its own file in `lessons/`. Shared setup (CLI parsing and provider configuration) lives in `config.py` and `providers.json`, so the lesson files only contain LangChain code.

## Prerequisites

- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/)
- One of the configured OpenAI-compatible providers:
  - **Ollama** running locally at `http://localhost:11434/v1`, with `qwen3:4b` (`qwen4b`, default), `qwen3:8b` (`qwen8b`), and `phi4-mini` (`phi4mini`)
  - **Groq** with a `GROQ_API_KEY` environment variable (`openai/gpt-oss-20b` default)
  - **Gemini** with a `GEMINI_API_KEY` environment variable (`gemini-3.5-flash-lite` default)

## Getting Started

Install dependencies:

```bash
uv sync
```

Run a lesson by passing its module name to `python -m`. Each lesson takes the same optional question as an argument:

```bash
uv run python -m lessons.chat_model "Explain LangChain in one sentence"
```

Or run the latest lesson (`interactive_agent`) through the entry point, or pick any lesson with `--lesson`:

```bash
uv run python main.py "Explain LangChain in one sentence"
uv run python main.py --lesson chains "Explain LangChain in one sentence"
```

Or run interactively (you will be prompted to type a question):

```bash
uv run python main.py
```

## Configuration

Put your settings in a `.env` file at the project root. `config.py` loads it automatically with `python-dotenv`, so it works from any terminal. Values already set in the shell take priority over `.env`.

```bash
cp .env.example .env
```

- `LLM_PROVIDER`: Default provider (`ollama`, `groq`, or `gemini`). Defaults to `ollama`.
- `GROQ_API_KEY`: Required only when using `--provider groq` or `LLM_PROVIDER=groq`.
- `GEMINI_API_KEY`: Required only when using `--provider gemini` or `LLM_PROVIDER=gemini`.

### CLI Options

| Flag | Description |
| --- | --- |
| `--lesson` | Lesson to run via `main.py` (defaults to the latest lesson, `interactive_agent`). |
| `prompt` | Positional prompt text. Omit to enter interactively. |
| `--provider` | Provider key from `providers.json` (`ollama`, `groq`, or `gemini`). |
| `--model` | Model alias from `providers.json` (e.g. `qwen4b`, `qwen8b`) or full model name. |
| `--reasoning-effort` | Override the provider's reasoning effort (e.g. `low`, `medium`, `high`). |
| `--temperature` | Sampling temperature (`0` is most deterministic). Applies to every lesson except Gemini, which ignores it (a note is printed). |
| `--max-tokens` | Maximum number of tokens in the reply. Applies to every lesson. |

Example with Groq and a custom model:

```bash
uv run python -m lessons.chat_model --provider groq --model openai/gpt-oss-20b "Hello"
```

## Project Structure

- `lessons/`: One file per LangChain topic. Read and edit these while learning. New lessons are registered in `lessons/__init__.py`.
  - `chat_model.py`: Create a chat model and invoke it with one string.
  - `messages.py`: Send a system message and a human message.
  - `prompt_templates.py`: Fill placeholders in a chat prompt template.
  - `chains.py`: Join prompt, model, and parser with `|`, then stream the reply.
  - `batch.py`: Run a chain on a batch of questions.
  - `output_parsers.py`: Ask for JSON and parse the reply into a dictionary.
  - `structured_output.py`: Enforce a Pydantic schema with `with_structured_output`.
  - `tools.py`: Let the model call a Python function, run it, and send the result back.
  - `memory.py`: Keep chat history across turns with `RunnableWithMessageHistory`. This class is deprecated and will be removed in LangChain 2.0.0, so its warnings are silenced in this lesson.
  - `model_settings.py`: Set temperature and max tokens. The shared `create_chat_model` factory in `config.py` builds the model with `init_chat_model`.
  - `error_handling.py`: Retry temporary errors with `with_retry` and switch to a backup model with `with_fallbacks`.
  - `agents.py`: Let the model call tools in a loop with `create_agent` until it gives a final answer, and print each step.
  - `interactive_agent.py`: Combine model settings, tools, retries (`ModelRetryMiddleware`), streaming steps (`agent.stream`), and multi-turn memory in one interactive agent.
- `main.py`: Entry point that runs the latest lesson by default, or any lesson via `--lesson`.
- `config.py`: CLI argument parsing, environment variable lookup, and provider config loading.
- `providers.json`: Provider endpoints, default models, and reasoning settings.
- `.env.example`: Template for the local `.env` file.

## Learning Progress

Each lesson builds on the one before it.

- [x] **Chat model**: [`lessons/chat_model.py`](lessons/chat_model.py). Create a chat model with the shared `create_chat_model` factory and call it with a single string.
- [x] **Messages**: [`lessons/messages.py`](lessons/messages.py). Send a `SystemMessage` and a `HumanMessage` as a list.
- [x] **Prompt templates**: [`lessons/prompt_templates.py`](lessons/prompt_templates.py). Fill `{style}` and `{question}` placeholders with `ChatPromptTemplate`.
- [x] **Chains and streaming**: [`lessons/chains.py`](lessons/chains.py). Join the template, model, and `StrOutputParser` with `|`, and print the reply as it streams.
- [x] **Batch**: [`lessons/batch.py`](lessons/batch.py). Run the same chain over a list of inputs with `chain.batch(...)`.
- [x] **Output parsers**: [`lessons/output_parsers.py`](lessons/output_parsers.py). Ask for JSON and parse the reply into a Python dictionary with `JsonOutputParser`.
- [x] **Structured output**: [`lessons/structured_output.py`](lessons/structured_output.py). Enforce a Pydantic schema on the reply with `model.with_structured_output(...)`.
- [x] **Tools**: [`lessons/tools.py`](lessons/tools.py). Let the model call a Python function, run it, and send the result back with `bind_tools` and `ToolMessage`.
- [x] **Memory**: [`lessons/memory.py`](lessons/memory.py). Keep chat history across turns with `RunnableWithMessageHistory` (deprecated; warnings silenced here).
- [x] **Model settings**: [`lessons/model_settings.py`](lessons/model_settings.py). Set temperature and max tokens, and create the model with the shared `create_chat_model` factory.
- [x] **Error handling**: [`lessons/error_handling.py`](lessons/error_handling.py). Retry temporary errors with `with_retry` and switch to a backup model with `with_fallbacks`.
- [x] **Agents**: [`lessons/agents.py`](lessons/agents.py). Let the model call tools in a loop with `create_agent` until it has an answer, and print each step.
- [x] **Interactive agent**: [`lessons/interactive_agent.py`](lessons/interactive_agent.py). Combine model settings, tools, retries (`ModelRetryMiddleware`), streaming steps (`agent.stream`), and multi-turn memory in one interactive agent.

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE) for details.
