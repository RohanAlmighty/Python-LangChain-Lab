# Python-LangChain-Lab

A hands-on repository for learning LangChain from scratch. All LangChain code lives in `main.py`, while CLI parsing and provider configuration live in `config.py` and `providers.json`.

## Prerequisites

- Python 3.10+
- [`uv`](https://docs.astral.sh/uv/)
- One of the configured OpenAI-compatible providers:
  - **Ollama** running locally (default, `http://localhost:11434/v1`)
  - **Groq** with a `GROQ_API_KEY` environment variable

## Getting Started

Install dependencies:

```bash
uv sync
```

Run with an inline prompt (defaults to `ollama`):

```bash
uv run python main.py "Explain LangChain in one sentence"
```

Or run interactively (you will be prompted to type a question):

```bash
uv run python main.py
```

## Configuration

Put your settings in a `.env` file at the project root. VS Code loads it into the integrated terminal when `python.terminal.useEnvFile` is enabled, so no extra code is needed to read it.

```bash
cp .env.example .env
```

- `LLM_PROVIDER`: Default provider (`ollama` or `groq`). Defaults to `ollama`.
- `GROQ_API_KEY`: Required only when using `--provider groq` or `LLM_PROVIDER=groq`.

### CLI Options

| Flag | Description |
| --- | --- |
| `prompt` | Positional prompt text. Omit to enter interactively. |
| `--provider` | Provider key from `providers.json` (`ollama` or `groq`). |
| `--model` | Override the provider's default model. |
| `--reasoning-effort` | Override the provider's reasoning effort (e.g. `low`, `medium`, `high`). |

Example with Groq and a custom model:

```bash
uv run python main.py --provider groq --model openai/gpt-oss-20b "Hello"
```

## Project Structure

- `main.py`: LangChain code—this is the file to read and edit while learning.
- `config.py`: CLI argument parsing, environment variable lookup, and provider config loading.
- `providers.json`: Provider endpoints, default models, and reasoning settings.
- `.env.example`: Template for the local `.env` file.
