"""Interactive PRISM terminal application."""

from __future__ import annotations

import argparse
import asyncio
import logging
from dataclasses import dataclass, field

from src.llm.endpoint import OllamaEndpoint, OllamaUnavailableError
from src.rag.query import MODES, VIEWS, open_application


HELP = (
    "Type a question or use /mix, /local, /global, /hybrid, /naive to select retrieval.\n"
    "/context shows native evidence context, /prompt shows the native prompt, "
    "/data shows structured retrieval, and /answer restores answers.\n"
    "/status checks endpoint readiness, /clear clears conversation history, "
    "/help shows commands, and /exit closes the session."
)


@dataclass(slots=True)
class Session:
    mode: str = "mix"
    view: str = "answer"
    history: list[dict[str, str]] = field(default_factory=list)

    def command(self, value: str) -> str:
        option = value[1:].lower()
        if option in MODES:
            self.mode = option
            return f"Retrieval mode is {option}."
        if option in VIEWS:
            self.view = option
            return f"Output mode is {option}."
        if option == "clear":
            self.history.clear()
            return "Conversation history cleared."
        if option in {"help", "status", "exit"}:
            return option
        return "Unknown command. Use /help."


async def _endpoint_status(endpoint: OllamaEndpoint) -> str:
    try:
        if endpoint.settings.model in await endpoint.list_models():
            return "reachable, configured model available"
        return "reachable, configured model unavailable"
    except OllamaUnavailableError:
        return "unavailable. Check Kaggle and OLLAMA_HOST"


async def interactive(*, stream: bool) -> None:
    async with open_application() as (app, cfg, endpoint):
        session = Session(mode=app.settings.mode)

        async def show_status() -> None:
            print(f"Primary workspace: {app.primary.workspace}")
            print(f"Screenshot fallback: {app.screenshots.workspace}")
            print(f"Retrieval mode: {session.mode} (default {app.settings.mode}) | Output: {session.view}")
            print(f"Embeddings: {cfg.embedding_model} on {cfg.embedding_device}")
            print(f"Remote LLM: {endpoint.settings.model}")
            print("Neo4j: connected")
            print(f"Ollama: {await _endpoint_status(endpoint)}")

        await show_status()
        print("Type a question or /help.")
        while True:
            try:
                question = (await asyncio.to_thread(input, "\nYou: ")).strip()
            except EOFError:
                return
            if not question:
                continue
            if question.startswith("/"):
                action = session.command(question)
                if action == "exit":
                    return
                if action == "status":
                    await show_status()
                else:
                    print(HELP if action == "help" else action)
                continue
            result = await app.ask(
                question, mode=session.mode, view=session.view, history=session.history,
                on_token=(lambda token: print(token, end="", flush=True)) if stream else None,
            )
            if result.streamed:
                print()
            if not result.streamed or result.error:
                print(result.text)
            mode = result.mode if result.mode == result.actual_mode else f"{result.mode} → {result.actual_mode}"
            fallback = "used" if result.fallback_reason else "unused"
            route = result.route
            print(f"[{mode} | {result.workspace} | {route} | Screenshot fallback {fallback} | {result.seconds:.2f}s]")
            if result.fallback_reason:
                print(f"Screenshot fallback: {result.fallback_reason}.")
            if result.counts:
                print("Retrieved " + ", ".join(f"{n} {name}" for name, n in result.counts.items()))
            for ref in result.data.get("references", []):
                if ref.get("file_path"):
                    print(f"Source [{ref.get('reference_id', '')}] {ref['file_path']}")
            if session.view == "answer" and not result.error and not result.insufficient:
                session.history.extend((
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": result.text},
                ))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", action="store_true", help="Display native answer chunks as they arrive.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    for name in ("lightrag", "httpx", "httpcore", "neo4j", "nano-vectordb"):
        logging.getLogger(name).setLevel(logging.WARNING)
    try:
        asyncio.run(interactive(stream=args.stream))
    except KeyboardInterrupt:
        return 0
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        return 1
    except Exception as exc:
        print(f"Unable to open query workspaces ({type(exc).__name__}). Check Neo4j and the existing index files.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
