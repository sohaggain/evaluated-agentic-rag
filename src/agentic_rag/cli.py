"""rag serve | rag add FILE... | rag ask QUESTION"""

import argparse
import sys
from pathlib import Path

import uvicorn

from .api import build, create_app
from .config import get_settings
from .documents import Unreadable, read


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag", description="Ask your documents")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="start the API and the page")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    add = commands.add_parser("add", help="add or update files and folders")
    add.add_argument("paths", nargs="+", type=Path)
    add.add_argument("--collection", default="public")
    ask = commands.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    args = parser.parse_args()

    if args.command == "serve":
        uvicorn.run(create_app(), host=args.host, port=args.port)
        return
    library, agent = build(get_settings())
    library.store.open(library.embedder)
    if args.command == "add":
        wrong = 0
        for path in args.paths:
            for file in sorted(f for f in path.rglob("*") if f.is_file()) if path.is_dir() else [path]:
                source = str(file.relative_to(path)) if path.is_dir() else file.name
                try:
                    chunks = library.add(args.collection, source, file.stem, read(file.name, file.read_bytes()))
                    print(f"{source}: {chunks} chunks" if chunks else f"{source}: unchanged")
                except (Unreadable, OSError) as exc:
                    wrong += 1
                    print(f"skipped {exc}", file=sys.stderr)
        sys.exit(1 if wrong else 0)
    answer = agent.ask(args.question)
    print(answer.text if answer.status == "answered" else f"I don't know. {answer.reason}")
    for quote in answer.quotes:
        print(f'  "{quote.text}" ({quote.passage.source})')
