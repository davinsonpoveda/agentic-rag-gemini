import argparse
import logging

from google.genai import errors

from agentic_rag.config import get_settings
from agentic_rag.errors import AgenticRAGError
from agentic_rag.service import AgentService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentic-rag", description="Agentic RAG command line")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Index the documents in DOCS_DIR")
    ask = sub.add_parser("ask", help="Ask a question from the terminal")
    ask.add_argument("question")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    service = AgentService(get_settings())
    try:
        if args.command == "ingest":
            stats = service.reindex()
            print(f"Indexed {stats.chunks} chunks from {stats.documents} documents.")
        else:
            result = service.ask(args.question)
            print(result.answer)
            print("\nTrace:")
            for step in result.trace:
                print(f"  - {step}")
    except AgenticRAGError as exc:
        print(f"error: {exc}")
        return 1
    except errors.APIError as exc:
        print(f"Gemini API error {exc.code}: {exc.message}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
