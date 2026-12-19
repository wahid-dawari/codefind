"""Command line: python -m codefind {search,serve}"""

import argparse
import sys

from .index import Index


def main() -> None:
    parser = argparse.ArgumentParser(prog="codefind")
    sub = parser.add_subparsers(dest="command", required=True)
    search = sub.add_parser("search", help="search a repository once")
    search.add_argument("repo")
    search.add_argument("query")
    search.add_argument("-k", type=int, default=5)
    serve = sub.add_parser("serve", help="search a repository from the browser")
    serve.add_argument("repo")
    serve.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()

    try:
        index = Index.from_repo(args.repo)
    except ValueError as exc:
        sys.exit(f"{args.repo}: {exc}")
    if args.command == "search":
        for hit in index.search(args.query, args.k):
            print(f"{hit.score:5.2f}  {hit.location}  {hit.function.name}")
    else:
        import uvicorn

        from .web import create_app

        uvicorn.run(create_app(index), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
