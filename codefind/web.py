from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse

from .index import Index

PAGE = Path(__file__).with_name("index.html")


def create_app(index: Index) -> FastAPI:
    app = FastAPI(title="codefind")

    @app.get("/")
    def page():
        return FileResponse(PAGE)

    @app.get("/api/search")
    def search(q: str = Query(max_length=500), k: int = Query(8, ge=1, le=50)):
        return [
            {"name": h.function.name, "location": h.location, "score": round(h.score, 2),
             "doc": h.function.doc.split("\n\n")[0], "code": h.function.body}
            for h in index.search(q, k)
        ]

    return app
