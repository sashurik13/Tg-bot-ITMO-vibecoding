"""Small fixed local corpus; requests never select a filesystem path."""

import re
from pathlib import Path

from pydantic import Field, field_validator

from app.agent.models import Model

MATERIALS_URI = "materials://catalog"
ROOT = Path(__file__).resolve().parents[2] / "data" / "materials"
DOCUMENTS = (
    ("python-async", "Асинхронные функции Python", "python_async.md"),
    ("postgres-transactions", "Транзакции PostgreSQL", "postgres_transactions.md"),
    ("mcp-basics", "Основы MCP", "mcp_basics.md"),
)


class SearchArgs(Model):
    query: str = Field(min_length=1, max_length=160)
    limit: int = Field(default=5, ge=1, le=10, strict=True)

    @field_validator("query")
    @classmethod
    def safe_query(cls, value: str) -> str:
        value = value.strip()
        if not value or ".." in value or "/" in value or "\\" in value or "://" in value:
            raise ValueError("Invalid search query")
        return value


class MaterialMetadata(Model):
    document_id: str = Field(pattern=r"^[a-z0-9-]{1,60}$")
    title: str = Field(min_length=1, max_length=100)
    source: str = Field(pattern=r"^materials/[a-z0-9_]{1,60}\.md$")


class MaterialsCatalog(Model):
    documents: list[MaterialMetadata] = Field(max_length=3)


class MaterialHit(MaterialMetadata):
    excerpt: str = Field(max_length=240)


class SearchResult(Model):
    results: list[MaterialHit] = Field(max_length=10)


def catalog() -> MaterialsCatalog:
    return MaterialsCatalog(
        documents=[
            MaterialMetadata(document_id=identifier, title=title, source=f"materials/{filename}")
            for identifier, title, filename in DOCUMENTS
        ]
    )


def search(args: SearchArgs) -> SearchResult:
    terms = set(re.findall(r"[\w]+", args.query.casefold()))
    ranked = []
    for identifier, title, filename in DOCUMENTS:
        content = (ROOT / filename).read_text(encoding="utf-8")
        paragraphs = [part.strip() for part in content.split("\n\n") if part.strip()]
        best = max(
            paragraphs,
            key=lambda part: len(terms & set(re.findall(r"[\w]+", part.casefold()))),
        )
        score = len(terms & set(re.findall(r"[\w]+", (title + " " + best).casefold())))
        if score:
            ranked.append(
                (
                    score,
                    MaterialHit(
                        document_id=identifier,
                        title=title,
                        source=f"materials/{filename}",
                        excerpt=best[:240],
                    ),
                )
            )
    ranked.sort(key=lambda item: (-item[0], item[1].document_id))
    return SearchResult(results=[hit for _, hit in ranked[: args.limit]])
