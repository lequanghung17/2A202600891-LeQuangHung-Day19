from __future__ import annotations

from pydantic import BaseModel, Field


class Triple(BaseModel):
    subject: str
    subject_type: str = "Other"
    relation: str
    object: str
    object_type: str = "Other"


class ExtractedTriple(Triple):
    source_id: str
    chunk_id: str | None = None


class TripleBatch(BaseModel):
    triples: list[Triple] = Field(default_factory=list)


class CorpusDocument(BaseModel):
    id: str
    query: str = ""
    title: str = ""
    link: str = ""
    snippet: str = ""
    text: str


class CorpusChunk(BaseModel):
    id: str
    source_id: str
    query: str = ""
    title: str = ""
    link: str = ""
    text: str
