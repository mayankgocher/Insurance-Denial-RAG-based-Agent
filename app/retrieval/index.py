"""
The Chroma store (CLAUDE.md §7, ingestion steps 3-4).

Two collections:
- `policies`: every corpus chunk, with the §5 metadata.
- `codes`: one chunk per CARC code (doc_type=code_reference, payer=ALL),
  used only by the free-text path (§10.4).

We compute embeddings ourselves and pass them in, rather than letting
Chroma embed: Chroma's default would download a different model (an ONNX
MiniLM), and the query and the documents must use the same model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.retrieval.chunker import Chunk, chunk_document
from app.retrieval.documents import ParsedDocument
from app.retrieval.models import Embedder
from app.retrieval.parse_html import parse_html
from app.retrieval.parse_pdf import parse_pdf

POLICIES = "policies"
CODES = "codes"
BATCH = 256


def open_client(path: Path | str) -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))


def get_collection(client: chromadb.ClientAPI, name: str):
    return client.get_collection(name, embedding_function=None)


def corpus_files(corpus_dir: Path | str) -> List[Path]:
    """Every policy document (the CARC JSON is handled by `code_chunks`)."""
    d = Path(corpus_dir)
    return sorted(p for p in d.iterdir() if p.suffix.lower() in (".pdf", ".html", ".htm"))


def parse_file(path: Path) -> ParsedDocument:
    return parse_pdf(path) if path.suffix.lower() == ".pdf" else parse_html(path)


def parse_corpus(corpus_dir: Path | str) -> List[Tuple[ParsedDocument, List[Chunk], int]]:
    """[(parsed document, its chunks, tiny chunks dropped)] for every corpus file."""
    out = []
    for path in corpus_files(corpus_dir):
        doc = parse_file(path)
        chunks, dropped = chunk_document(doc)
        out.append((doc, chunks, dropped))
    return out


def write_collection(client: chromadb.ClientAPI, name: str, chunks: Sequence[Chunk], embedder: Embedder) -> None:
    """(Re)create a collection and add the chunks with their embeddings."""
    try:
        client.delete_collection(name)
    except Exception:          # first build: nothing to delete
        pass
    collection = client.create_collection(name, embedding_function=None,
                                          configuration={"hnsw": {"space": "cosine"}})
    for start in range(0, len(chunks), BATCH):
        batch = chunks[start:start + BATCH]
        collection.add(ids=[c.chunk_id for c in batch],
                       documents=[c.text for c in batch],
                       metadatas=[dict(c.metadata) for c in batch],
                       embeddings=embedder.embed_documents([c.text for c in batch]))


def build_index(client: chromadb.ClientAPI, policy_chunks: Sequence[Chunk], code_chunks: Sequence[Chunk],
                embedder: Embedder) -> Dict[str, int]:
    ids = [c.chunk_id for c in list(policy_chunks) + list(code_chunks)]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunk ids")
    write_collection(client, POLICIES, policy_chunks, embedder)
    write_collection(client, CODES, code_chunks, embedder)
    return {POLICIES: len(policy_chunks), CODES: len(code_chunks)}


def all_metadata(client: chromadb.ClientAPI, name: str) -> List[dict]:
    """Every record's metadata (for the post-build checks in the log)."""
    return get_collection(client, name).get(include=["metadatas"])["metadatas"]


def flatten(chunks_per_doc: Iterable[Tuple[ParsedDocument, List[Chunk], int]]) -> List[Chunk]:
    return [c for _, chunks, _ in chunks_per_doc for c in chunks]
