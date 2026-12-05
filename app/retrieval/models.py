"""
The two local models (CLAUDE.md §7), behind small interfaces.

- Embedder: `BAAI/bge-small-en-v1.5` (384-dim, ~130 MB, fine on CPU).
- Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2` (~90 MB, CPU).

Why the interfaces: the retrieval logic (filters, BM25, fusion, threshold,
quota) is tested offline with tiny fake models, so tests never download
anything. The real classes load sentence-transformers lazily, only when
first used.
"""

from __future__ import annotations

from typing import List, Protocol, Sequence

# BGE v1.5 recommends this instruction on short queries (not on passages).
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]: ...
    def embed_query(self, text: str) -> List[float]: ...


class Reranker(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> List[float]: ...


def _load(cls, model_name: str):
    """
    Load from the local Hugging Face cache first; go online only if the model
    is not cached (scripts/download_models.py fetches both). Loading online
    re-checks the Hub on every start, which fails on a flaky connection.
    """
    try:
        return cls(model_name, device="cpu", local_files_only=True)
    except OSError:
        return cls(model_name, device="cpu")


class SentenceTransformerEmbedder:
    """Normalised embeddings, so cosine distance in Chroma = 1 - dot product."""

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = _load(SentenceTransformer, model_name)

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        vectors = self.model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True,
                                    show_progress_bar=len(texts) > 200)
        return vectors.tolist()

    def embed_query(self, text: str) -> List[float]:
        prompt = BGE_QUERY_INSTRUCTION if "bge" in self.model_name.lower() else None
        return self.model.encode([text], prompt=prompt, normalize_embeddings=True)[0].tolist()


class CrossEncoderReranker:
    """
    Returns raw logits (no sigmoid), which is what the 0.0 threshold in
    CLAUDE.md §7 refers to: logit > 0 means the model thinks "relevant" is
    more likely than not.
    """

    def __init__(self, model_name: str) -> None:
        import torch
        from sentence_transformers import CrossEncoder
        self.model_name = model_name
        self.model = _load(CrossEncoder, model_name)
        self._identity = torch.nn.Identity()

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        if not texts:
            return []
        scores = self.model.predict([(query, t) for t in texts], activation_fn=self._identity,
                                    show_progress_bar=False)
        return [float(s) for s in scores]
