"""
Download the two retrieval models into the Hugging Face cache and report
what was downloaded (CLAUDE.md §7: embedding + reranker, CPU).

    python -m scripts.download_models

Run once; later runs find the files in the cache and download nothing.
The model names come from .env (EMBEDDING_MODEL, RERANKER_MODEL).
"""

from __future__ import annotations

import time
from pathlib import Path

from huggingface_hub import snapshot_download

from app.core.config import get_settings


ATTEMPTS = 15


def download(name: str) -> Path:
    """
    snapshot_download with retries. On this machine's network, connections to
    huggingface.co are sometimes reset mid-request (logs/stage-3-model-download-run*-failed.txt);
    a retry after a pause usually succeeds, and files already fetched are kept.
    """
    for attempt in range(1, ATTEMPTS + 1):
        try:
            # Only the files sentence-transformers needs on CPU (skip ONNX/OpenVINO/TF copies).
            return Path(snapshot_download(name, allow_patterns=["*.json", "*.txt", "*.safetensors", "*.model",
                                                                "1_Pooling/*", "*.md"], max_workers=2))
        except Exception as e:          # network errors come wrapped in several exception types
            print(f"  attempt {attempt}/{ATTEMPTS} failed: {type(e).__name__}: {str(e)[:160]}")
            if attempt == ATTEMPTS:
                raise
            time.sleep(5 * attempt)
    raise AssertionError("unreachable")


def main() -> None:
    s = get_settings()
    for name in (s.embedding_model, s.reranker_model):
        print(f"\n== {name}")
        t = time.time()
        path = download(name)
        files = sorted(p for p in path.rglob("*") if p.is_file())
        total = sum(p.stat().st_size for p in files)
        print(f"local path: {path}")
        for p in files:
            print(f"  {p.relative_to(path)}  {p.stat().st_size / 1e6:.2f} MB")
        print(f"total {total / 1e6:.1f} MB, {time.time() - t:.1f} s")


if __name__ == "__main__":
    main()
