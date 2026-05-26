"""
Reranker module — wraps BAAI/bge-reranker-v2-m3.

Loaded lazily on first use so the system starts fast even if the
model has not been downloaded yet.  Falls back gracefully if
FlagEmbedding is not installed or the model is unavailable.
"""
import logging
import os
from typing import Optional

import config as cfg

logger = logging.getLogger(__name__)

_reranker = None
_reranker_loaded = False


def _load_reranker():
    global _reranker, _reranker_loaded
    if _reranker_loaded:
        return _reranker
    _reranker_loaded = True
    if not cfg.RERANKER_ENABLED:
        logger.info("Reranker disabled via config")
        return None
    try:
        from FlagEmbedding import FlagReranker
        import torch
        from transformers import AutoTokenizer
        logger.info(f"Loading reranker: {cfg.RERANKER_MODEL}")
        device = ["cuda:0"] if torch.cuda.is_available() else ["cpu"]
        # Force slow tokenizer to avoid XLMRobertaTokenizer prepare_for_model bug
        _reranker = FlagReranker(
            cfg.RERANKER_MODEL,
            devices=device,
            use_fp16=True,
            use_fast_tokenizer=False,
        )
        logger.info(f"Reranker ready on {device}")
    except ImportError:
        logger.warning(
            "FlagEmbedding not installed — reranker disabled. "
            "Install with: pip install FlagEmbedding --break-system-packages"
        )
        _reranker = None
    except Exception as e:
        logger.warning(f"Reranker load failed: {e} — continuing without reranker")
        _reranker = None
    return _reranker


def rerank(query: str, hits: list[dict], top_k: int) -> list[dict]:
    """
    Score each hit against the query using the cross-encoder reranker,
    then return the top_k most relevant hits in score order.

    Falls back to returning the original hits unchanged if the reranker
    is unavailable or raises an error.

    Args:
        query:  The user query string
        hits:   List of retrieved chunk dicts (must have "text" key)
        top_k:  Number of top hits to return after reranking

    Returns:
        List of hits sorted by reranker score, length <= top_k
    """
    if not hits:
        return hits

    reranker = _load_reranker()

    if reranker is None:
        # No reranker available — return original hits truncated to top_k
        return hits[:top_k]

    try:
        pairs  = [[query, h["text"]] for h in hits]
        scores = reranker.compute_score(pairs, normalize=True)

        # Handle single-item case (compute_score returns float not list)
        if isinstance(scores, float):
            scores = [scores]

        # Attach reranker score and sort
        for h, s in zip(hits, scores):
            h["reranker_score"] = round(float(s), 4)

        ranked = sorted(hits, key=lambda h: h.get("reranker_score", 0.0), reverse=True)
        result = ranked[:top_k]

        logger.info(
            f"Reranker: {len(hits)} → {len(result)} chunks | "
            f"top score={result[0]['reranker_score'] if result else 0:.3f} | "
            f"bottom score={result[-1]['reranker_score'] if result else 0:.3f}"
        )
        return result

    except Exception as e:
        logger.warning(f"Reranker scoring failed: {e} — using original order")
        return hits[:top_k]


def is_available() -> bool:
    """Check if the reranker model is available."""
    return _load_reranker() is not None
