import json
import logging
import re
from collections import defaultdict

import config as cfg
from bm25_index   import BM25Index
from vector_store import VectorStore

logger = logging.getLogger(__name__)

_MANIFEST:      dict = {}
_MANIFEST_PATH: str  = ""


def load_manifest(path: str | None = None):
    global _MANIFEST, _MANIFEST_PATH
    _MANIFEST_PATH = path or cfg.MANIFEST_PATH
    try:
        with open(_MANIFEST_PATH) as f:
            _MANIFEST = json.load(f)
        logger.info(
            f"Manifest: {len(_MANIFEST.get('learned_codes',[]))} FM codes | "
            f"{len(_MANIFEST.get('equipment_map',{}))} equipment names | "
            f"{len(_MANIFEST.get('fm_code_index',{}))} codes indexed"
        )
    except FileNotFoundError:
        logger.warning(f"Manifest not found: {_MANIFEST_PATH}")


def get_manifest() -> dict:
    return _MANIFEST


def lookup_fm_code(code: str) -> dict | None:
    index = _MANIFEST.get("fm_code_index", {})
    return index.get(code.upper())


def _merge(bm25_hits: list[dict], dense_hits: list[dict], total_k: int) -> list[dict]:
    def normalise(hits, key):
        if not hits: return {}
        mx = max(h[key] for h in hits) or 1.0
        return {h.get("id", h.get("chunk_id","")): h[key]/mx for h in hits}

    bn = normalise(bm25_hits, "bm25_score")
    dn = normalise(dense_hits, "score")
    all_ids = set(bn) | set(dn)
    ranked  = sorted(all_ids, key=lambda i: 0.6*bn.get(i,0)+0.4*dn.get(i,0), reverse=True)

    chunk_map: dict[str,dict] = {}
    for h in bm25_hits:
        cid = h.get("id", h.get("chunk_id",""))
        chunk_map[cid] = {
            "chunk_id": cid, "text": h["text"], "page_num": h["page"],
            "section":  h["section"], "score": h["bm25_score"], "source": "bm25",
        }
    for h in dense_hits:
        cid = h.get("chunk_id","")
        if cid in chunk_map:
            chunk_map[cid]["score"]  = max(chunk_map[cid]["score"], h["score"])
            chunk_map[cid]["source"] = "hybrid"
        else:
            chunk_map[cid] = {
                "chunk_id": cid, "text": h["text"], "page_num": h["page_num"],
                "section":  h["section"], "score": h["score"], "source": "dense",
            }
    return [chunk_map[cid] for cid in ranked[:total_k] if cid in chunk_map]


class Retriever:
    def __init__(self, embed_fn, bm25_path: str | None = None, store: VectorStore | None = None):
        self._embed = embed_fn
        self._store = store
        load_manifest()
        try:
            self._bm25 = BM25Index.load(bm25_path or cfg.BM25_PATH)
            logger.info(f"BM25 loaded: {len(self._bm25)} docs")
        except FileNotFoundError:
            logger.warning("BM25 not found — dense only")
            self._bm25 = None

    def retrieve_by_fm_code(self, code: str) -> list[dict]:
        if not self._store: return []
        expr = f'fm_code == "{code.upper()}"'
        return self._store.get_by_filter(expr, limit=50)

    def retrieve_by_table(self, table_id: str, query_vec: list[float]) -> list[dict]:
        expr    = f'table_id == "{table_id}"'
        hits    = self._store.get_by_filter(expr, limit=100) if self._store else []
        if hits:
            for h in hits: h["source"] = "filtered"
        return hits

    def retrieve_by_equipment(self, equip_code: str, query_vec: list[float], top_k: int = 30) -> list[dict]:
        if not self._store: return []
        expr = f'equipment_codes like "%{equip_code}%"'
        hits = self._store.search(query_vec, top_k=top_k, expr=expr)
        if hits:
            for h in hits: h["source"] = "filtered+semantic"
        bm25_hits = self._bm25_search(equip_code + " failure modes", top_k // 2) if self._bm25 else []
        equip_bm25 = [h for h in bm25_hits if equip_code in h.get("text","")]
        return _merge(equip_bm25, hits, top_k)

    def retrieve(self, search_query: str, top_k: int) -> list[dict]:
        bm25_hits  = self._bm25_search(search_query, top_k)
        dense_hits = self._dense_search(search_query, top_k)
        return _merge(bm25_hits, dense_hits, top_k)

    def _bm25_search(self, query: str, k: int) -> list[dict]:
        if not self._bm25: return []
        try:
            return self._bm25.search(query, top_k=k)
        except Exception as e:
            logger.warning(f"BM25 error: {e}")
            return []

    def _dense_search(self, query: str, k: int) -> list[dict]:
        if not self._store: return []
        try:
            return self._store.search(self._embed(query), top_k=k)
        except Exception as e:
            logger.warning(f"Dense error: {e}")
            return []
