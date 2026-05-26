import logging
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

from pymilvus import MilvusClient, DataType

import config as cfg

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, db_path: str | None = None, embedding_dim: int | None = None):
        target             = db_path or cfg.milvus_target()
        self.embedding_dim = embedding_dim or cfg.EMBEDDING_DIM
        self.collection    = cfg.COLLECTION_NAME
        self.client        = MilvusClient(uri=target)
        self._ensure_collection()
        logger.info(f"VectorStore → {target} (dim={self.embedding_dim})")

    def _ensure_collection(self):
        if self.client.has_collection(self.collection):
            self.client.load_collection(self.collection)
            return
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id",              DataType.VARCHAR,      max_length=64,  is_primary=True)
        schema.add_field("embedding",       DataType.FLOAT_VECTOR, dim=self.embedding_dim)
        schema.add_field("text",            DataType.VARCHAR,      max_length=8192)
        schema.add_field("page_num",        DataType.INT32)
        schema.add_field("section",         DataType.VARCHAR,      max_length=512)
        schema.add_field("chunk_index",     DataType.INT32)
        schema.add_field("chunk_type",      DataType.VARCHAR,      max_length=32)
        schema.add_field("fm_code",         DataType.VARCHAR,      max_length=16)
        schema.add_field("equipment_codes", DataType.VARCHAR,      max_length=512)
        schema.add_field("table_id",        DataType.VARCHAR,      max_length=32)
        schema.add_field("clause",          DataType.VARCHAR,      max_length=32)
        schema.add_field("parent_clause",   DataType.VARCHAR,      max_length=32)
        schema.add_field("doc_section",     DataType.VARCHAR,      max_length=256)
        idx = self.client.prepare_index_params()
        idx.add_index(
            field_name  = "embedding",
            index_type  = cfg.INDEX_TYPE,
            metric_type = cfg.METRIC,
            params      = {"nlist": cfg.NLIST},
        )
        self.client.create_collection(
            collection_name = self.collection,
            schema          = schema,
            index_params    = idx,
        )
        self.client.load_collection(self.collection)
        logger.info(f"Collection '{self.collection}' created with metadata fields")

    def drop_and_recreate(self):
        if self.client.has_collection(self.collection):
            self.client.drop_collection(self.collection)
        self._ensure_collection()

    def insert(
        self,
        chunk_ids:       list[str],
        embeddings:      list[list[float]],
        texts:           list[str],
        page_nums:       list[int],
        sections:        list[str],
        chunk_idxs:      list[int],
        chunk_types:     list[str],
        fm_codes:        list[str],
        equipment_codes: list[str],
        table_ids:       list[str],
        clauses:         list[str],
        parent_clauses:  list[str],
        doc_sections:    list[str],
        batch_size:      int = 200,
    ) -> int:
        total, inserted = len(chunk_ids), 0
        for s in range(0, total, batch_size):
            e    = min(s + batch_size, total)
            rows = [
                {
                    "id":              chunk_ids[i],
                    "embedding":       embeddings[i],
                    "text":            texts[i],
                    "page_num":        page_nums[i],
                    "section":         sections[i][:511],
                    "chunk_index":     chunk_idxs[i],
                    "chunk_type":      chunk_types[i],
                    "fm_code":         fm_codes[i],
                    "equipment_codes": equipment_codes[i][:511],
                    "table_id":        table_ids[i],
                    "clause":          clauses[i],
                    "parent_clause":   parent_clauses[i],
                    "doc_section":     doc_sections[i][:255],
                }
                for i in range(s, e)
            ]
            result    = self.client.insert(collection_name=self.collection, data=rows)
            inserted += result.get("insert_count", e - s)
        logger.info(f"Inserted {inserted} rows")
        return inserted

    def search(self, query_vector: list[float], top_k: int | None = None,
               expr: str | None = None) -> list[dict]:
        k       = top_k or cfg.RETRIEVAL_TOP_K
        results = self.client.search(
            collection_name = self.collection,
            data            = [query_vector],
            anns_field      = "embedding",
            search_params   = {"metric_type": cfg.METRIC, "params": {"nprobe": cfg.NPROBE}},
            filter          = expr,
            limit           = k,
            output_fields   = ["id","text","page_num","section","chunk_index",
                               "chunk_type","fm_code","equipment_codes","table_id",
                               "clause","parent_clause","doc_section"],
        )
        hits = []
        for hit in results[0]:
            score = hit.get("distance", 0.0)
            if score < cfg.MIN_SCORE and not expr:
                continue
            e = hit.get("entity", {})
            hits.append({
                "chunk_id":        e.get("id",""),
                "text":            e.get("text",""),
                "page_num":        e.get("page_num", 0),
                "section":         e.get("section",""),
                "chunk_index":     e.get("chunk_index", 0),
                "chunk_type":      e.get("chunk_type",""),
                "fm_code":         e.get("fm_code",""),
                "equipment_codes": e.get("equipment_codes",""),
                "table_id":        e.get("table_id",""),
                "score":           round(score, 4),
            })
        return hits

    def get_by_filter(self, expr: str, limit: int = 100) -> list[dict]:
        results = self.client.query(
            collection_name = self.collection,
            filter          = expr,
            output_fields   = ["id","text","page_num","section","chunk_type",
                               "fm_code","equipment_codes","table_id",
                               "clause","parent_clause","doc_section"],
            limit           = limit,
        )
        return [
            {
                "chunk_id":        r.get("id",""),
                "text":            r.get("text",""),
                "page_num":        r.get("page_num", 0),
                "section":         r.get("section",""),
                "chunk_type":      r.get("chunk_type",""),
                "fm_code":         r.get("fm_code",""),
                "equipment_codes": r.get("equipment_codes",""),
                "table_id":        r.get("table_id",""),
                "clause":          r.get("clause",""),
                "parent_clause":   r.get("parent_clause",""),
                "doc_section":     r.get("doc_section",""),
                "score":           1.0,
            }
            for r in results
        ]

    def count(self) -> int:
        stats = self.client.get_collection_stats(self.collection)
        return int(stats.get("row_count", 0))

    def close(self):
        self.client.close()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()
