import argparse
import json
import logging
import re
import time

import ollama

import config as cfg
from bm25_index    import BM25Index
from pdf_extractor import extract_and_chunk
from vector_store  import VectorStore

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(message)s",
    datefmt = "%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def embed_batch(client: ollama.Client, texts: list[str]) -> list[list[float]]:
    resp = client.embed(model=cfg.EMB_MODEL, input=texts, options=cfg.emb_options())
    return resp.embeddings


def build_fm_code_index(chunks) -> dict:
    index = {}
    for c in chunks:
        if c.chunk_type != "fm_matrix" or not c.fm_code:
            continue
        code = c.fm_code
        if code not in index:
            m_name = re.search(r"Description: ([^|]+)", c.text)
            name_part = m_name.group(1).strip() if m_name else ""
            parts = name_part.split("  ", 1) if "  " in name_part else [name_part, ""]
            index[code] = {"name": parts[0].strip(), "description": parts[-1].strip(), "tables": {}}
        if c.table_id and c.equipment_codes:
            equip_list = [e.strip() for e in c.equipment_codes.split(",") if e.strip()]
            index[code]["tables"][c.table_id] = equip_list
    return index


def run(pdf_path: str, force: bool = False):
    t0 = time.time()
    logger.info(f"Ingestion started | PDF: {pdf_path}")

    chunks, manifest = extract_and_chunk(pdf_path)
    logger.info(f"Extracted {len(chunks)} chunks from document")

    client = ollama.Client(host=cfg.OLLAMA_HOST)
    store  = VectorStore()

    if force:
        logger.info("Force re-ingest — dropping and recreating collection")
        store.drop_and_recreate()

    to_ingest = chunks

    all_ids   = []; all_vecs  = []; all_texts = []
    all_pages = []; all_sects = []; all_idxs  = []
    all_types = []; all_fmcodes = []; all_eqcodes = []; all_tids = []
    all_clauses = []; all_parents = []; all_sections = []

    batch_size = cfg.INGEST_BATCH
    for i in range(0, len(to_ingest), batch_size):
        batch = to_ingest[i:i + batch_size]
        texts = [c.text for c in batch]
        vecs  = embed_batch(client, texts)

        all_ids.extend([c.chunk_id           for c in batch])
        all_vecs.extend(vecs)
        all_texts.extend(texts)
        all_pages.extend([c.page_num          for c in batch])
        all_sects.extend([c.section_heading   for c in batch])
        all_idxs.extend([c.chunk_index        for c in batch])
        all_types.extend([c.chunk_type        for c in batch])
        all_fmcodes.extend([c.fm_code         for c in batch])
        all_eqcodes.extend([c.equipment_codes for c in batch])
        all_tids.extend([c.table_id           for c in batch])
        all_clauses.extend([c.clause          for c in batch])
        all_parents.extend([c.parent_clause   for c in batch])
        all_sections.extend([c.doc_section    for c in batch])

        if (i // batch_size + 1) % 10 == 0 or i + batch_size >= len(to_ingest):
            logger.info(f"Embedded {min(i+batch_size, len(to_ingest))}/{len(to_ingest)} chunks")

    if all_ids:
        store.insert(
            all_ids, all_vecs, all_texts, all_pages, all_sects,
            all_idxs, all_types, all_fmcodes, all_eqcodes, all_tids,
            all_clauses, all_parents, all_sections
        )

    actual_dim   = len(all_vecs[0]) if all_vecs else cfg.EMBEDDING_DIM
    total_in_db  = store.count()
    store.close()

    bm25 = BM25Index()
    for c in chunks:
        bm25.add(c.chunk_id, c.text, c.page_num, c.section_heading,
                 metadata={"chunk_type": c.chunk_type})
    bm25.finalise()
    bm25.save(cfg.BM25_PATH)
    logger.info(f"BM25 index saved: {len(bm25)} docs → {cfg.BM25_PATH}")

    fm_code_index = build_fm_code_index(chunks)
    logger.info(f"FM code index built: {len(fm_code_index)} codes")

    manifest_data = {
        "learned_codes":     sorted(manifest.learned_codes),
        "equipment_map":     manifest.equipment_map,
        "code_to_category":  manifest.code_to_category,
        "code_name_map":     manifest.code_name_map,
        "fm_code_index":     fm_code_index,
        "doc_tree":          manifest.doc_tree,
        "table_pages_count": len(manifest.table_pages),
        "total_pages":       manifest.total_pages,
        "total_chunks":      manifest.total_chunks,
    }
    with open(cfg.MANIFEST_PATH, "w") as f:
        json.dump(manifest_data, f, indent=2)
    logger.info(f"Manifest saved → {cfg.MANIFEST_PATH}")

    elapsed = round(time.time() - t0, 1)
    print("\nIngestion complete")
    print(f"  Total chunks    : {len(chunks)}")
    print(f"  Total in DB     : {total_in_db}")
    print(f"  BM25 docs       : {len(bm25)}")
    print(f"  Embedding dim   : {actual_dim}")
    print(f"  FM codes learned: {len(manifest.learned_codes)}")
    print(f"  FM code index   : {len(fm_code_index)} codes indexed")
    print(f"  Mechanism rows  : {sum(1 for c in chunks if c.chunk_type=='mechanism_row')} (Table B.2)")
    print(f"  Cause rows      : {sum(1 for c in chunks if c.chunk_type=='cause_row')} (Table B.3)")
    print(f"  Document tree   : {len(manifest.doc_tree)} heading nodes")
    print(f"  Equipment names : {len(manifest.equipment_map)}")
    print(f"  Elapsed         : {elapsed}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a PDF into the document intelligence store")
    parser.add_argument("--pdf",   required=True, help="Path to PDF file")
    parser.add_argument("--force", action="store_true", help="Drop and re-ingest everything")
    args = parser.parse_args()
    run(args.pdf, force=args.force)
