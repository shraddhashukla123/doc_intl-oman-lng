import os

OLLAMA_HOST       = os.getenv("OLLAMA_HOST",        "http://localhost:11434")
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE",  "24h")

LLM_MODEL = os.getenv("LLM_MODEL", "Qwen3:30B-A3B-Instruct-2507-Q4_K_M")
EMB_MODEL = os.getenv("EMB_MODEL", "dengcao/Qwen3-Embedding-8B:Q4_K_M")

OLLAMA_NUM_GPU    = int(os.getenv("OLLAMA_NUM_GPU",    "99"))
OLLAMA_NUM_THREAD = int(os.getenv("OLLAMA_NUM_THREAD", "-1"))
OLLAMA_NUM_CTX    = int(os.getenv("OLLAMA_NUM_CTX",    "8192"))

LLM_NUM_CTX        = int(os.getenv("LLM_NUM_CTX",        "8192"))
LLM_TEMPERATURE    = float(os.getenv("LLM_TEMPERATURE",  "0.1"))
LLM_TOP_P          = float(os.getenv("LLM_TOP_P",        "0.95"))
LLM_TOP_K          = int(os.getenv("LLM_TOP_K",          "20"))
LLM_REPEAT_PENALTY = float(os.getenv("LLM_REPEAT_PENALTY", "1.1"))
LLM_MAX_TOKENS     = int(os.getenv("LLM_MAX_TOKENS",     "1500"))
ENABLE_THINKING    = os.getenv("ENABLE_THINKING", "false").lower() == "true"

EMB_NUM_CTX = int(os.getenv("EMB_NUM_CTX", "512"))

MILVUS_DB_PATH  = os.getenv("MILVUS_DB_PATH",  "./doc_store.db")
MILVUS_URI      = os.getenv("MILVUS_URI",       "")
COLLECTION_NAME = os.getenv("COLLECTION_NAME",  "document_chunks")
EMBEDDING_DIM   = int(os.getenv("EMBEDDING_DIM", "4096"))

INDEX_TYPE = "FLAT"
METRIC     = "COSINE"
NLIST      = 128
NPROBE     = 32

BM25_PATH     = os.getenv("BM25_PATH",     "./doc_bm25.json")
MANIFEST_PATH = os.getenv("MANIFEST_PATH", "./doc_manifest.json")

RETRIEVAL_TOP_K  = int(os.getenv("RETRIEVAL_TOP_K",  "8"))
MIN_SCORE        = float(os.getenv("MIN_SCORE",       "0.10"))

# Reranker settings
RERANKER_ENABLED = os.getenv("RERANKER_ENABLED", "true").lower() == "true"
RERANKER_MODEL   = os.getenv("RERANKER_MODEL",   "BAAI/bge-reranker-v2-m3")
RERANKER_TOP_K   = int(os.getenv("RERANKER_TOP_K",   "8"))
RERANKER_POOL_K  = int(os.getenv("RERANKER_POOL_K",  "30"))  # retrieve this many before reranking

CHUNK_SIZE      = int(os.getenv("CHUNK_SIZE",      "800"))
CHUNK_OVERLAP   = int(os.getenv("CHUNK_OVERLAP",   "160"))
MIN_CHUNK_CHARS = int(os.getenv("MIN_CHUNK_CHARS", "60"))
INGEST_BATCH    = int(os.getenv("INGEST_BATCH",    "16"))
OCR_PARALLEL    = int(os.getenv("OCR_PARALLEL",    "4"))
OCR_DPI         = int(os.getenv("OCR_DPI",         "120"))
OCR_CACHE_DIR   = os.getenv("OCR_CACHE_DIR",   "./ocr_cache")


def milvus_target() -> str:
    return MILVUS_URI if MILVUS_URI else MILVUS_DB_PATH


def llm_options() -> dict:
    opts = {
        "num_ctx":        LLM_NUM_CTX,
        "num_predict":    LLM_MAX_TOKENS,
        "temperature":    LLM_TEMPERATURE,
        "top_p":          LLM_TOP_P,
        "top_k":          LLM_TOP_K,
        "repeat_penalty": LLM_REPEAT_PENALTY,
    }
    if OLLAMA_NUM_GPU != 0:
        opts["num_gpu"] = OLLAMA_NUM_GPU
    if OLLAMA_NUM_THREAD != -1:
        opts["num_thread"] = OLLAMA_NUM_THREAD
    return opts


def emb_options() -> dict:
    opts = {"num_ctx": EMB_NUM_CTX}
    if OLLAMA_NUM_GPU != 0:
        opts["num_gpu"] = OLLAMA_NUM_GPU
    if OLLAMA_NUM_THREAD != -1:
        opts["num_thread"] = OLLAMA_NUM_THREAD
    return opts
