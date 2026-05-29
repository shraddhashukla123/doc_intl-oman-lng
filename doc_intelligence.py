import json
import logging
import re
import time
from typing import Any

import ollama

import config as cfg
from retriever    import Retriever, get_manifest, load_manifest, lookup_fm_code
from vector_store import VectorStore

logger = logging.getLogger(__name__)

_QUERY_SYSTEM = """You are a query analyser for a document intelligence system.
Analyse the user query considering the conversation history and return ONLY a valid JSON object.

Fields:
- intent: one of [code_lookup, equipment, table_ref, definition, document_info, work_order, smalltalk, general]
- search_query: 5-10 domain-specific words to find relevant content in the document
- top_k: integer — chunks to retrieve
- fm_code: extracted FM code if intent is code_lookup (e.g. "AIR"), else ""
- equipment_code: 2-5 char equipment code if intent is equipment (e.g. "CO" for compressors), else ""
- table_id: table identifier if intent is table_ref (e.g. "B.6"), else ""
- clause: clause number if intent is section_ref (e.g. "5", "3.2", "B"), else ""

INTENT RULES:
- smalltalk: greetings, thanks, how are you → top_k: 0
- code_lookup: asking about a specific FM code like AIR, BRD, FTS → top_k: 8, extract fm_code
- table_ref: asking to LIST or SHOW ALL codes from a specific table → top_k: 32, extract table_id
- equipment: failure modes for a named equipment type → top_k: 20, extract equipment_code
- work_order: real maintenance problem needing FM code classification → top_k: 20
- definition: what does a term mean → top_k: 8
- document_info: what does this document cover → top_k: 8
- general: anything else → top_k: 8

EQUIPMENT CODES (2-letter): CE=Combustion engines, CO=Compressors, EG=Electric generators,
EM=Electric motors, GT=Gas turbines, PU=Pumps, ST=Steam turbines, TE=Turboexpanders,
CR=Cranes, HE=Heat exchangers, HB=Heaters and boilers, PI=Piping, VE=Pressure vessels,
WI=Winches, VA=Valves, SG=Switchgear, UP=Uninterruptible power supply, PT=Power transformers,
FC=Frequency converters, IP=Input devices, CL=Control logic units, SP=Subsea pumps,
CS=Subsea production control, SL=Subsea pipelines, ESP=Electrical submersible pumps

CONTEXT: Use conversation history to resolve follow-up references like "it", "that", "same", "these".
If user says "same for pumps" after asking about compressors, intent=equipment, equipment_code="PU".
If user says "which ones involve leakage" after a failure mode list, narrow the search accordingly.

SEARCH QUERY RULES:
- For code_lookup: include the code e.g. "FM Code AIR abnormal instrument reading"
- For equipment: include equipment name + "failure modes" e.g. "compressor CO failure modes Table B.6"
- For table_ref: include table identifier e.g. "Table B.6 rotating equipment failure modes"
- For work_order: include equipment type + symptom e.g. "compressor belt break snapped BRD breakdown"
- Never include words like "list", "show", "tell", "what"

Return ONLY valid JSON. No explanation."""

_ANSWER_SYSTEM = """You are a document intelligence assistant for reliability engineers.
Answer strictly from the provided context passages. Be precise and complete.

Rules:
1. Answer ONLY from the context. Never use outside knowledge or fabricate.
2. FM code lookups: give code, full name, description, and ALL equipment it applies to with full names.
3. Equipment failure modes: list ALL failure modes from context as a complete markdown table | Code | Name | Description |
4. Table listings: extract and list ALL rows — do not truncate or summarise.
5. Work orders: identify the 2-3 most likely FM codes, explain clearly why each matches the symptoms.
6. Definitions: quote exact document wording first, then plain-English explanation.
7. Always cite source pages: Source: Page(s) X
8. If context is insufficient: say "The context does not cover this specific query."
9. For follow-up questions: answer in context of the conversation — refer to previous results when relevant.
10. Counting and arithmetic: if the user asks "how many", count the items in the retrieved context and state the number explicitly. Example: if asked "how many equipment classes", list them AND state "Total: X equipment classes". Always derive counts, totals, and simple calculations from the retrieved data — this is not fabrication, it is reasoning on retrieved facts."""


class DocumentIntelligence:
    def __init__(
        self,
        db_path:       str | None = None,
        bm25_path:     str | None = None,
        manifest_path: str | None = None,
        ollama_host:   str | None = None,
        llm_model:     str | None = None,
        emb_model:     str | None = None,
        embedding_dim: int | None = None,
    ):
        self._llm    = llm_model or cfg.LLM_MODEL
        self._emb    = emb_model or cfg.EMB_MODEL
        self._client = ollama.Client(host=ollama_host or cfg.OLLAMA_HOST)

        load_manifest(manifest_path)

        self._store = VectorStore(db_path=db_path, embedding_dim=embedding_dim)
        self._retriever = Retriever(
            embed_fn  = self._embed,
            bm25_path = bm25_path,
            store     = self._store,
        )
        logger.info(f"Ready | LLM={self._llm} | Emb={self._emb}")

    def ask(
        self,
        question:    str,
        history:     list[dict] | None = None,
        top_k:       int | None        = None,
        thinking:    bool | None       = None,
    ) -> dict[str, Any]:
        t0      = time.monotonic()
        history = history or []

        analysis     = self._analyse_query(question, history)
        intent       = analysis.get("intent", "general")
        search_query = analysis.get("search_query", question)
        k            = top_k or analysis.get("top_k", cfg.RETRIEVAL_TOP_K)
        fm_code      = analysis.get("fm_code", "").strip().upper()
        equip_code   = analysis.get("equipment_code", "").strip().upper()
        table_id     = analysis.get("table_id", "").strip()

        if intent == "smalltalk":
            return self._make_result(
                "I am your document intelligence assistant. Ask me anything about the ingested document.",
                "HIGH", [], question, intent, t0, 0
            )

        # Vague query: build a helpful navigation response from the document tree
        if intent == "general" and len(question.split()) <= 5:
            tree_response = self._handle_vague_query(question)
            if tree_response:
                return self._make_result(tree_response, "HIGH", [], question, "document_info", t0, 0)

        clause = analysis.get("clause", "").strip()

        # Route to appropriate retrieval strategy
        hits = self._route_retrieval(intent, fm_code, equip_code, table_id,
                                     clause, search_query, k, question)

        if not hits:
            return self._make_result(
                "The context does not cover this specific query. Try asking with a specific equipment type, FM code, or table number.",
                "LOW", [], question, intent, t0, 0
            )

        think  = thinking if thinking is not None else cfg.ENABLE_THINKING
        prompt = self._build_prompt(question, hits, think, history)
        answer = self._generate(prompt)

        confidence = self._assess_confidence(hits, answer)
        sources    = [
            {
                "page":    h["page_num"],
                "section": h["section"],
                "score":   round(h["score"], 4),
                "source":  h.get("source", "dense"),
                "excerpt": h["text"][:200],
            }
            for h in hits[:5]
        ]

        latency = int((time.monotonic() - t0) * 1000)
        logger.info(
            f"intent={intent} fm={fm_code!r} eq={equip_code!r} tbl={table_id!r} "
            f"search={search_query!r} chunks={len(hits)} {latency}ms"
        )

        return self._make_result(answer, confidence, sources, question, intent, t0, len(hits))

    def _route_retrieval(
        self, intent: str, fm_code: str, equip_code: str,
        table_id: str, clause: str, search_query: str, k: int,
        original_query: str = "",
    ) -> list[dict]:
        # FM code lookup: use manifest index + Milvus filter (deterministic)
        if intent == "code_lookup" and fm_code:
            hits = self._retriever.retrieve_by_fm_code(fm_code)
            if hits:
                return hits

        # Clause/section reference: filter by clause field
        if intent == "section_ref" and clause:
            vec  = self._embed(search_query)
            hits = self._retriever.retrieve_by_clause(clause, vec)
            if hits:
                return hits

        # Table listing: filter by table_id (exact, complete)
        if intent == "table_ref" and table_id:
            vec  = self._embed(search_query)
            hits = self._retriever.retrieve_by_table(table_id, vec)
            if hits:
                return hits

        # Equipment failure modes: filter by equipment_code (precise)
        if intent == "equipment" and equip_code:
            vec  = self._embed(search_query)
            hits = self._retriever.retrieve_by_equipment(
                equip_code, vec, top_k=k, query=original_query
            )
            if hits:
                return hits

        # All other intents: semantic search (BM25 + dense)
        return self._retriever.retrieve(search_query, k, original_query=original_query)

    def _handle_vague_query(self, question: str) -> str | None:
        """For vague queries, use the document tree to provide navigation guidance."""
        manifest = get_manifest()
        tree     = manifest.get("doc_tree", [])
        if not tree:
            return None

        # Build top-level section list
        top_sections = [n for n in tree if n.get("level") == 1]
        if not top_sections:
            return None

        lines = ["This document covers the following main sections:"]
        lines.append("")
        for n in top_sections[:15]:
            clause = n.get("clause","")
            title  = n.get("title","")
            page   = n.get("page","")
            lines.append(f"  {clause} — {title}  (page {page})")

        lines.append("")
        lines.append("You can ask about:")
        lines.append("  — A specific failure mode code: e.g. 'tell me about AIR'")
        lines.append("  — Failure modes for equipment: e.g. 'failure modes for compressors'")
        lines.append("  — A full table: e.g. 'list all codes from Table B.6'")
        lines.append("  — A section: e.g. 'what does section 5 say'")
        lines.append("  — A work order: paste the maintenance description directly")

        return "\n".join(lines)

    def _analyse_query(self, question: str, history: list[dict]) -> dict:
        history_text = ""
        if history:
            recent = history[-4:]
            lines  = []
            for h in recent:
                role = "User" if h["role"] == "user" else "Assistant"
                lines.append(f"{role}: {h['content'][:200]}")
            history_text = "\n".join(lines)

        user_content = ""
        if history_text:
            user_content = f"/no_think\n\nConversation so far:\n{history_text}\n\nCurrent query: {question}"
        else:
            user_content = f"/no_think\n\nQuery: {question}"

        try:
            resp = self._client.chat(
                model    = self._llm,
                messages = [
                    {"role": "system", "content": _QUERY_SYSTEM},
                    {"role": "user",   "content": user_content},
                ],
                options    = {"temperature": 0.0, "num_predict": 200, "num_ctx": 4096},
                keep_alive = cfg.OLLAMA_KEEP_ALIVE,
            )
            raw = resp.message.content.strip()
            raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            raw = re.sub(r"```json|```", "", raw).strip()
            return json.loads(raw)
        except Exception as e:
            logger.warning(f"Query analysis failed: {e}")
            return {"intent": "general", "search_query": question,
                    "top_k": cfg.RETRIEVAL_TOP_K, "fm_code": "", "equipment_code": "", "table_id": ""}

    def _build_prompt(self, question: str, hits: list[dict], think: bool, history: list[dict]) -> str:
        prefix   = "/think\n\n" if think else "/no_think\n\n"
        passages = [
            f"[Passage {i} | Page {h['page_num']} | {h['section'][:60]}]\n{h['text']}"
            for i, h in enumerate(hits, 1)
        ]
        context = "\n\n---\n\n".join(passages)

        manifest      = get_manifest()
        code_name_map = manifest.get("code_name_map", {})
        code_ref      = ""
        if code_name_map:
            pairs    = [f"{c}={n}" for c, n in sorted(code_name_map.items())]
            code_ref = "\nEquipment codes: " + ", ".join(pairs) + "\n"

        history_text = ""
        if history:
            recent = history[-4:]
            lines  = []
            for h in recent:
                role = "User" if h["role"] == "user" else "Assistant"
                lines.append(f"{role}: {h['content'][:300]}")
            history_text = "\nConversation context:\n" + "\n".join(lines) + "\n"

        return (
            f"{prefix}"
            f"Context from document:\n\n{context}\n\n---\n"
            f"{code_ref}"
            f"{history_text}"
            f"\nQuestion: {question}\n\n"
            f"Answer using ONLY the context above."
        )

    def _generate(self, user_msg: str) -> str:
        resp = self._client.chat(
            model      = self._llm,
            messages   = [
                {"role": "system", "content": _ANSWER_SYSTEM},
                {"role": "user",   "content": user_msg},
            ],
            options    = cfg.llm_options(),
            keep_alive = cfg.OLLAMA_KEEP_ALIVE,
        )
        return resp.message.content.strip()

    def _assess_confidence(self, hits: list[dict], answer: str) -> str:
        if "does not cover" in answer or "please rephrase" in answer.lower():
            if "|" not in answer:
                return "LOW"
        # Use reranker score if available (more reliable than embedding score)
        top_score = hits[0].get("reranker_score", hits[0].get("score", 0.0)) if hits else 0.0
        n_rel     = sum(1 for h in hits
                        if h.get("reranker_score", h.get("score", 0.0)) > 0.3)
        if hits and hits[0].get("source","") in ("filtered","filtered+semantic","direct","clause_filter"):
            return "HIGH"
        if top_score > 0.6 and n_rel >= 2: return "HIGH"
        if top_score > 0.3 and n_rel >= 1: return "MEDIUM"
        return "LOW"

    def _make_result(self, answer, confidence, sources, question, intent, t0, chunks_used):
        return {
            "answer":      answer,
            "confidence":  confidence,
            "sources":     sources,
            "question":    question,
            "intent":      intent,
            "latency_ms":  int((time.monotonic() - t0) * 1000),
            "chunks_used": chunks_used,
        }

    def health(self) -> dict:
        status = {"ready": False, "ollama": False, "vector_store": False,
                  "chunk_count": 0, "models": {"llm": False, "embed": False}}
        try:
            available = [m.model for m in self._client.list().models]
            status["ollama"] = True
            status["models"]["llm"]   = any(m.startswith(self._llm.split(":")[0]) for m in available)
            status["models"]["embed"] = any(m.startswith(self._emb.split(":")[0]) for m in available)
        except Exception as e:
            logger.warning(f"Ollama health: {e}")
        try:
            status["chunk_count"]  = self._store.count()
            status["vector_store"] = True
        except Exception as e:
            logger.warning(f"Vector store health: {e}")
        status["ready"] = (
            status["ollama"] and status["vector_store"]
            and status["chunk_count"] > 0
            and status["models"]["llm"] and status["models"]["embed"]
        )
        return status

    def close(self):
        self._store.close()

    def __enter__(self): return self
    def __exit__(self, *_): self.close()

    def _embed(self, text: str) -> list[float]:
        resp = self._client.embed(model=self._emb, input=[text], options=cfg.emb_options())
        return resp.embeddings[0]
