import re
import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import fitz

import config as cfg

logger = logging.getLogger(__name__)

_NOISE_PATTERNS = [
    re.compile(r"Copyright International Organization.*?No reproduction", re.DOTALL),
    re.compile(r"Licensee=.*?MDT"),
    re.compile(r"--`[^`\n]{0,120}`--"),
    re.compile(r"`[,`]{3,}`"),
    re.compile(r"or networking permitted without license from IHS"),
    re.compile(r"©\s*ISO \d{4}[^a-z]{0,60}"),
    re.compile(r"[ \t]{3,}"),
]
_HEADING_PATTERNS = [
    re.compile(r"^(\d+(?:\.\d+)*)\s{1,4}([A-Z].{3,})$"),          # "5.2 Purpose of data"
    re.compile(r"^(Annex\s+[A-Z][.\d]*)\s+(.+)$"),                  # "Annex B Failure modes"
    re.compile(r"^(Table\s+[A-Z0-9.]+)\s+[—–]\s*(.+)$"),           # "Table B.6 — Rotating..."
    re.compile(r"^(Figure\s+[A-Z0-9.]+)\s+[—–]\s*(.+)$"),          # "Figure 1 — ..."
]
_STRUCTURAL_TOKENS = {
    "NOTE","ISO","IEC","API","THE","AND","FOR","NOT","REF",
    "SEE","ALL","CODE","TABLE","FIGURE",
}

# Populated dynamically at ingest time — no hardcoding
_mech_categories: dict = {}


# ─────────────────────────────────────────────────────────
# Document Tree Node
# ─────────────────────────────────────────────────────────

@dataclass
class DocNode:
    """A node in the document heading hierarchy."""
    clause:   str            # e.g. "5.2", "B.6", "3"
    title:    str            # e.g. "Purpose of data collection"
    level:    int            # 1=top, 2=sub, 3=sub-sub
    page_num: int
    parent:   str = ""       # parent clause e.g. "5" for "5.2"
    children: list = field(default_factory=list)

    def full_path(self) -> str:
        if self.parent:
            return f"{self.parent} > {self.clause}"
        return self.clause


# ─────────────────────────────────────────────────────────
# Chunk dataclass — now carries hierarchical context
# ─────────────────────────────────────────────────────────

@dataclass
class Chunk:
    chunk_id:        str
    text:            str
    page_num:        int
    section_heading: str
    chunk_index:     int
    chunk_type:      str
    fm_code:         str = ""
    equipment_codes: str = ""
    table_id:        str = ""
    clause:          str = ""   # NEW: e.g. "5.2", "B.6", "3.20"
    parent_clause:   str = ""   # NEW: e.g. "5", "B", "3"
    doc_section:     str = ""   # NEW: top-level section name e.g. "Terms and definitions"
    char_count:      int = field(init=False)

    def __post_init__(self):
        self.char_count = len(self.text)
        if not self.fm_code and self.chunk_type == "fm_matrix":
            self._parse_metadata()

    def _parse_metadata(self):
        m = re.search(r"FM Code: ([A-Z]{2,6})", self.text)
        if m:
            self.fm_code = m.group(1)
        m = re.search(r"Table ([A-Z])\.(\d+)", self.text)
        if m:
            self.table_id = f"{m.group(1)}.{m.group(2)}"
        m = re.search(r"Applies to: (.+)$", self.text, re.MULTILINE)
        if m:
            codes = re.findall(r"\b([A-Z]{2,5})\b", m.group(1))
            skip  = {"FM","Code","Table","Failure","Mode","Description","Applies","TO"}
            seen, unique = set(), []
            for c in codes:
                if c not in skip and c not in seen:
                    seen.add(c); unique.append(c)
            self.equipment_codes = ",".join(unique)

    def to_dict(self):
        return {k: getattr(self, k) for k in [
            "chunk_id","text","page_num","section_heading","chunk_index",
            "chunk_type","fm_code","equipment_codes","table_id",
            "clause","parent_clause","doc_section",
        ]}


@dataclass
class DocumentManifest:
    total_pages:      int
    table_pages:      set
    learned_codes:    set
    table_headings:   dict
    equipment_map:    dict
    code_to_category: dict
    code_name_map:    dict
    total_chunks:     int
    table_chunks:     int
    prose_chunks:     int
    doc_tree:         list   # NEW: list of DocNode dicts for top-level sections


# ─────────────────────────────────────────────────────────
# Document Tree Builder
# ─────────────────────────────────────────────────────────

def _parse_heading_line(line: str) -> Optional[tuple[str, str, int]]:
    """
    Returns (clause, title, level) if line is a heading, else None.
    Level: 1=top section, 2=subsection, 3=sub-subsection
    """
    s = line.strip()
    if not s or len(s) < 4:
        return None

    for pat in _HEADING_PATTERNS:
        m = pat.match(s)
        if m:
            clause = m.group(1).strip()
            title  = m.group(2).strip() if len(m.groups()) > 1 else s

            # Determine level from clause structure
            if re.match(r"^\d+\.\d+\.\d+", clause):
                level = 3
            elif re.match(r"^\d+\.\d+", clause):
                level = 2
            elif re.match(r"^\d+$", clause):
                level = 1
            elif re.match(r"^Annex\s+[A-Z]", clause):
                level = 1
            elif re.match(r"^Table\s+", clause):
                level = 2
            elif re.match(r"^Figure\s+", clause):
                level = 2
            else:
                level = 1

            return clause, title, level

    return None


def _get_parent_clause(clause: str) -> str:
    """Infer parent clause from clause string."""
    # "5.2.1" → "5.2"
    if re.match(r"^\d+\.\d+\.\d+", clause):
        return ".".join(clause.split(".")[:2])
    # "5.2" → "5"
    if re.match(r"^\d+\.\d+", clause):
        return clause.split(".")[0]
    # "B.6" or "Table B.6" → "B" or "Annex B"
    m = re.match(r"Table\s+([A-Z])\.(\d+)", clause)
    if m:
        return f"Annex {m.group(1)}"
    m = re.match(r"Annex\s+([A-Z])\.(\d+)", clause)
    if m:
        return f"Annex {m.group(1)}"
    return ""


def build_doc_tree(doc) -> list[DocNode]:
    """
    Scan all pages and build a flat list of DocNodes representing
    the document heading hierarchy.
    """
    nodes: list[DocNode] = []
    seen_clauses: set = set()

    for page_idx, page in enumerate(doc):
        page_num  = page_idx + 1
        page_text = page.get_text("text").replace("\xa0", " ")

        for line in page_text.splitlines():
            result = _parse_heading_line(line)
            if not result:
                continue
            clause, title, level = result
            if clause in seen_clauses:
                continue
            seen_clauses.add(clause)

            parent = _get_parent_clause(clause)
            nodes.append(DocNode(
                clause   = clause,
                title    = title[:120],
                level    = level,
                page_num = page_num,
                parent   = parent,
            ))

    logger.info(f"Document tree: {len(nodes)} headings found")
    return nodes


def _find_clause_for_page(page_num: int, nodes: list[DocNode]) -> tuple[str, str, str]:
    """
    Given a page number, find the most specific clause active on that page.
    Returns (clause, parent_clause, doc_section).
    """
    active_clause = ""
    active_parent = ""
    active_section = ""

    for node in nodes:
        if node.page_num <= page_num:
            active_clause  = node.clause
            active_parent  = node.parent
            # Track top-level section name
            if node.level == 1:
                active_section = node.title
        else:
            break

    return active_clause, active_parent, active_section


# ─────────────────────────────────────────────────────────
# Existing helpers (unchanged)
# ─────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    text = text.replace("\xa0"," ").replace("\ufeff","").replace("\x08","")
    for pat in _NOISE_PATTERNS:
        text = pat.sub(" ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(l.rstrip() for l in text.splitlines()).strip()


def _norm(text):
    text = text.replace("\xa0"," ").replace("\ufeff","").replace("\x08","")
    text = re.sub(r"-\n\s*","",text)
    text = re.sub(r"\n+"," ",text)
    return re.sub(r"\s{2,}"," ",text).strip()


def _is_heading(line):
    return _parse_heading_line(line) is not None


def _get_blocks(page):
    out = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0: continue
        raw  = " ".join(" ".join(s["text"] for s in l["spans"]) for l in b.get("lines",[]))
        text = _norm(raw)
        if text and len(text) > 2:
            out.append({"x0":b["bbox"][0],"y0":b["bbox"][1],
                        "x1":b["bbox"][2],"y1":b["bbox"][3],"text":text})
    return out


def _sliding_windows(text, page, heading, clause="", parent="", section=""):
    out, start = [], 0
    while start < len(text):
        chunk = text[start:start+cfg.CHUNK_SIZE].strip()
        if chunk:
            out.append((chunk, page, heading, "prose", clause, parent, section))
        if start+cfg.CHUNK_SIZE >= len(text): break
        start += cfg.CHUNK_SIZE - cfg.CHUNK_OVERLAP
    return out


def _classify_page(blocks) -> str:
    for b in blocks:
        if b["x0"] < 115:
            codes = re.findall(r"\b([A-Z]{2,5})\b", b["text"])
            real  = [c for c in codes if c not in _STRUCTURAL_TOKENS and len(c) >= 2]
            if len(real) >= 4:
                fm_cols = [bb for bb in blocks
                           if bb["x0"] > 150 and re.match(r"^[A-Z]{2,5}\s", bb["text"])]
                if len(fm_cols) >= 3:
                    return "fm_matrix"
    has_numeric = any(re.match(r"^Table\s+\d+[^A-Z]", b["text"]) for b in blocks)
    has_req     = sum(1 for b in blocks if "(*)" in b["text"]) >= 2
    if has_numeric and has_req: return "data_field_table"
    if sum(1 for b in blocks if "....." in b["text"]) >= 3: return "toc"
    # Failure mechanism table (Table B.2 style): numbered codes like "1 Mechanical failure", "1.1 Leakage"
    # Requires sub-codes with dot notation (1.1, 2.3 etc) to distinguish from taxonomy table
    sub_codes = sum(1 for b in blocks if re.match(r"^\d+\.\d+\s+[A-Z]", b["text"]) and len(b["text"]) > 8)
    if sub_codes >= 3: return "mechanism_table"
    if sum(1 for b in blocks if re.match(r"^\d+\.\d+\s+\w",b["text"])) >= 3: return "definitions"
    has_tbl = any(re.match(r"^Table\s+[A-Z0-9.]+\s+[—–]",b["text"]) and b["y0"]<200 for b in blocks)
    if has_tbl:
        rows = [b for b in blocks if 60<=b["x0"]<=200 and len(b["text"])>8]
        xs   = [round(b["x0"]/5)*5 for b in rows]
        if xs and Counter(xs).most_common(1)[0][1] >= 3: return "spec_table"
    return "prose"


def _parse_fm_matrix(page, heading, code_name_map, clause="", parent="", section=""):
    blocks,words = _get_blocks(page), page.get_text("words")
    equip_codes, equip_y = [], {}
    for b in blocks:
        if b["x0"] < 115:
            codes = re.findall(r"\b([A-Z]{2,5})\b", b["text"])
            real  = [c for c in codes if c not in _STRUCTURAL_TOKENS]
            if len(real) < 4:
                continue
            part = b["text"]
            equip_codes = [c for c in re.findall(r"\b([A-Z]{2,5})\b",part) if c not in _STRUCTURAL_TOKENS]
            for w in words:
                if w[4].strip() in equip_codes and 80<=w[0]<=115:
                    equip_y[w[4].strip()] = (w[1]+w[3])/2
            break
    if not equip_codes: return []
    chunks = []
    for b in blocks:
        if b["x0"]<=155 or b["x0"]>=545: continue
        m = re.match(r"^([A-Z]{2,5})\s+(.+)",b["text"])
        if not m or m.group(1) in _STRUCTURAL_TOKENS: continue
        code,rest = m.group(1), m.group(2).strip()
        xws = [w for w in words if abs(w[0]-b["x0"])<6 and w[4].strip()=="X"]
        applies = []
        if equip_y and xws:
            for xw in xws:
                x_y     = (xw[1]+xw[3])/2
                closest = min(equip_y.items(),key=lambda kv:abs(kv[1]-x_y),default=(None,None))
                if closest[0] and abs(closest[1]-x_y)<15 and closest[0] not in applies:
                    applies.append(closest[0])
        if not applies:
            n = len(re.findall(r"\bX\b",rest)); applies = equip_codes[:n] if n else []
        desc    = re.sub(r"(\s+X)+\s*$","",rest).strip()
        app_str = ", ".join(f"{c} ({code_name_map.get(c,c)})" for c in applies) if (code_name_map and applies) else ", ".join(applies) or "see table"
        # Include clause context in chunk text for better retrieval
        chunks.append((
            f"{heading} | FM Code: {code} | Description: {desc} | Applies to: {app_str}",
            clause, parent, section
        ))
    return chunks


def _parse_data_field_table(page, heading, clause="", parent="", section=""):
    blocks,chunks,cat = _get_blocks(page),[],""
    for b in sorted(blocks,key=lambda x:x["y0"]):
        text,x0 = b["text"],b["x0"]
        if any(n in text for n in ["©","--`","indicates the minimum"]): continue
        if re.match(r"^[a-h]\s+",text) or len(text)<8: continue
        if x0<90 and len(text)<50:
            if "data" in text.lower() or "identification" in text.lower(): cat=text.strip()
            continue
        if 55<=x0<=165:
            req   = "(required)" if "(*)" in text else "(optional)"
            clean = re.sub(r"\s+[a-h]$","",text.replace("(*)","")).strip()
            chunks.append((
                f"{heading}{f' | Category: {cat}' if cat else ''} | Field: {clean} {req}",
                clause, parent, section
            ))
    return chunks


def _extract_code_name_map(doc):
    code_name = {}
    skip      = {"IEC","NEMA","IEEE","BS","UL","No","Yes","NA","Table","Annex"}
    pat1 = re.compile(r"([A-Z][a-z][a-z ,/\-]{3,40}?)\s+([A-Z]{2,5})\s+(?:No\b|A\.\d|Yes|\d+)", re.MULTILINE)
    for page in doc:
        text = page.get_text("text").replace("\xa0", " ")
        for m in pat1.finditer(text):
            name = re.sub(r"\s+[a-z]$", "", m.group(1)).strip()
            code = m.group(2)
            if code in skip: continue
            if not (2 <= len(code) <= 5): continue
            if len(name) < 4 or len(name) > 50: continue
            if not name[0].isupper(): continue
            if code in code_name: continue
            if name.endswith(",") or name.endswith("."): continue
            if any(w in name.lower() for w in ["see ","refer","note:","i.e.","e.g.","analysis","system","data","method"]): continue
            code_name[code] = name
    logger.info(f"Code→name: {len(code_name)} entries from document")
    return code_name


def _extract_equipment_map(pdf_data):
    equip_map,code_to_cat = {},{}
    doc  = fitz.open(stream=pdf_data,filetype="pdf")
    npat = re.compile(r"([A-Z][a-z][a-z ,/\-]+?)\s+([A-Z]{2,5})\s+(?:No\b|A\.\d|$)",re.MULTILINE)
    for page in doc:
        for m in npat.finditer(page.get_text("text").replace("\xa0"," ")):
            name = re.sub(r"\s+[a-z]$","",m.group(1)).strip().lower()
            code = m.group(2)
            if code not in _STRUCTURAL_TOKENS and len(name)>=3 and name not in equip_map:
                equip_map[name] = code
    for page in doc:
        pt = page.get_text("text").replace("\xa0"," ")
        for mh in re.finditer(r"Table B\.\d+\s*[—–]\s*([^—–]+?)\s*[—–]\s*Failure modes",pt):
            cat  = mh.group(1).strip().lower()
            after= pt[mh.end():]
            mc   = re.search(r"Equipment\s*Class\s*Code\s*\n?((?:[A-Z]{2,5}[\s\n]+){2,20})",after)
            if mc:
                for code in re.findall(r"[A-Z]{2,5}",mc.group(1)):
                    if code not in _STRUCTURAL_TOKENS: code_to_cat[code]=cat
    doc.close()
    logger.info(f"Equipment map: {len(equip_map)} names")
    return equip_map,code_to_cat


# ─────────────────────────────────────────────────────────
# Main extraction function
# ─────────────────────────────────────────────────────────

def extract_and_chunk(pdf_path: str) -> tuple[list[Chunk], DocumentManifest]:
    logger.info(f"Extracting: {pdf_path}")
    with open(pdf_path,"rb") as f: pdf_data = f.read()
    doc           = fitz.open(stream=pdf_data,filetype="pdf")
    code_name_map = _extract_code_name_map(doc)
    total_pages   = len(doc)

    # Build document tree first
    doc_tree = build_doc_tree(doc)
    logger.info(f"Document tree built: {len(doc_tree)} nodes")

    # Pre-scan document for failure mechanism category headers
    # Restricted to last 120 pages (Annex area) to avoid matching main clause headers
    # Uses keyword filter to distinguish "Mechanical failure" from "Scope"
    global _mech_categories
    _mech_categories = {}
    mech_page_start = max(1, total_pages - 120)
    _cat_pattern     = re.compile(r"^([1-9])\s+([A-Z][a-z][a-zA-Z/ ]{2,35})(?=\s+\1\.|\s*$)")
    _mech_keywords   = re.compile(r"failure|influence|miscellaneous", re.IGNORECASE)
    for page_idx2, page2 in enumerate(doc):
        if page_idx2 < mech_page_start: continue
        for b in _get_blocks(page2):
            m = _cat_pattern.match(b["text"])
            if m:
                name = m.group(2).strip()
                if _mech_keywords.search(name):
                    _mech_categories[m.group(1)] = name
    if _mech_categories:
        logger.info(f"Failure mechanism categories learned from document: {_mech_categories}")
    else:
        logger.info("No failure mechanism categories found — will label by code number only")

    raw:           list[tuple] = []   # (text, page, heading, ctype, clause, parent, section)
    learned_codes: set         = set()
    table_pages:   set         = set()
    table_headings:dict        = {}
    cur_heading                = "Document"
    cur_table_hdg              = ""

    for page_idx, page in enumerate(doc):
        page_num  = page_idx + 1
        page_text = _clean(page.get_text("text"))
        blocks    = _get_blocks(page)

        # Get hierarchical context for this page
        clause, parent_clause, doc_section = _find_clause_for_page(page_num, doc_tree)

        for line in page_text.splitlines():
            ls = line.strip()
            result = _parse_heading_line(ls)
            if result:
                c, t, _ = result
                cur_heading = ls
                if re.match(r"^Table\s+[A-Z0-9.]+\s+[—–]",ls):
                    cur_table_hdg = ls
                    table_headings[page_num] = ls

        pc = _classify_page(blocks)

        if pc == "fm_matrix":
            table_pages.add(page_num)
            for item in _parse_fm_matrix(page, cur_table_hdg, code_name_map, clause, parent_clause, doc_section):
                text, cl, par, sec = item
                raw.append((text, page_num, cur_table_hdg, "fm_matrix", cl, par, sec))
                m = re.search(r"FM Code: ([A-Z]{2,5})", text)
                if m: learned_codes.add(m.group(1))

        elif pc == "data_field_table":
            table_pages.add(page_num)
            for item in _parse_data_field_table(page, cur_table_hdg, clause, parent_clause, doc_section):
                text, cl, par, sec = item
                raw.append((text, page_num, cur_table_hdg, "data_field", cl, par, sec))

        elif pc == "toc":
            pass

        elif pc == "mechanism_table":
            # Discriminate Table B.2 (failure mechanism) from Table B.3 (failure cause)
            # using the table heading tracked in cur_table_hdg
            is_cause_table = bool(re.search(
                r"Table B\.3|B\.2\.3|Failure cause",
                cur_table_hdg or cur_heading, re.IGNORECASE
            ))
            table_label = "Table B.3 Failure cause"     if is_cause_table else "Table B.2 Failure mechanism"
            ctype       = "cause_row"                   if is_cause_table else "mechanism_row"

            table_pages.add(page_num)
            for b in sorted(blocks, key=lambda x: x["y0"]):
                text = b["text"]
                if any(n in text for n in ["©","--`"]): continue
                # Category header e.g. "1 Mechanical failure" or "1 Design-related"
                cat_m = re.match(r"^([1-9])\s+([A-Z][a-z][a-zA-Z/ ]{2,40?})(?=\s+\1\.|\s*$)", text)
                if cat_m and not re.match(r"^\d+\.\d+", text):
                    cat_code = cat_m.group(1)
                    cat_name = re.sub(r"\s+\d.*$", "", cat_m.group(2)).strip()
                    mech_cur_category = f"Code {cat_code}: {cat_name}"
                    raw.append((
                        f"{table_label} category: {mech_cur_category}",
                        page_num, cur_table_hdg, ctype,
                        clause, parent_clause, doc_section
                    ))
                    gen_m = re.search(r"\d+\.0\s+General\s+(.{10,200})", text)
                    if gen_m:
                        raw.append((
                            f"{table_label} | {mech_cur_category} | Code {cat_code}.0 General: {gen_m.group(1)[:200]}",
                            page_num, cur_table_hdg, ctype,
                            clause, parent_clause, doc_section
                        ))
                    continue
                # Sub-code row: "1.1 Leakage", "1.1 Improper capacity" etc
                sub_m = re.match(r"^(\d+\.\d+)\s+(.+)", text)
                if sub_m and len(text) > 8:
                    subcode  = sub_m.group(1)
                    cat_num  = subcode.split(".")[0]
                    cat_name = _mech_categories.get(cat_num, f"Category {cat_num}")
                    category = f"Code {cat_num}: {cat_name}"
                    desc     = sub_m.group(2).strip()
                    raw.append((
                        f"{table_label} | {category} | Code {subcode}: {desc}",
                        page_num, cur_table_hdg, ctype,
                        clause, parent_clause, doc_section
                    ))
                elif len(text) > 20:
                    cat_label = locals().get("mech_cur_category", "")
                    if cat_label:
                        raw.append((
                            f"{table_label} | {cat_label} | {text}",
                            page_num, cur_table_hdg, ctype,
                            clause, parent_clause, doc_section
                        ))

        elif pc == "spec_table":
            table_pages.add(page_num)
            # Detect numbered classification tables (e.g. Table 2 — Taxonomy)
            # If 4+ blocks start with digits 1-9, group them into a single chunk
            numbered_rows = [b["text"] for b in sorted(blocks, key=lambda x: x["y0"])
                             if re.match(r"^[1-9]\s+[A-Z]", b["text"]) and len(b["text"]) > 10]
            if len(numbered_rows) >= 4:
                # Build a single comprehensive chunk for the whole classification table
                heading_text = cur_table_hdg or cur_heading
                all_rows = []
                for b in sorted(blocks, key=lambda x: x["y0"]):
                    text = b["text"]
                    if any(n in text for n in ["©","--`"]): continue
                    if re.match(r"^Table\s+", text) and "—" in text: continue
                    if len(text) < 5: continue
                    all_rows.append(text)
                combined = f"{heading_text}\n" + "\n".join(all_rows)
                if len(combined) > cfg.CHUNK_SIZE:
                    # Sliding window for very long tables
                    raw.extend(_sliding_windows(combined, page_num, cur_heading,
                                                clause, parent_clause, doc_section))
                else:
                    raw.append((combined, page_num, cur_table_hdg, "table_row",
                                clause, parent_clause, doc_section))
            else:
                for b in sorted(blocks,key=lambda x:x["y0"]):
                    text = b["text"]
                    if any(n in text for n in ["ISO","©","--`"]): continue
                    if re.match(r"^Table\s+",text) and "—" in text: continue
                    if len(text)<15: continue
                    if 60<=b["x0"]<=200:
                        raw.append((
                            f"{cur_table_hdg+': ' if cur_table_hdg else ''}{text}",
                            page_num, cur_table_hdg, "table_row",
                            clause, parent_clause, doc_section
                        ))

        elif pc == "definitions":
            # Group consecutive blocks into a single definition chunk per clause
            cur_def_clause = ""
            cur_def_lines  = []
            for b in sorted(blocks, key=lambda x: x["y0"]):
                text = _norm(b["text"])
                if not text or len(text) < 5: continue
                if any(n in text for n in ["©","--`"]): continue
                # Detect clause number start: "3.8 corrective maintenance..."
                clause_m = re.match(r"^(\d+\.\d+)\s+(.+)", text)
                if clause_m:
                    # Save previous definition
                    if cur_def_lines:
                        full = " ".join(cur_def_lines).strip()
                        if len(full) >= cfg.MIN_CHUNK_CHARS:
                            raw.append((full, page_num, cur_heading, "prose",
                                        cur_def_clause, parent_clause, doc_section))
                    cur_def_clause = clause_m.group(1)
                    cur_def_lines  = [text]
                else:
                    cur_def_lines.append(text)
            # Save last definition
            if cur_def_lines:
                full = " ".join(cur_def_lines).strip()
                if len(full) >= cfg.MIN_CHUNK_CHARS:
                    raw.append((full, page_num, cur_heading, "prose",
                                cur_def_clause or clause, parent_clause, doc_section))

        else:
            lines, ch, cl_lines = page_text.splitlines(), cur_heading, []
            for line in lines:
                result = _parse_heading_line(line.strip())
                if result:
                    body = "\n".join(cl_lines).strip()
                    if body:
                        wins = _sliding_windows(body, page_num, ch, clause, parent_clause, doc_section)
                        raw.extend(wins if len(body) > cfg.CHUNK_SIZE
                                   else [(body, page_num, ch, "prose", clause, parent_clause, doc_section)])
                    ch, cur_heading, cl_lines = line.strip(), line.strip(), [line]
                elif line.strip():
                    cl_lines.append(line)
            body = "\n".join(cl_lines).strip()
            if body:
                wins = _sliding_windows(body, page_num, ch, clause, parent_clause, doc_section)
                raw.extend(wins if len(body) > cfg.CHUNK_SIZE
                           else [(body, page_num, ch, "prose", clause, parent_clause, doc_section)])

    doc.close()

    chunks: list[Chunk] = []
    for idx, item in enumerate(raw):
        text, page, heading, ctype = item[0], item[1], item[2], item[3]
        cl   = item[4] if len(item) > 4 else ""
        par  = item[5] if len(item) > 5 else ""
        sec  = item[6] if len(item) > 6 else ""

        text = text.strip()
        if not text: continue
        if len(text) < (15 if ctype in ("fm_matrix","data_field","mechanism_row","cause_row") else cfg.MIN_CHUNK_CHARS): continue

        chunks.append(Chunk(
            chunk_id        = f"chunk_{idx:06d}",
            text            = text,
            page_num        = page,
            section_heading = heading,
            chunk_index     = idx,
            chunk_type      = ctype,
            clause          = cl,
            parent_clause   = par,
            doc_section     = sec,
        ))

    table_c = sum(1 for c in chunks if c.chunk_type in ("table_row","fm_matrix","data_field"))
    prose_c = sum(1 for c in chunks if c.chunk_type == "prose")
    equip_map, code_to_cat = _extract_equipment_map(pdf_data)

    manifest = DocumentManifest(
        total_pages      = total_pages,
        table_pages      = table_pages,
        learned_codes    = learned_codes,
        table_headings   = table_headings,
        equipment_map    = equip_map,
        code_to_category = code_to_cat,
        code_name_map    = code_name_map,
        total_chunks     = len(chunks),
        table_chunks     = table_c,
        prose_chunks     = prose_c,
        doc_tree         = [{"clause": n.clause, "title": n.title,
                             "level": n.level, "page": n.page_num,
                             "parent": n.parent} for n in doc_tree],
    )

    logger.info(
        f"Done: {len(chunks)} chunks | "
        f"fm={sum(1 for c in chunks if c.chunk_type=='fm_matrix')} | "
        f"df={sum(1 for c in chunks if c.chunk_type=='data_field')} | "
        f"prose={prose_c} | "
        f"tree_nodes={len(doc_tree)}"
    )
    return chunks, manifest
