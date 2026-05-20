import re
import logging
from collections import Counter
from dataclasses import dataclass, field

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
    re.compile(r"^(?:Annex\s+[A-Z][.\d]*\s+|[\d]+[.\d]*\s{1,3})[A-Z]"),
    re.compile(r"^Table\s+[A-Z0-9.]+\s+[—–]"),
    re.compile(r"^Figure\s+[A-Z0-9.]+\s+[—–]"),
]
_STRUCTURAL_TOKENS = {
    "NOTE","ISO","IEC","API","THE","AND","FOR","NOT","REF",
    "SEE","ALL","CODE","TABLE","FIGURE",
}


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
    char_count:      int = field(init=False)

    def __post_init__(self):
        self.char_count = len(self.text)
        if not self.fm_code and self.chunk_type == "fm_matrix":
            self._parse_metadata()

    def _parse_metadata(self):
        m = re.search(r"FM Code: ([A-Z]{2,6})", self.text)
        if m:
            self.fm_code = m.group(1)
        m = re.search(r"Table ([A-Z])\.?(\d+)", self.text)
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
        return {k: getattr(self,k) for k in
                ["chunk_id","text","page_num","section_heading","chunk_index",
                 "chunk_type","fm_code","equipment_codes","table_id"]}


@dataclass
class DocumentManifest:
    total_pages: int; table_pages: set; learned_codes: set; table_headings: dict
    equipment_map: dict; code_to_category: dict; code_name_map: dict
    total_chunks: int; table_chunks: int; prose_chunks: int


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
    s = line.strip()
    return bool(s) and any(p.match(s) for p in _HEADING_PATTERNS)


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


def _sliding_windows(text, page, heading):
    out, start = [], 0
    while start < len(text):
        chunk = text[start:start+cfg.CHUNK_SIZE].strip()
        if chunk: out.append((chunk, page, heading, "prose"))
        if start+cfg.CHUNK_SIZE >= len(text): break
        start += cfg.CHUNK_SIZE - cfg.CHUNK_OVERLAP
    return out


def _classify_page(blocks) -> str:
    # FM matrix detection: structural signal only, no hardcoded strings
    # Any block at left margin (x<115) with 4+ uppercase codes = equipment header
    for b in blocks:
        if b["x0"] < 115:
            codes = re.findall(r"\b([A-Z]{2,5})\b", b["text"])
            real  = [c for c in codes if c not in _STRUCTURAL_TOKENS and len(c) >= 2]
            if len(real) >= 4:
                # Confirm FM code columns exist (blocks at x>150 starting with uppercase code)
                fm_cols = [bb for bb in blocks
                           if bb["x0"] > 150 and re.match(r"^[A-Z]{2,5}\s", bb["text"])]
                if len(fm_cols) >= 3:
                    return "fm_matrix"
    # Data field table: numeric table number + required markers (*) = structural signal
    has_numeric = any(re.match(r"^Table\s+\d+[^A-Z]", b["text"]) for b in blocks)
    has_req     = sum(1 for b in blocks if "(*)" in b["text"]) >= 2
    if has_numeric and has_req: return "data_field_table"
    if sum(1 for b in blocks if "....." in b["text"]) >= 3: return "toc"
    if sum(1 for b in blocks if re.match(r"^\d+\.\d+\s+\w",b["text"])) >= 3: return "definitions"
    has_tbl = any(re.match(r"^Table\s+[A-Z0-9.]+\s+[—–]",b["text"]) and b["y0"]<200 for b in blocks)
    if has_tbl:
        rows = [b for b in blocks if 60<=b["x0"]<=200 and len(b["text"])>8]
        xs   = [round(b["x0"]/5)*5 for b in rows]
        if xs and Counter(xs).most_common(1)[0][1] >= 3: return "spec_table"
    return "prose"


def _parse_fm_matrix(page, heading, code_name_map):
    blocks,words = _get_blocks(page), page.get_text("words")
    equip_codes, equip_y = [], {}
    for b in blocks:
        if b["x0"] < 115:
            codes = re.findall(r"\b([A-Z]{2,5})\b", b["text"])
            real  = [c for c in codes if c not in _STRUCTURAL_TOKENS]
            if len(real) < 4:
                continue
            # This is the equipment class header block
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
        chunks.append(f"{heading} | FM Code: {code} | Description: {desc} | Applies to: {app_str}")
    return chunks


def _parse_data_field_table(page, heading):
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
            chunks.append(f"{heading}{f' | Category: {cat}' if cat else ''} | Field: {clean} {req}")
    return chunks


def _extract_code_name_map(doc):
    # Extract equipment code→name from ANY page that shows code+name pairs
    # No hardcoded table reference — works for any document structure
    code_name = {}
    skip      = {"IEC","NEMA","IEEE","BS","UL","No","Yes","NA","Table","Annex"}
    # Pattern: "Full Equipment Name    XX" where XX is 2-5 uppercase chars
    # Pattern: "Full equipment name    XX   No/Yes/A.x" — the trailing context
    # confirms this is a data table row not a sentence reference
    pat1 = re.compile(r"([A-Z][a-z][a-z ,/\-]{3,40}?)\s+([A-Z]{2,5})\s+(?:No\b|A\.\d|Yes|\d+)", re.MULTILINE)
    for page in doc:
        text = page.get_text("text").replace("\xa0", " ")
        for pat in (pat1,):
            for m in pat.finditer(text):
                name = re.sub(r"\s+[a-z]$", "", m.group(1)).strip()
                code = m.group(2)
                if (code not in skip and len(name) >= 4 and len(code) >= 2
                        and code not in code_name and name[0].isupper()):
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


def extract_and_chunk(pdf_path: str) -> tuple[list[Chunk], DocumentManifest]:
    logger.info(f"Extracting: {pdf_path}")
    with open(pdf_path,"rb") as f: pdf_data = f.read()
    doc           = fitz.open(stream=pdf_data,filetype="pdf")
    code_name_map = _extract_code_name_map(doc)
    total_pages   = len(doc)

    raw:           list[tuple] = []
    learned_codes: set         = set()
    table_pages:   set         = set()
    table_headings:dict        = {}
    cur_heading                = "Document"
    cur_table_hdg              = ""

    for page_idx, page in enumerate(doc):
        page_num  = page_idx+1
        page_text = _clean(page.get_text("text"))
        blocks    = _get_blocks(page)

        for line in page_text.splitlines():
            ls = line.strip()
            if _is_heading(ls):
                cur_heading = ls
                if re.match(r"^Table\s+[A-Z0-9.]+\s+[—–]",ls):
                    cur_table_hdg = ls; table_headings[page_num] = ls

        pc = _classify_page(blocks)

        if pc == "fm_matrix":
            table_pages.add(page_num)
            for text in _parse_fm_matrix(page, cur_table_hdg, code_name_map):
                raw.append((text,page_num,cur_table_hdg,"fm_matrix"))
                m = re.search(r"FM Code: ([A-Z]{2,5})",text)
                if m: learned_codes.add(m.group(1))

        elif pc == "data_field_table":
            table_pages.add(page_num)
            for text in _parse_data_field_table(page, cur_table_hdg):
                raw.append((text,page_num,cur_table_hdg,"data_field"))

        elif pc == "toc":
            pass

        elif pc == "spec_table":
            table_pages.add(page_num)
            for b in sorted(blocks,key=lambda x:x["y0"]):
                text = b["text"]
                if any(n in text for n in ["ISO","©","--`"]): continue
                if re.match(r"^Table\s+",text) and "—" in text: continue
                if len(text)<15: continue
                if 60<=b["x0"]<=200:
                    raw.append((f"{cur_table_hdg+': ' if cur_table_hdg else ''}{text}",page_num,cur_table_hdg,"table_row"))

        elif pc == "definitions":
            for b in blocks:
                text = _norm(b["text"])
                if not text or len(text)<cfg.MIN_CHUNK_CHARS: continue
                if any(n in text for n in ["©","--`"]): continue
                raw.append((text,page_num,cur_heading,"prose"))

        else:
            lines,ch,cl = page_text.splitlines(),cur_heading,[]
            for line in lines:
                if _is_heading(line.strip()):
                    body = "\n".join(cl).strip()
                    if body:
                        raw.extend(_sliding_windows(body,page_num,ch) if len(body)>cfg.CHUNK_SIZE else [(body,page_num,ch,"prose")])
                    ch,cur_heading,cl = line.strip(),line.strip(),[line]
                elif line.strip():
                    cl.append(line)
            body = "\n".join(cl).strip()
            if body:
                raw.extend(_sliding_windows(body,page_num,ch) if len(body)>cfg.CHUNK_SIZE else [(body,page_num,ch,"prose")])

    doc.close()

    chunks: list[Chunk] = []
    for idx,(text,page,heading,ctype) in enumerate(raw):
        text = text.strip()
        if not text: continue
        if len(text)<(15 if ctype in ("fm_matrix","data_field") else cfg.MIN_CHUNK_CHARS): continue
        chunks.append(Chunk(chunk_id=f"chunk_{idx:06d}",text=text,page_num=page,
                            section_heading=heading,chunk_index=idx,chunk_type=ctype))

    table_c = sum(1 for c in chunks if c.chunk_type in ("table_row","fm_matrix","data_field"))
    prose_c = sum(1 for c in chunks if c.chunk_type=="prose")
    equip_map,code_to_cat = _extract_equipment_map(pdf_data)

    manifest = DocumentManifest(
        total_pages=total_pages, table_pages=table_pages, learned_codes=learned_codes,
        table_headings=table_headings, equipment_map=equip_map, code_to_category=code_to_cat,
        code_name_map=code_name_map, total_chunks=len(chunks), table_chunks=table_c, prose_chunks=prose_c,
    )
    logger.info(f"Done: {len(chunks)} chunks | fm={sum(1 for c in chunks if c.chunk_type=='fm_matrix')} | df={sum(1 for c in chunks if c.chunk_type=='data_field')} | prose={prose_c}")
    return chunks, manifest
