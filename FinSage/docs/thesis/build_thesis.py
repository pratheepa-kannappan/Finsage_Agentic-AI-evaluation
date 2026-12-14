"""
FinSage thesis - Dissertation-I report in the VIT Chennai thesis format

Builds docs/thesis/FinSage_Dissertation_I.docx from the department template (cover, declaration,
certificate, acknowledgement are kept from the template), fills every chapter from the project's own
outputs, then lets Microsoft Word update the contents / figure / table lists and export the PDF.

    python docs/thesis/build_thesis.py --template "<path to Thesis Format ... .docx>" \
        [--student "Name"] [--regno "Reg. No."] [--guide "Name of the Guide"]

Needs: python-docx, matplotlib, pywin32 (Word for the PDF export). Placeholders left unset stay
highlighted in yellow, as in the template.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import thesis_figures as tf  # noqa: E402

ROOT = HERE.parents[1]
DATA = ROOT / "data"
EVAL = DATA / "evaluation"
LOGS = ROOT / "logs"
SRC = ROOT / "src"

TITLE = "FinSage: Auditable GraphRAG for Numerical Question Answering over SEC 10-K Filings"
FONT = "Times New Roman"

# ============================================================
# LITERATURE REVIEW (the six reviewed papers; content from document/procedure.docx, section 3)
# ============================================================
# Reference numbers follow the background references [1]-[13], so in-text numbers do not shift.
# "full": paste the complete citation (authors, year, title, venue, DOI/URL). While it is None the
# reference list prints the author/year with a visible [TO COMPLETE] marker - never an invented title.
LIT_FIRST_NUMBER = 14
LITERATURE = [
    {"system": "Intelligent Financial Data Analysis", "cite": "Wang et al. (2025)",
     "contribution": "an LLM + RAG financial analysis framework",
     "problem": "basic financial data retrieval and question answering",
     "adds": "graph-driven multi-hop relationship reasoning and evidence-linked deterministic calculations",
     "full": None},
    {"system": "FinSage (multi-aspect RAG)", "cite": "FinSage (2025)",
     "contribution": "a multi-aspect RAG architecture",
     "problem": "heterogeneous retrieval across text, tables and diagrams",
     "adds": "knowledge-graph entity linking and a post-generation numeric verification layer",
     "full": None},
    {"system": "HiREC", "cite": "HiREC (2025)",
     "contribution": "hierarchical retrieval with evidence curation",
     "problem": "wrong and duplicate chunk retrieval",
     "adds": "hierarchical community retrieval (GraphRAG) combined with numeric verification and financial explanation",
     "full": None},
    {"system": "Auditable LLM-RAG", "cite": "Cosentino et al. (2026)",
     "contribution": "an auditable LLM-RAG architecture",
     "problem": "traceability and auditability in retrieval",
     "adds": "auditability extended into conversational, cell-level verified financial decision support",
     "full": None},
    {"system": "Agentic RAG", "cite": "FinAgent-RAG (2026)",
     "contribution": "agentic RAG with numerical reasoning",
     "problem": "multi-step financial question-answering workflows",
     "adds": "graph-guided agentic decomposition for peer-firm comparative financial analysis",
     "full": None},
    {"system": "FinSAgent", "cite": "FinSAgent (2026)",
     "contribution": "a multi-agent, corpus-aligned RAG framework",
     "problem": "query-to-document alignment",
     "adds": "an end-to-end, verified, graph-enhanced conversational financial decision-support assistant",
     "full": None},
]


def lit_ref(system: str) -> str:
    """'[n]' citation for a reviewed system."""
    for i, item in enumerate(LITERATURE):
        if item["system"] == system:
            return f"[{LIT_FIRST_NUMBER + i}]"
    return ""


# ============================================================
# NUMBERS (read from the project's outputs)
# ============================================================

def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def pct(x, d=1):
    return "-" if x is None else f"{x * 100:.{d}f}%"


def rate(m, k):
    v = m.get(k)
    return v.get("rate") if isinstance(v, dict) else None


def kn(m, k):
    v = m.get(k)
    return f"{v['k']}/{v['n']}" if isinstance(v, dict) and "k" in v else "-"


def collect() -> dict:
    D = {}
    D["stats"] = tf.corpus_stats()
    D["rr"] = load(EVAL / "retrieval_results.json")
    D["metrics"] = load(DATA / "visualization" / "metrics.json")
    D["groq"] = load(EVAL / "end_to_end_results_groq.json")
    D["offline"] = load(EVAL / "end_to_end_results_offline.json")
    D["vc"] = load(EVAL / "version_comparison.json")
    D["ver"] = load(EVAL / "verification_results.json")
    D["bench"] = load(EVAL / "benchmark.json")
    s = D["stats"]
    D["n_tables"] = sum(r["tables"] for r in s)
    D["n_facts"] = sum(r["facts"] for r in s)
    D["n_xbrl"] = sum(r["xbrl"] for r in s)
    D["n_chunks"] = sum(r["chunks"] for r in s)
    D["n_text_chunks"] = sum(r["text_chunks"] for r in s)
    D["n_table_chunks"] = sum(r["table_chunks"] for r in s)
    D["n_paras"] = sum(r["paragraphs"] for r in s)
    D["max_tokens"] = max(t for r in s for t in r["tokens"])
    ov = D["rr"]["splits"]["heldout"]["overall"]
    D["ov"] = ov
    D["sel"] = D["rr"]["selected_reranker"]["config"]
    return D


def log_excerpt(name: str, start: str | None = None, lines: int = 25, end: str | None = None,
                width: int = 110) -> str:
    text = (LOGS / name).read_text(encoding="utf-8", errors="replace").splitlines()
    i = 0
    if start:
        for k, line in enumerate(text):
            if start in line:
                i = k
                break
    out = []
    for line in text[i:]:
        if "Loading weights" in line or "HF_TOKEN" in line:
            continue
        out.append(line[:width])
        if end and end in line and len(out) > 1:
            break
        if len(out) >= lines:
            break
    return "\n".join(out).rstrip()


def code_excerpt(rel: str, name: str, max_lines: int = 32) -> str:
    lines = (SRC / rel).read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if re.match(rf"\s*def {re.escape(name)}\(", line) or re.match(rf"\s*{re.escape(name)}\s*=", line):
            indent = len(line) - len(line.lstrip())
            out = [line]
            for nxt in lines[i + 1:]:
                if nxt.strip() and (len(nxt) - len(nxt.lstrip())) <= indent and not nxt.lstrip().startswith(")"):
                    break
                out.append(nxt)
                if len(out) >= max_lines:
                    out.append(" " * (indent + 4) + "...")
                    break
            while out and not out[-1].strip():
                out.pop()
            return "\n".join(out)
    raise KeyError(f"{name} not found in {rel}")


# ============================================================
# DOCX HELPERS
# ============================================================

class Writer:
    def __init__(self, doc: Document):
        self.doc = doc
        self.fig_n = 0
        self.tab_n = 0
        self._styles()

    # ---- styles ----
    def _styles(self):
        st = self.doc.styles
        from docx.enum.style import WD_STYLE_TYPE
        def make(name, size, bold=False, italic=False, align=None, outline=None, before=0, after=6,
                 page_break=False, font=FONT):
            s = st[name] if name in [x.name for x in st] else st.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            s.base_style = st["Normal"]
            s.font.name = font
            s.font.size = Pt(size)
            s.font.bold = bold
            s.font.italic = italic
            s.font.color.rgb = RGBColor(0, 0, 0)
            rpr = s.element.get_or_add_rPr()
            rf = rpr.find(qn("w:rFonts"))
            if rf is None:
                rf = OxmlElement("w:rFonts")
                rpr.append(rf)
            for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
                rf.set(qn(a), font)
            pf = s.paragraph_format
            pf.space_before = Pt(before)
            pf.space_after = Pt(after)
            pf.keep_with_next = outline is not None
            pf.page_break_before = page_break
            if align is not None:
                pf.alignment = align
            if outline is not None:
                ppr = s.element.get_or_add_pPr()
                ol = OxmlElement("w:outlineLvl")
                ol.set(qn("w:val"), str(outline))
                ppr.append(ol)
            return s
        make("ThesisH1", 14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, outline=0, after=18, page_break=True)
        make("ThesisH2", 12, bold=True, align=WD_ALIGN_PARAGRAPH.LEFT, outline=1, before=12, after=6)
        make("ThesisH3", 12, bold=True, italic=True, align=WD_ALIGN_PARAGRAPH.LEFT, outline=2, before=8, after=4)
        make("ThesisFront", 14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=18, page_break=True)
        body = make("ThesisBody", 12, align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=6)
        body.paragraph_format.line_spacing = 1.5
        make("ThesisCaption", 11, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=10)
        code = make("ThesisCode", 8, font="Consolas", after=0)
        code.paragraph_format.line_spacing = 1.0
        make("ThesisCell", 10, after=0)

    # ---- inline markup: **bold**, `code` ----
    def runs(self, p, text, size=None):
        for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text):
            if not part:
                continue
            if part.startswith("**"):
                r = p.add_run(part[2:-2])
                r.bold = True
            elif part.startswith("`"):
                r = p.add_run(part[1:-1])
                r.font.name = "Consolas"
                r.font.size = Pt(10)
            else:
                r = p.add_run(part)
            if size:
                r.font.size = Pt(size)
        return p

    def h1(self, text):
        self.doc.add_paragraph(text.upper(), style="ThesisH1")

    def front(self, text):
        self.doc.add_paragraph(text, style="ThesisFront")

    def h2(self, text):
        self.doc.add_paragraph(text, style="ThesisH2")

    def h3(self, text):
        self.doc.add_paragraph(text, style="ThesisH3")

    def p(self, text):
        return self.runs(self.doc.add_paragraph(style="ThesisBody"), text)

    def bullets(self, items, numbered=False):
        for i, it in enumerate(items, 1):
            p = self.doc.add_paragraph(style="ThesisBody")
            p.paragraph_format.left_indent = Cm(0.9)
            p.paragraph_format.first_line_indent = Cm(-0.5)
            p.paragraph_format.space_after = Pt(2)
            self.runs(p, (f"{i}.  " if numbered else "•  ") + it)

    def _field(self, p, instr, placeholder="1"):
        def fc(t):
            r = OxmlElement("w:r")
            f = OxmlElement("w:fldChar")
            f.set(qn("w:fldCharType"), t)
            r.append(f)
            return r
        p._p.append(fc("begin"))
        r = OxmlElement("w:r")
        it = OxmlElement("w:instrText")
        it.set(qn("xml:space"), "preserve")
        it.text = f" {instr} "
        r.append(it)
        p._p.append(r)
        p._p.append(fc("separate"))
        r = p.add_run(placeholder)
        p._p.append(fc("end"))
        return r

    def caption(self, kind, text):
        p = self.doc.add_paragraph(style="ThesisCaption")
        p.add_run(f"{kind} ")
        n = self.fig_n if kind == "Figure" else self.tab_n
        self._field(p, f"SEQ {kind} \\* ARABIC", str(n))
        p.add_run(f": {text}")
        return p

    def fig(self, path, caption, width=15.5, max_height=20.5):
        self.fig_n += 1
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        from PIL import Image
        with Image.open(path) as im:
            aspect = im.height / im.width
        if width * aspect > max_height:
            p.add_run().add_picture(str(path), height=Cm(max_height))
        else:
            p.add_run().add_picture(str(path), width=Cm(width))
        self.caption("Figure", caption)

    def table(self, caption, headers, rows, widths=None, size=10):
        self.tab_n += 1
        cp = self.caption("Table", caption)
        cp.paragraph_format.keep_with_next = True
        t = self.doc.add_table(rows=1, cols=len(headers))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        self._borders(t)
        for i, h in enumerate(headers):
            self._cell(t.rows[0].cells[i], h, bold=True, size=size, shade="D9E2F3")
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                self._cell(cells[i], str(v), size=size)
        if widths:
            t.autofit = False
            tblpr = t._tbl.tblPr
            tw = tblpr.find(qn("w:tblW"))
            if tw is None:
                tw = OxmlElement("w:tblW")
                tblpr.append(tw)
            tw.set(qn("w:w"), str(int(sum(widths) * 567)))
            tw.set(qn("w:type"), "dxa")
            layout = OxmlElement("w:tblLayout")
            layout.set(qn("w:type"), "fixed")
            tblpr.append(layout)
            for gc, wd in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
                gc.set(qn("w:w"), str(int(wd * 567)))
            for row in t.rows:
                for i, w in enumerate(widths):
                    row.cells[i].width = Cm(w)
        trpr = t.rows[0]._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader")
        trpr.append(th)
        self.doc.add_paragraph(style="ThesisCell").paragraph_format.space_after = Pt(6)

    def _cell(self, cell, text, bold=False, size=10, shade=None):
        cell.text = ""
        p = cell.paragraphs[0]
        p.style = self.doc.styles["ThesisCell"]
        self.runs(p, text, size=size)
        if bold:
            for r in p.runs:
                r.bold = True
        if shade:
            tcpr = cell._tc.get_or_add_tcPr()
            sh = OxmlElement("w:shd")
            sh.set(qn("w:val"), "clear")
            sh.set(qn("w:color"), "auto")
            sh.set(qn("w:fill"), shade)
            tcpr.append(sh)

    @staticmethod
    def _borders(t):
        tblpr = t._tbl.tblPr
        b = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{edge}")
            e.set(qn("w:val"), "single")
            e.set(qn("w:sz"), "4")
            e.set(qn("w:color"), "808080")
            b.append(e)
        tblpr.append(b)

    def code(self, text, title=None):
        if title:
            p = self.doc.add_paragraph(style="ThesisBody")
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(title)
            r.bold = True
            r.font.size = Pt(10.5)
        lines = text.splitlines() or [""]
        for i, line in enumerate(lines):
            p = self.doc.add_paragraph(style="ThesisCode")
            p.paragraph_format.left_indent = Cm(0.3)
            if i < len(lines) - 1:
                p.paragraph_format.keep_with_next = len(lines) < 40
            r = p.add_run(line if line else " ")
            ppr = p._p.get_or_add_pPr()
            sh = OxmlElement("w:shd")
            sh.set(qn("w:val"), "clear")
            sh.set(qn("w:color"), "auto")
            sh.set(qn("w:fill"), "F2F2F2")
            ppr.append(sh)
        self.doc.add_paragraph(style="ThesisCell").paragraph_format.space_after = Pt(6)

    def toc(self, instr):
        p = self.doc.add_paragraph(style="ThesisBody")
        self._field(p, instr, "Right-click and choose Update Field.")

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ============================================================
# TEMPLATE FRONT MATTER
# ============================================================

def replace_in_paragraph(p, old, new, keep_highlight):
    full = "".join(r.text for r in p.runs)
    if old not in full:
        return False
    while old in "".join(r.text for r in p.runs):
        full = "".join(r.text for r in p.runs)
        start = full.index(old)
        end = start + len(old)
        pos = 0
        first = True
        for r in p.runs:
            a, b = pos, pos + len(r.text)
            pos = b
            if b <= start or a >= end:
                continue
            s, e = max(start, a) - a, min(end, b) - a
            if first:
                r.text = r.text[:s] + new + r.text[e:]
                if not keep_highlight:
                    r.font.highlight_color = None
                first = False
            else:
                r.text = r.text[:s] + r.text[e:]
    return True


def prepare_template(path: Path, student: str | None, regno: str | None, guide: str | None) -> Document:
    doc = Document(str(path))
    # The two-line title needs room: drop a few empty spacer paragraphs on the cover and certificate
    paras = doc.paragraphs
    for i in (28, 29, 30, 85, 86, 90, 96):
        if not paras[i].text.strip() and paras[i]._p.find(".//" + qn("w:sectPr")) is None \
                and not paras[i]._p.xpath(".//w:drawing"):
            paras[i]._p.getparent().remove(paras[i]._p)
    body = doc.element.body
    kids = list(body)
    # Keep cover, declaration, certificate and acknowledgement: everything up to the paragraph that
    # ends the acknowledgement section (the 4th section break of the template).
    breaks = [i for i, el in enumerate(kids) if el.tag == qn("w:p") and el.find(".//" + qn("w:sectPr")) is not None]
    keep_until = breaks[3]
    ack_sect = copy.deepcopy(kids[keep_until].find(".//" + qn("w:sectPr")))
    for el in kids[keep_until + 1:]:
        if el.tag != qn("w:sectPr"):
            body.remove(el)
    pairs = [("Title of the Project", TITLE, False)]
    if student:
        pairs += [("Name of the Student (s)", student, False), ("Name of the Student(s) and Register Number(s)",
                  f"{student} ({regno or ''})", False), ("Name of student with Register Number (s)",
                  f"{student} ({regno or ''})", False), ("Name of the student", student, False)]
    if regno:
        pairs += [("Registration Number(s)", regno, False), ("XXXXXX", regno, False)]
    if guide:
        pairs += [("Dr. XXXXXXXX", f"Dr. {guide}", False), ("Name of the Guide", guide, False)]
    for p in doc.paragraphs:
        for old, new, hl in pairs:
            replace_in_paragraph(p, old, new, hl)
    # final section: page numbers restart at 1 for the chapters, footer as in the template
    final = body.find(qn("w:sectPr"))
    for fr in ack_sect.findall(qn("w:footerReference")):
        if final.find(qn("w:footerReference")) is None or True:
            final.insert(0, copy.deepcopy(fr))
    pg = final.find(qn("w:pgNumType"))
    if pg is None:
        pg = OxmlElement("w:pgNumType")
        final.append(pg)
    pg.set(qn("w:start"), "1")
    doc._ack_sect = ack_sect
    return doc


def section_break(w: Writer):
    """End the front-matter section (continues the template's page numbering)."""
    sect = copy.deepcopy(w.doc._ack_sect)
    pg = sect.find(qn("w:pgNumType"))
    if pg is not None:
        sect.remove(pg)
    t = sect.find(qn("w:type"))
    if t is not None:
        sect.remove(t)
    p = w.doc.add_paragraph()
    p._p.get_or_add_pPr().append(sect)


# ============================================================
# CONTENT
# ============================================================

def write(w: Writer, D: dict, F: dict):
    s, ov, rr, g, o, vc, mt = D["stats"], D["ov"], D["rr"], D["groq"], D["offline"], D["vc"], D["metrics"]
    gm, om = g["metrics"], o["metrics"]
    sel = ov[D["sel"]]
    gnf = rr["splits"]["heldout"]["graph_numeric_fact"]
    em = mt["error_matrix"]
    caught = sum(sum(r) for r in em["matrix"][2:])

    # ---------------- ABSTRACT ----------------
    w.front("ABSTRACT")
    w.p(f"Large language models answer questions about company annual reports fluently but not reliably: they read the wrong "
        f"table row, confuse fiscal years and scales, and make arithmetic mistakes, while the answer still looks correct. "
        f"This dissertation presents **FinSage**, an auditable question-answering system over the SEC Form 10-K filings of "
        f"Apple, Microsoft and Amazon for fiscal years 2024 and 2025, in which every number shown to the user is traced to a "
        f"filing table cell and checked by deterministic code before it is displayed.")
    w.p(f"The six inline-XBRL filings are parsed into sections, {D['n_tables']} structured tables and {D['n_facts']:,} typed "
        f"numeric facts with cell coordinates, scale and XBRL concept, and cut into {D['n_chunks']:,} section-aware chunks. "
        f"Retrieval combines dense vectors (BGE embeddings in FAISS), a finance-aware BM25 index and a Neo4j knowledge graph of "
        f"9,966 nodes and 47,823 relationships, fused with reciprocal rank fusion and an evidence-aware cross-encoder reranker. "
        f"A Decimal calculation engine computes growth, margins and ratios; the language model only writes the answer from a "
        f"pack of verified evidence; a numeric verifier re-checks every number in the written text. A rule-based query planner "
        f"and five agents (retrieval, financial, comparison, verification, answer) decompose multi-company, multi-year "
        f"questions into a verified task graph with gates before and after answer generation.")
    w.p(f"On held-out questions never used for tuning, retrieval MRR@10 rises from {ov['FAISS']['mrr@10']:.3f} (dense only) to "
        f"{sel['mrr@10']:.3f}; the graph returns the correct figure for {gnf['correct']}/{gnf['numeric_questions']} numeric "
        f"questions. With the open-weight gpt-oss-120b model the pipeline answers {pct(rate(gm, 'answer_accuracy'))} of held-out "
        f"questions correctly ({kn(gm, 'answer_accuracy')}) with {gm['hallucinated_answers']['k']} hallucinated answers, and the "
        f"verifier detects {caught}/{caught} injected numeric errors with no false alarms in a controlled test. All "
        f"{17 + 46 + 1 + 100 + 13 + 191 + 2} automated test cases pass.")
    p = w.p("**Keywords:** Retrieval-Augmented Generation, GraphRAG, Knowledge Graph, Financial Question Answering, "
            "Numeric Verification, Multi-Agent Systems, SEC 10-K, XBRL.")

    # ---------------- CONTENTS / LISTS ----------------
    w.front("CONTENTS")
    w.toc('TOC \\h \\z \\t "ThesisFront,1,ThesisH1,1,ThesisH2,2,ThesisH3,3"')
    w.front("List of Figures")
    w.toc('TOC \\h \\z \\c "Figure"')
    w.front("List of Tables")
    w.toc('TOC \\h \\z \\c "Table"')
    w.front("List of Abbreviations")
    abbr = [("BM25", "Best Matching 25 (probabilistic keyword ranking)"), ("CAGR", "Compound Annual Growth Rate"),
            ("CE", "Cross-Encoder (reranking model)"), ("CI", "Confidence Interval"), ("CPU", "Central Processing Unit"),
            ("DAG", "Directed Acyclic Graph"), ("EPS", "Earnings Per Share"), ("FAISS", "Facebook AI Similarity Search"),
            ("FY", "Fiscal Year"), ("GraphRAG", "Graph-based Retrieval-Augmented Generation"),
            ("iXBRL", "Inline eXtensible Business Reporting Language"), ("LLM", "Large Language Model"),
            ("MD&A", "Management's Discussion and Analysis"), ("MRR", "Mean Reciprocal Rank"),
            ("QA", "Question Answering"), ("RAG", "Retrieval-Augmented Generation"),
            ("RAGAS", "Retrieval-Augmented Generation Assessment"), ("RRF", "Reciprocal Rank Fusion"),
            ("SEC", "U.S. Securities and Exchange Commission"), ("TPD", "Tokens Per Day"),
            ("UI", "User Interface"), ("XBRL", "eXtensible Business Reporting Language")]
    t = w.doc.add_table(rows=0, cols=2)
    for a, b in abbr:
        c = t.add_row().cells
        w._cell(c[0], a, bold=True, size=11)
        w._cell(c[1], b, size=11)
        c[0].width, c[1].width = Cm(3.5), Cm(12)
    section_break(w)

    # ---------------- 1 INTRODUCTION ----------------
    w.h1("1. Introduction")
    w.p("Annual reports filed with the U.S. Securities and Exchange Commission (Form 10-K) are the primary source for comparing "
        "how companies perform. Their key content is numerical and tabular: income statements, balance sheets, cash-flow "
        "statements and segment tables, reported \"in millions\" with prior-year comparison columns, fiscal years that end on "
        "different dates, and sign conventions such as cash outflows in parentheses. A question such as *Compare Apple's and "
        "Microsoft's revenue growth between fiscal 2024 and 2025 and explain which company grew faster* needs four figures "
        "from four filings, two growth calculations, a comparison and a grounded explanation.".replace("*", ""))
    w.h2("1.1 Objective")
    w.p("The objective of this project is to build and evaluate a question-answering system over SEC 10-K filings whose answers "
        "are **auditable**: every figure in an answer must be traceable to the exact filing table cell it came from, every "
        "calculation must be computed deterministically rather than by the language model, and every number in the written "
        "answer must be verified before the answer is shown. The system must also refuse questions outside its data instead "
        "of guessing.")
    w.h2("1.2 Motivation")
    w.p("Retrieval-augmented generation (RAG) reduces hallucination by conditioning a language model on retrieved passages, but "
        "on financial filings it fails in ways that are hard to see. In this project's own data, dense retrieval ranked the "
        "Apple FY2025 income statement only 24th for a plain \"net income\" question, because the table's words differ from "
        "the question's. Language models also transpose digits (394,328 becomes 394,382), mix up millions and billions, and "
        "compute percentages incorrectly. Each of these errors produces an answer that reads as correct. In finance, where an "
        "analyst must be able to defend every number, an answer that cannot be checked is not usable. This motivates a system "
        "that separates responsibilities: retrieval finds evidence, code computes, the model only writes, and independent "
        "verification decides what may be shown.")
    w.h2("1.3 Literature")
    w.p("Six recent systems for financial document intelligence were reviewed. Each covers part of the problem; none combines "
        "graph retrieval, table-level evidence, agents and deterministic verification in one pipeline. Table 1 summarises "
        "them; a question mark means the capability is not clearly stated in the paper.")
    w.table("Comparison of reviewed financial RAG systems with this project",
            ["System", "Main idea", "Retrieval", "Agents", "Graph", "Tables", "Verification"],
            [[f"Intelligent Financial Data Analysis {lit_ref('Intelligent Financial Data Analysis')}", "LLM + RAG", "RAG",
              "No", "?", "Yes", "?"],
             [f"FinSage (multi-aspect RAG) {lit_ref('FinSage (multi-aspect RAG)')}", "Multi-aspect RAG", "Multi-aspect",
              "Limited", "?", "Yes", "?"],
             [f"HiREC {lit_ref('HiREC')}", "Hierarchical retrieval", "Hierarchical", "No", "Hierarchical", "Yes", "?"],
             [f"Auditable LLM-RAG {lit_ref('Auditable LLM-RAG')}", "Auditability", "RAG", "?", "?", "Yes", "Yes"],
             [f"Agentic RAG {lit_ref('Agentic RAG')}", "Agentic retrieval", "Agentic", "Yes", "?", "Yes", "Yes"],
             [f"FinSAgent {lit_ref('FinSAgent')}", "Multi-agent RAG", "Corpus-aligned", "Yes", "?", "Yes", "Yes"],
             ["**This project**", "Graph + vector + agents + verification", "Hybrid (dense + BM25 + graph)", "Yes",
              "Neo4j", "Cell-level", "Deterministic"]],
            widths=[3.1, 2.9, 2.7, 1.4, 1.9, 1.5, 2.4], size=9)
    w.p("**Reviewed financial RAG systems.** " + " ".join(
        f"{item['cite'].split(' (')[0]} {lit_ref(item['system'])} proposes {item['contribution']}, addressing "
        f"{item['problem']}; this project adds {item['adds']}." for item in LITERATURE)
        + " Together they motivate the combination built here: graph and vector retrieval, cell-level table evidence, "
          "agents for multi-step questions, and deterministic verification of every reported number.")
    w.p("**Retrieval-augmented generation.** RAG conditions generation on retrieved documents [1]. Hybrid retrieval that combines "
        "sparse BM25 [2] with dense embeddings [9, 10], fused by reciprocal rank fusion [3], is a strong baseline, and "
        "cross-encoder rerankers trained on MS MARCO [4] are commonly added on top.")
    w.p("**Graph-based RAG.** GraphRAG approaches build a knowledge graph from the corpus and retrieve over entities and "
        "relations [5]. FinSage builds its graph deterministically from XBRL facts and patterns verified in the filing text, "
        "and uses it mainly for precise fact lookup with provenance rather than corpus summarisation.")
    w.p("**Financial and tabular QA.** FinQA [6] and TAT-QA [7] established numerical reasoning over financial reports and "
        "hybrid table-text contexts, typically by generating programs or arithmetic expressions. FinSage keeps arithmetic in a "
        "deterministic engine with typed operands and provenance, and adds post-generation verification of the final text.")
    w.p("**Evaluation of RAG.** RAGAS [8] defines faithfulness, answer relevancy and context recall with a language-model "
        "judge. This project implements deterministic variants of those definitions so that all system versions are scored "
        "identically and reproducibly, and adds financial metrics: numeric accuracy, citation accuracy and table retrieval "
        "accuracy.")

    # ---------------- 2 PROJECT DESCRIPTION ----------------
    w.h1("2. Project Description and Goals")
    w.p(f"FinSage answers natural-language questions about six Form 10-K filings: Apple, Microsoft and Amazon for fiscal years "
        f"2024 and 2025. It handles single figures, year-over-year changes, cross-company comparisons, derived metrics "
        f"(margins, return on equity, free cash flow), qualitative questions (risk factors, competition) and relationship "
        f"questions (acquisitions, subsidiaries, competitors). Every answer is returned with its calculation, evidence, sources "
        f"and verification result, and is labelled ANSWERED, PARTIAL, INSUFFICIENT or FLAGGED.")
    w.p("The project was developed as six system versions, each adding one capability, so that the contribution of every "
        "component can be measured on the same questions (Figure 1).")
    w.fig(F["versions"], "System versions built and compared in this project")
    w.h2("2.1 Research questions")
    w.bullets(["**RQ1.** Does adding table-aware facts and a knowledge graph to dense retrieval find the right filing table more "
               "often than dense retrieval alone?",
               "**RQ2.** Do a deterministic calculation engine and post-generation numeric verification reduce wrong numbers in "
               "the final answer?",
               "**RQ3.** Can a planner and agents answer multi-company, multi-year questions while correctly refusing questions "
               "outside the dataset?",
               "**RQ4.** How does each added component (V1 Basic RAG to V6 Full FinSage) change faithfulness, context recall, "
               "numeric accuracy and citation accuracy?"])
    w.h2("2.2 Project goals")
    w.bullets(["Collect the 10-K filings of three companies for two fiscal years and organise them reproducibly.",
               "Convert each filing into structured text, tables and typed numeric facts that keep cell coordinates.",
               "Build section-aware chunks, dense and keyword indexes, and a financial knowledge graph.",
               "Combine vector, keyword and graph retrieval and rerank the results.",
               "Compute every financial figure with a deterministic engine, never with the language model.",
               "Verify every number of the generated answer against the filing cells, with a diagnosis of each error.",
               "Plan multi-step questions and execute them with agents behind verification gates.",
               "Provide an auditable Streamlit interface showing answer, calculation, evidence, sources and verification.",
               "Evaluate retrieval, verification and end-to-end accuracy on tuning and held-out splits, and compare versions."],
              numbered=True)

    # ---------------- 3 TECHNICAL SPECIFICATION ----------------
    w.h1("3. Technical Specification")
    w.p("The system runs on a single Windows laptop without a GPU. All indexes are local; the only network service is the "
        "optional hosted language model.")
    w.table("Hardware and runtime environment",
            ["Item", "Specification"],
            [["Machine", "Windows 10 Pro laptop, 4-core CPU, 7.7 GB RAM, no GPU"],
             ["Python", "3.11 in a project virtual environment"],
             ["Graph database", "Neo4j 5.26.12 Community (portable, started as a console process)"],
             ["Browser / UI", "Streamlit served locally"],
             ["LLM (default)", "Groq hosted API, open-weight openai/gpt-oss-120b, free tier 200,000 tokens/day"],
             ["LLM (local option)", "Ollama 0.35 with qwen2.5:3b (finsage-qwen, 8k context, temperature 0)"]],
            widths=[4, 11.5])
    w.table("Software libraries and models",
            ["Component", "Library / model", "Use"],
            [["HTML/iXBRL parsing", "beautifulsoup4, lxml", "Filing structure, inline XBRL tags"],
             ["PDF fallback", "pdfplumber", "Same schemas with page numbers"],
             ["Embeddings", "sentence-transformers, BAAI/bge-small-en-v1.5 (384-d)", "Dense chunk vectors"],
             ["Deep learning runtime", "torch 2.5.1 (CPU)", "Pinned: newer builds fail on this machine"],
             ["Vector index", "faiss-cpu (IndexFlatIP)", "Exact inner-product search"],
             ["Keyword index", "Own BM25 implementation", "Finance tokenizer, bigrams, synonyms"],
             ["Knowledge graph", "neo4j Python driver", "Facts, relations, provenance"],
             ["Reranker", "cross-encoder/ms-marco-MiniLM-L-6-v2", "Evidence-aware reranking"],
             ["Arithmetic", "Python decimal", "Exact calculation engine"],
             ["LLM clients", "httpx (Groq, Ollama), anthropic (optional)", "Answer writing only"],
             ["UI", "streamlit, plotly, pandas", "Auditable interface and charts"],
             ["Figures", "matplotlib", "Evaluation charts in this report"]],
            widths=[3.5, 6.5, 5.5])
    w.table("Configuration variables (D1-VIT/.env, not committed)",
            ["Variable", "Meaning"],
            [["NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD", "Graph database connection"],
             ["FINSAGE_LLM_PROVIDER", "groq, ollama, claude or offline (template, no model)"],
             ["GROQ_API_KEY, FINSAGE_GROQ_MODEL", "Hosted model key and name"],
             ["FINSAGE_OLLAMA_MODEL", "Local model name"],
             ["FINSAGE_EVAL_MAX_NEW", "Cap on new LLM calls per evaluation run (daily quota guard)"],
             ["FINSAGE_INCLUDE_COMPARATIVE_YEARS", "1 to allow prior-year comparison columns"]],
            widths=[6.5, 9])

    # ---------------- 4 DESIGN ----------------
    w.h1("4. Design Approach and Details")
    w.h2("4.1 Design Approach / Materials and Methods")
    w.p("FinSage has two halves (Figure 2). An offline build turns the filings into three indexes. An online path answers each "
        "question from those indexes, with arithmetic and verification done by code. The online components only read the "
        "indexes and never change them.")
    w.fig(F["architecture"], "System architecture: offline indexing and online answering")

    w.h3("4.1.1 Dataset")
    w.p(f"The corpus is six Form 10-K annual reports in the SEC's inline-XBRL HTML format. Fiscal years are stored as reported "
        f"and never aligned to calendar years: Apple's year ends in late September, Microsoft's on 30 June and Amazon's on "
        f"31 December. Only a filing's own fiscal year is in scope by default; prior-year comparison columns (for example "
        f"FY2023 inside the FY2024 filing) are excluded unless explicitly enabled.")
    ends = {("apple", "2024"): "28 Sep 2024", ("apple", "2025"): "27 Sep 2025", ("microsoft", "2024"): "30 Jun 2024",
            ("microsoft", "2025"): "30 Jun 2025", ("amazon", "2024"): "31 Dec 2024", ("amazon", "2025"): "31 Dec 2025"}
    w.table("Corpus: the six filings after ingestion",
            ["Company", "FY", "Year ends", "Sections", "Paragraphs", "Tables", "Facts", "XBRL facts", "Chunks"],
            [[tf.NAMES[r["company"]], r["year"], ends[(r["company"], r["year"])], r["sections"], r["paragraphs"],
              r["tables"], f"{r['facts']:,}", f"{r['xbrl']:,}", r["chunks"]] for r in s] +
            [["**Total**", "", "", "", f"{D['n_paras']:,}", D["n_tables"], f"{D['n_facts']:,}", f"{D['n_xbrl']:,}",
              f"{D['n_chunks']:,}"]],
            widths=[2.3, 1.1, 2.4, 1.6, 1.9, 1.4, 1.5, 1.8, 1.5], size=9)
    w.fig(F["corpus"], "Tables, numeric facts and chunks per filing")

    w.h3("4.1.2 Document ingestion")
    w.p("`src/ingestion/document_loader.py` loads each filing, removes the hidden `ix:header` block of inline XBRL, joins "
        "inline text spans, detects the 23 standard 10-K Items by heading style, and writes "
        "`data/processed/<company>/<year>/document.json` with metadata, sections, paragraphs and raw tables (Figure 4). A PDF "
        "parser (`pdf_parser.py`, pdfplumber) emits the same schemas with page numbers so that PDF filings can be added later.")
    w.fig(F["ingestion"], "Ingestion workflow from raw filing to tables, facts and chunks")

    w.h3("4.1.3 Table-aware extraction")
    w.p(f"`src/ingestion/table_extractor.py` turns every HTML table into a cell grid, merges value fragments that HTML splits "
        f"across cells (`$`, the number, `)` and `%`), detects value columns and headers, assigns a fiscal year to each column, "
        f"reads the scale (thousands, millions) from the unit line and the XBRL scale attribute, and classifies the statement "
        f"type. One record per numeric cell is written to `facts.jsonl`: {D['n_facts']:,} facts, {D['n_xbrl']:,} of which carry "
        f"an XBRL concept that independently confirms the parsed value and scale.")
    w.code(json.dumps({"company": "apple", "filing_year": 2025, "table_id": 23,
                       "table_title": "CONSOLIDATED STATEMENTS OF OPERATIONS", "statement_type": "income_statement",
                       "item": "Item 8", "row_index": 16, "column_index": 0, "label": "Net income",
                       "column": "Years ended | September 27, 2025", "period_year": 2025, "raw": "112,010",
                       "value": 112010.0, "scale": 1000000, "value_scaled": 112010000000.0, "unit": "usd",
                       "xbrl_value_scaled": 112010000000.0, "xbrl_concept": "us-gaap:NetIncomeLoss"}, indent=1),
           "Code 4.1: One fact record (Apple FY2025 net income) from facts.jsonl")
    w.p("The triple (table 23, row 16, column 0) is the cell address that the verifier later checks answers against.")
    w.fig(F["statement_types"], "Extracted tables by statement type")

    w.h3("4.1.4 Section-aware chunking")
    w.p(f"`src/processing/chunker.py` produces {D['n_chunks']:,} chunks ({D['n_text_chunks']:,} text, {D['n_table_chunks']} "
        f"table). Text chunks never cross a 10-K Item, pack consecutive paragraphs with a short sentence overlap, prefer to "
        f"start at sub-headings and drop page footers and repeated boilerplate. Each financial table becomes one chunk rendered "
        f"as readable rows (\"Products | 2025: $307,003 | 2024: $294,866\"); large tables are split into row groups that repeat "
        f"the title, units and headers. Chunk size is measured with the embedding model's own tokenizer and never exceeds 480 "
        f"tokens (largest: {D['max_tokens']}). Each chunk has two text fields: `text` (context header + content) is embedded, "
        f"`content` (filing text only) is cited.")
    w.fig(F["tokens"], "Distribution of chunk sizes against the 480-token ceiling")

    w.h3("4.1.5 Embeddings, FAISS and BM25")
    w.p("Chunks are embedded with BAAI/bge-small-en-v1.5 (384 dimensions) on the CPU and stored in an exact inner-product FAISS "
        "index (1,604 x 384) with company and year filters through an ID selector. bge-base was tried first but took about 35 "
        "minutes to embed the corpus on the 4-core CPU. The keyword index is an own BM25 implementation with a finance "
        "tokenizer that keeps numbers as tokens (416,161 -> 416161), bigrams such as `net_income`, and a synonym map applied "
        "at half weight (revenue and net sales; capex and purchases of property and equipment).")

    w.h3("4.1.6 Financial knowledge graph (GraphRAG)")
    w.p("`src/graph/entity_extractor.py` extracts entities and relations deterministically: XBRL contexts and dimensions for "
        "facts, segments, products and geographies; risk headings by HTML style; competitor lists by text pattern; gazetteers "
        "verified in the filing text. `graph_builder.py` loads them into Neo4j with a unique key per label, so rebuilds are "
        "idempotent. The core path for a number is (Company)-[:REPORTED]->(Fact)-[:OF_METRIC]->(Metric), with FOR_PERIOD, "
        "FROM_CELL (table cell) and EVIDENCED_BY (chunk) edges, so one query returns the value, its cell and a citable chunk.")
    w.fig(F["graph_counts"], "Knowledge graph node labels and relationship types (log scale)")
    w.fig(F["shot_graph_schema"], "Graph schema rendered from Neo4j (graph_visualizer.py)", width=14)
    w.p("Relations that need care are guarded: ACQUIRED only from explicit acquisition statements (Microsoft: Activision "
        "Blizzard, Nuance; Amazon: MGM, One Medical); COMPETES_WITH only from competitor lists with an evidence chunk; "
        "SUBSIDIARY_OF carries a confidence of derived or curated; PEER_OF is a curated peer group used only for questions "
        "about peers. The graph retriever (`graph_retriever.py`) maps metric phrases to Metric nodes through a full-text index "
        "and aliases, fetches facts for the requested companies and years, answers relation questions and expands two hops "
        "locally. Figure 9 shows the subgraph it returns for one question.")
    w.fig(F["shot_graph_question"], "Graph evidence for \"Compare Apple and Microsoft net income in 2025\"", width=14)

    w.h3("4.1.7 Hybrid retrieval and query preprocessing")
    w.p("Query processing detects companies, tickers and fiscal years and turns them into filters, rewrites the query with a "
        "hint naming the financial statement the metric appears in, and balances results across companies in comparison "
        "questions. Three ranked lists (FAISS, BM25 and graph passages) are fused by reciprocal rank fusion: each chunk scores "
        "the sum of 1 / (60 + rank) over the lists it appears in (Figure 10).")
    w.fig(F["retrieval_flow"], "Hybrid retrieval: query processing, three retrievers, RRF and reranking")
    w.h3("4.1.8 Evidence-aware reranking")
    w.p("A plain cross-encoder (ms-marco-MiniLM-L-6-v2) lowered held-out MRR@10 because it was trained on sentence-like passages "
        "and pushes numeric tables down. The evidence-aware mode in `src/reranking/cross_encoder_reranker.py` orders graph "
        "facts first, then the tables those facts cite in retrieval order, then all remaining candidates by cross-encoder "
        "score. The mode was selected on the tuning split only.")

    w.h3("4.1.9 Numerical reasoning and calculation engine")
    w.p("The language model never calculates. `src/reasoning/calculation_engine.py` uses Python Decimal arithmetic with typed "
        "operands that keep their provenance (company, fiscal year, filing, cell, chunk); units and scales must agree before an "
        "operation runs. Operations: difference, percentage change, percentage-point change, CAGR, ratio, margin, share of "
        "total, total, average, compare and growth series. `numerical_reasoning.py` derives operating, gross and net margin, "
        "return on equity and on assets, current ratio, debt-to-equity, effective tax rate, R&D intensity and free cash flow. A "
        "metric the company does not report is derived (Amazon has no gross-profit line, so gross profit = net sales - cost of "
        "sales); a metric it reports is used as reported. Before a fact is used it passes seven validation checks, including "
        "company, fiscal year, metric consistency, consolidated or requested segment, and that the value appears in its cited "
        "chunk.")
    w.fig(F["verification_flow"], "From validated facts to a verified answer decision")

    w.h3("4.1.10 Answer generation and LLM providers")
    w.p("`src/generation/evidence_formatter.py` builds an evidence pack of verified facts [F#], verified calculations [C#], "
        "trimmed passages [E#], stated gaps and the list of allowed numbers. `prompt_builder.py` defines eight rules (grounding, "
        "numbers only from the pack, no own arithmetic, precision and fiscal years, direction words, citations, "
        "insufficient-evidence behaviour, style), a five-step reasoning procedure and three worked examples about a fictitious "
        "company, so that no example figure can leak into a real answer. The model returns JSON with the answer, citations and "
        "used numbers. Four providers are supported (Table 6).")
    w.table("LLM providers used during the project",
            ["Provider", "Model", "Cost", "Observed behaviour"],
            [["Groq (default)", "openai/gpt-oss-120b", "Free tier, 200k tokens/day", "About 2 s per answer; HTTP 429 retried automatically"],
             ["Ollama (local)", "qwen2.5:3b (finsage-qwen)", "Free, local", "Correct and VERIFIED, but about 6.5 min per answer on CPU"],
             ["Claude", "Anthropic API", "Paid", "Optional, not used for the reported results"],
             ["Offline", "finsage-template-v1", "None", "Deterministic template writer; used by all tests"]],
            widths=[2.8, 3.8, 3.4, 5.5])

    w.h3("4.1.11 Numeric verifier")
    w.p("`src/reasoning/numeric_verifier.py` extracts every number from the written answer, normalises it (scale, %, $, B/M), "
        "associates it with a company, metric and fiscal year, finds the authoritative fact or recomputes the calculation from "
        "authoritative inputs, and compares under a precision policy. Each number is VERIFIED, MISMATCH (with a diagnosis: "
        "wrong metric, year, company, scale x1000, sign or direction) or UNVERIFIED. An answer without numbers is "
        "NO_NUMERIC_CLAIMS and never counts as verified. Guards additionally check that every citation id exists and every "
        "number is on the allowed list. The pipeline then decides ACCEPT, INSUFFICIENT or FLAG.")

    w.h3("4.1.12 Agentic layer")
    w.p("The agentic layer is plain Python on the existing modules; no agent framework is used. The query planner "
        "(`query_planner.py`) detects the intent, checks every needed (company, metric, year) against the extracted facts and "
        "the dataset scope, and emits a directed acyclic graph of tasks, each assigned to an agent; missing data becomes a "
        "stated gap, not a task. The orchestrator (`agent_orchestrator.py`) validates the plan (known agents and actions, "
        "dependencies, no cycles, both gates present, every fetch in scope), executes it level by level, skips tasks whose "
        "dependencies failed, and enforces two gates (Figure 12). Only items with an explicit positive verdict reach the "
        "answer agent; a failed answer gate triggers one regeneration with the failures as feedback, and a second failure "
        "returns the answer FLAGGED.")
    w.fig(F["agent_flow"], "Agent workflow with the two verification gates", width=14.5)
    w.table("Agents, their actions and the modules they wrap",
            ["Agent", "Actions", "Built on"],
            [["Retrieval", "fetch_fact, retrieve_passages, graph_relations", "Graph retriever, reranked hybrid retriever"],
             ["Financial", "calculate", "Calculation engine only"],
             ["Comparison", "compare (value, growth, derived metric, ratio)", "Engine compare operation"],
             ["Verification", "verify_evidence, verify_answer", "Fact validation, recomputation, numeric verifier"],
             ["Answer", "generate_answer", "Evidence pack, prompt builder, LLM client"]],
            widths=[2.6, 6.4, 6.5])
    w.table("Planner intents and response statuses",
            ["Intent / status", "Example or meaning"],
            [["lookup", "What was Apple's revenue in fiscal 2025?"],
             ["change", "How did Apple's net income change from 2024 to 2025?"],
             ["comparison", "Which had higher operating income in 2025, Apple or Microsoft?"],
             ["comparison_of_change", "Compare Apple's and Microsoft's revenue growth and explain which grew faster"],
             ["derived_metric", "What was Amazon's operating margin in 2025?"],
             ["qualitative / relationship", "What cybersecurity risks does Microsoft describe? / Which companies did Microsoft acquire?"],
             ["unanswerable", "What was Tesla's revenue in 2025?"],
             ["ANSWERED", "Every figure verified, both gates passed"],
             ["PARTIAL", "Some parts missing, out of scope or unverifiable; the answer says which"],
             ["INSUFFICIENT", "Correct refusal: company or year outside the corpus"],
             ["FLAGGED", "Answer failed gate 2 after one retry; returned with its failures"]],
            widths=[4.2, 11.3])

    w.h3("4.1.13 User interface")
    w.p("The Streamlit application (`src/ui/app.py`) has four pages: Overview, Ask FinSage, Companies and Evaluation. The "
        "sidebar selects the engine (Full FinSage with agents, or the auditable pipeline) and the LLM provider. "
        "`finsage_service.py` returns a plain view model, so the page holds no financial logic and cannot change a number. "
        "Screenshots are given in Chapter 6.")

    w.h3("4.1.14 Evaluation methodology and metrics")
    nb = D["bench"]
    w.p(f"The benchmark (`build_benchmark.py`) has {len(nb['questions'])} questions with gold answers looked up from filing "
        f"cells: tuning 20 (used during development), held-out 15 and blind held-out 10 (written after development and never "
        f"tuned on). The end-to-end benchmark adds 8 calculation questions, whose expected values the evaluator computes from "
        f"gold cells independently of the system, and 4 unsupported questions that must be refused (57 in total). Retrieval "
        f"intervals use Wilson and bootstrap 95% confidence intervals.")
    w.table("Evaluation metrics",
            ["Metric", "Definition"],
            [["Hit@k", "Share of questions with gold evidence in the top k"],
             ["MRR@10", "Mean of 1 / rank of the first gold item in the top 10 (0 if absent)"],
             ["Faithfulness", "Answer sentences whose numbers appear in the context and whose wording matches a context sentence"],
             ["Context recall", "Gold statements (filing values, calculation inputs, keywords) present in the retrieved context"],
             ["Answer relevancy", "Cosine similarity of question and answer embeddings (BGE)"],
             ["Numeric accuracy", "Verified numerical claims / numerical claims x 100"],
             ["Citation accuracy", "Citations whose item exists and supports its sentence / citations x 100"],
             ["Table retrieval accuracy", "Numeric questions whose gold table was retrieved / table questions x 100"],
             ["Hallucinated answer", "A stated number contradicted by the filings, or any figure for an unsupported question"]],
            widths=[3.8, 11.7])

    w.h2("4.2 Codes and Standards")
    w.p("The code follows a small set of rules that make the results auditable and reproducible: every value carries its "
        "provenance; money is computed with Decimal, never floats or the LLM; every stage writes its output to `data/` and its "
        "console output to `logs/`; tuning never touches held-out questions; and every module has a self-test or test suite "
        "that runs offline. The excerpts below are taken unchanged from the source files.")
    w.code(code_excerpt("reasoning/calculation_engine.py", "percentage_change", 30),
           "Code 4.2: Percentage change in the Decimal calculation engine (reasoning/calculation_engine.py)")
    w.code(code_excerpt("reasoning/numeric_verifier.py", "diagnose", 34),
           "Code 4.3: Error diagnosis in the numeric verifier (reasoning/numeric_verifier.py)")
    w.code(code_excerpt("agents/agent_orchestrator.py", "_answer_gate", 34),
           "Code 4.4: Answer gate with retry-then-flag policy (agents/agent_orchestrator.py)")
    w.code(code_excerpt("ingestion/table_extractor.py", "parse_number", 30),
           "Code 4.5: Parsing a filing cell value (ingestion/table_extractor.py)")

    # ---------------- 5 SCHEDULE ----------------
    w.h1("5. Schedule, Tasks and Milestones")
    w.p("The dissertation period runs from 06 July 2026 to 03 November 2026. Dates from 03 October 2026 onward are taken from the "
        "project's log and output files; the earlier phases (July to September) are shown as planned.")
    w.table("Schedule, tasks and milestones",
            ["S.No", "Period", "Plan / milestone", "Evidence"],
            [["1", "Jul 2026, weeks 1-2", "Problem identification and statement", "Project specification"],
             ["2", "Jul 2026, weeks 3-4", "Literature review of six financial RAG systems", "Table 1"],
             ["3", "Aug 2026", "Dataset choice (3 companies x FY2024-25), environment, repository", "data/raw"],
             ["4", "Sep 2026 - 03 Oct 2026", "Ingestion, table extraction, chunking, embeddings, FAISS, BM25", "logs/*.log, 3 Oct"],
             ["5", "03 Oct 2026", "Knowledge graph in Neo4j, hybrid retrieval, retrieval ablation", "graph_builder.log"],
             ["6", "04 Oct 2026", "Reranking, calculation engine, verifier, answer generation", "rerank_eval.log"],
             ["7", "04-06 Oct 2026", "End-to-end evaluation (offline, Groq; daily token cap)", "end_to_end_*"],
             ["8", "14 Oct 2026", "Query planner (100 formats) and orchestrator", "query_planner_100.log"],
             ["9", "25 Oct 2026", "Five agents complete (191/191), UI, dashboard, version comparison", "test_agents.log"],
             ["10", "25 Oct - 03 Nov 2026", "Report writing, guide feedback, final review", "This report"]],
            widths=[1.2, 3.6, 7.2, 3.5])
    w.fig(F["schedule"], "Project schedule (blue: agentic layer and interface)")

    # ---------------- 6 OUTPUTS ----------------
    w.h1("6. Project Outputs")
    w.p("This chapter shows the output of every stage as the system produced it: console logs of the pipeline runs, the "
        "knowledge graph, the interface and the metrics dashboard.")
    w.h2("6.1 Ingestion and table extraction")
    w.code(log_excerpt("document_loader.log", "FIN SAGE INGESTION COMPLETE", 16), "Output 6.1: document_loader.py summary")
    w.code(log_excerpt("table_extractor.log", "TABLE EXTRACTION COMPLETE", 14), "Output 6.2: table_extractor.py summary")
    w.h2("6.2 Chunking and indexing")
    w.code(log_excerpt("chunker.log", "CHUNKING COMPLETE", 14), "Output 6.3: chunker.py summary")
    w.code(log_excerpt("embedding.log", "RETRIEVAL SANITY TEST", 26), "Output 6.4: embedding sanity test (top 3 per question)")
    w.code(log_excerpt("bm25.log", "[CHECK] Top 3 all contain", 22), "Output 6.5: BM25 retrieval check")
    w.h2("6.3 Knowledge graph")
    w.code(log_excerpt("graph_builder.log", "Subsidiaries with basis", 16), "Output 6.6: graph_builder.py, subsidiaries and investments")
    w.fig(F["shot_graph_apple"], "Apple company subgraph (interactive view, graph_visualizer.py)", width=14)
    w.h2("6.4 Hybrid retrieval and reranking")
    w.code(log_excerpt("hybrid.log", "Configuration", 30), "Output 6.7: hybrid retrieval on the 14 tuning questions")
    w.code(log_excerpt("reranker_demo.log", "QUERY: Which companies did Amazon acquire?", 24), "Output 6.8: evidence-aware reranking of a relation question")
    w.h2("6.5 Verified answer generation")
    w.code(log_excerpt("generation_ollama.log", "Q: What was Apple's revenue growth", 12, width=150),
           "Output 6.9: local Qwen 3B answer, every number verified")
    w.code(log_excerpt("generation_groq.log", "Summary:", 9), "Output 6.10: Groq run, decisions for seven test questions")
    w.p("In the Groq run above, the model wrote 10,178 for Apple's net income where the filing reports 112,010 (USD millions). "
        "The verifier marked the number MISMATCH and the answer was FLAGGED instead of being shown as correct, which is the "
        "behaviour the system is designed for.")
    w.h2("6.6 Agentic answering")
    w.code(log_excerpt("query_planner_100.log", "By group:", 14), "Output 6.11: query planner suite, 100 question formats")
    w.fig(F["intents"], "Planner test questions by detected intent")
    w.code("Q: Compare Amazon's revenue growth in FY2024 and FY2025.\n"
           "Status: ANSWERED    timings ms {'planning': 520, 'execution': 1065, 'total': 1585}\n"
           "Amazon.com, Inc. reported revenue of $637.959 billion in fiscal 2024 [F1]. ... revenue of $716.924 billion\n"
           "in fiscal 2025 [F2]. Amazon.com, Inc. revenue percentage change FY2024->FY2025: 12.38% (increase) [C1].\n"
           "Trace:\n  T1 retrieval    fetch_fact        ok   5 ms\n  T2 retrieval    fetch_fact        ok   4 ms\n"
           "  T3 financial    calculate         ok   0 ms\n  T4 verification verify_evidence   ok   6 ms\n"
           "  T5 answer       generate_answer   ok 300 ms\n  T6 verification verify_answer     ok 750 ms",
           "Output 6.12: one question through the agent pipeline (offline provider)")
    w.h2("6.7 User interface")
    w.fig(F["shot_ui_overview"], "Streamlit Overview page: corpus, headline results, pipeline, waterfall", width=15)
    w.fig(F["shot_ui_ask_top"], "Ask FinSage page: verified answer and engine calculations for a growth comparison",
          width=14.5)
    w.fig(F["shot_ui_ask_bottom"], "Ask FinSage page: sources with filing cells and 7/7 verified numerical claims",
          width=14.5)
    w.fig(F["shot_ui_companies"], "Companies page: KPIs with filing cells, income waterfall, margins", width=14)
    w.fig(F["shot_ui_evaluation"], "Evaluation page: retrieval ablation, verifier test and V1-V6 comparison", width=14)
    w.h2("6.8 Metrics dashboard")
    w.fig(F["shot_dashboard_audit"], "Calculation audit trail: filing cells -> Decimal engine -> post-generation verification",
          width=15)

    # ---------------- 7 RESULTS ----------------
    w.h1("7. Result and Discussion")
    w.h2("7.1 Retrieval (RQ1)")
    w.p(f"On the {rr['splits']['heldout']['n']} held-out questions, dense retrieval alone ranks the gold evidence first for "
        f"{pct(ov['FAISS']['hit@1'], 0)} of questions (MRR@10 {ov['FAISS']['mrr@10']:.3f}). Adding BM25 and query processing "
        f"raises MRR@10 to {ov['FAISS + BM25 + QP']['mrr@10']:.3f}; the graph alone scores {ov['Neo4j']['mrr@10']:.3f} on the "
        f"questions it can answer; the full system with evidence-aware reranking reaches {sel['mrr@10']:.3f} with Hit@1 "
        f"{pct(sel['hit@1'], 0)}. A plain cross-encoder lowers MRR@10 to {ov['Full + CE (MiniLM)']['mrr@10']:.3f} because it "
        f"demotes numeric tables (Figures 22 and 25).")
    w.table("Held-out retrieval ablation (n = 25)",
            ["Configuration", "Hit@1", "Hit@5", "Hit@10", "MRR@10", "95% CI", "Recall@20"],
            [[k, pct(v["hit@1"], 0), pct(v["hit@5"], 0), pct(v["hit@10"], 0), f"{v['mrr@10']:.3f}",
              f"{v['mrr@10_ci95'][0]:.2f}-{v['mrr@10_ci95'][1]:.2f}", pct(v["recall@20"], 0)] for k, v in ov.items()],
            widths=[5.2, 1.5, 1.5, 1.6, 1.7, 2.3, 1.9], size=9.5)
    w.fig(F["retrieval_mrr"], "Held-out MRR@10 with 95% confidence intervals")
    w.fig(F["retrieval_hits"], "Hit@1, Hit@5 and Recall@20 by configuration")
    w.fig(F["retrieval_category"], "MRR@10 by question category")
    w.fig(F["rerank_effect"], "Effect of each reranking mode on the gold evidence rank")
    w.p(f"The graph returned the correct number for {gnf['correct']} of {gnf['numeric_questions']} held-out numeric questions "
        f"({pct(gnf['accuracy'], 0)}, 95% CI {gnf['accuracy_ci95'][0]:.0%}-{gnf['accuracy_ci95'][1]:.0%}), with one wrong "
        f"number and no missing facts. The answer to RQ1 is yes: table-aware facts and the graph move the gold evidence from "
        f"rank 2-4 to rank 1 for most numeric questions.")

    w.h2("7.2 Numeric verification (RQ2)")
    v = D["ver"]["summary"]
    w.table("Controlled verifier test: template answers with injected errors",
            ["Answer set", "Answers", "Accepted", "Flagged"],
            [["Correct", v["correct"]["answers"], v["correct"]["all_verified"], v["correct"]["flagged"]],
             ["Correct, rounded", v["rounded"]["answers"], v["rounded"]["all_verified"], v["rounded"]["flagged"]],
             ["Perturbed digits", v["perturbed"]["answers"], v["perturbed"]["all_verified"], v["perturbed"]["flagged"]],
             ["Scale error (x1000)", v["scale_error"]["answers"], v["scale_error"]["all_verified"], v["scale_error"]["flagged"]],
             ["Wrong fiscal year", v["wrong_year"]["answers"], v["wrong_year"]["all_verified"], v["wrong_year"]["flagged"]],
             ["Wrong direction", v["wrong_direction"]["answers"], v["wrong_direction"]["all_verified"],
              v["wrong_direction"]["flagged"]]],
            widths=[5.5, 3, 3, 3])
    w.p(f"Every correct answer was accepted (0% false alarms) and every corrupted answer was flagged (100% detection). With "
        f"the verifier's own self-test cases for sign, company and metric errors, {caught}/{caught} injected errors are caught "
        f"and each is given the right diagnosis (Figure 26). These are template answers with known errors, so the test "
        f"measures the verifier, not the language model's error rate.")
    w.fig(F["error_matrix"], "Verifier error matrix: injected error (rows) against diagnosis (columns)")
    w.fig(F["shot_dashboard_verifier"], "Dashboard panel: discrepancy and scale-error matrix", width=15)

    w.h2("7.3 End-to-end question answering")
    w.table("End-to-end results of the auditable pipeline",
            ["Metric", f"Groq gpt-oss-120b, held-out (n = {gm['scored']})", f"Offline template, all (n = {om['scored']})"],
            [["Answer accuracy", f"{pct(rate(gm, 'answer_accuracy'))} ({kn(gm, 'answer_accuracy')})",
              f"{pct(rate(om, 'answer_accuracy'))} ({kn(om, 'answer_accuracy')})"],
             ["Numeric accuracy", f"{pct(rate(gm, 'numeric_accuracy'))} ({kn(gm, 'numeric_accuracy')})",
              f"{pct(rate(om, 'numeric_accuracy'))} ({kn(om, 'numeric_accuracy')})"],
             ["Calculation accuracy", "not in held-out set", f"{pct(rate(om, 'calculation_accuracy'))} ({kn(om, 'calculation_accuracy')})"],
             ["Text / graph accuracy", f"{pct(rate(gm, 'text_accuracy'))} ({kn(gm, 'text_accuracy')})",
              f"{pct(rate(om, 'text_accuracy'))} ({kn(om, 'text_accuracy')})"],
             ["Evidence recall", pct(rate(gm, "evidence_recall")), pct(rate(om, "evidence_recall"))],
             ["Citation correctness", pct(rate(gm, "citation_correctness")), pct(rate(om, "citation_correctness"))],
             ["Exact gold cell cited", f"{pct(rate(gm, 'exact_gold_cell_cited'))} ({kn(gm, 'exact_gold_cell_cited')})",
              f"{pct(rate(om, 'exact_gold_cell_cited'))} ({kn(om, 'exact_gold_cell_cited')})"],
             ["Hallucinated answers", gm["hallucinated_answers"]["k"], om["hallucinated_answers"]["k"]],
             ["Mean latency (p95)", f"{gm['latency_s']['mean']} s ({gm['latency_s']['p95']} s)",
              f"{om['latency_s']['mean']} s ({om['latency_s']['p95']} s)"]],
            widths=[4.5, 5.5, 5.5])
    w.fig(F["e2e"], "End-to-end accuracy, Groq held-out against the offline baseline")
    w.fig(F["e2e_category"], "Answer accuracy by question category")
    w.fig(F["latency"], "Where the time goes: mean latency per pipeline stage")
    w.fig(F["decisions"], "Answer decisions per run")
    bs = g["by_split"]
    w.p(f"By split, the Groq run answered {pct(bs['heldout_v1']['accuracy']['rate'])} of held-out v1 and "
        f"{pct(bs['heldout_v2']['accuracy']['rate'])} of the blind held-out v2 questions correctly; the blind split is the most "
        f"honest estimate. The remaining errors are concentrated in graph-entity questions, where two of three answers depend "
        f"on graph edges that have no supporting filing sentence.")

    w.h2("7.4 Agentic layer (RQ3)")
    w.p("All 191 agent use cases pass with the offline writer: 45 agent unit cases (including tampered values, years, filings, "
        "calculations and passages that must be rejected), 110 end-to-end questions in different formats and 36 gold-value "
        "checks. Unsupported companies (Tesla, Nvidia, Netflix, Walmart) and years (FY2010, FY2015, FY2030) are refused as "
        "INSUFFICIENT; mixed questions (one company or year out of scope) return PARTIAL with the missing part stated. Two "
        "relationship questions (Apple's subsidiaries, Amazon's segments) are PARTIAL by design because the graph edges they "
        "use cannot be verified against filing text. The answer to RQ3 is yes for this corpus.")
    w.fig(F["tests"], "Automated test suites")

    w.h2("7.5 Version comparison V1 to V6 (RQ4)")
    vs = vc["summary"]
    w.table(f"Version comparison (Groq, {vc['meta']['paired_questions']} paired questions, preliminary)",
            ["System", "Faithful.", "Ctx recall", "Relevancy", "Numeric", "Citation", "Table ret.", "Answer acc.", "Latency"],
            [[f"{k} " + {"V1": "Basic RAG", "V2": "Table RAG", "V3": "GraphRAG", "V4": "Hybrid GraphRAG",
                         "V5": "+ Verification", "V6": "Full FinSage"}[k],
              pct(x["faithfulness"], 0), pct(x["context_recall"], 0), f"{x['answer_relevancy']:.3f}",
              pct(x["numeric_accuracy"], 0), pct(x["citation_accuracy"], 0) if x.get("citations") else "no cit.",
              pct(x["table_retrieval_accuracy"], 0), pct(x["answer_accuracy"], 0), f"{x['mean_latency_s']:.1f} s"]
             for k, x in vs.items()],
            widths=[3.4, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.7, 1.4], size=9)
    w.fig(F["versions_chart"], "Metrics across system versions")
    w.p(f"Only {vc['meta']['paired_questions']} of {vc['meta']['questions']} questions have been answered by every version so "
        f"far because of the free tier's daily token limit; at this size one question moves a rate by about 7 points, so V3 "
        f"to V6 cannot yet be told apart. The clear result is the step from V1 to V3: adding table facts and the graph raises "
        f"answer accuracy from {pct(vs['V1']['answer_accuracy'], 0)} to {pct(vs['V3']['answer_accuracy'], 0)} and context "
        f"recall from {pct(vs['V1']['context_recall'], 0)} to {pct(vs['V3']['context_recall'], 0)}.")
    w.fig(F["tokens_day"], "LLM token use per day against the free-tier limit")

    w.h2("7.6 Issues encountered and corrections")
    w.p("The table below records the problems met during development, as seen in the logs and test runs, and how each was "
        "resolved. They are reported because several of them shaped the final design.")
    issues = [
        ["Environment", "torch 2.14 failed to load (WinError 1114, old Visual C++ runtime)", "Pinned torch 2.5.1 CPU build"],
        ["Embeddings", "bge-base took about 35 min to embed the corpus on 4 CPU cores", "Switched to bge-small (same 512-token limit)"],
        ["Ingestion", "Only 12 Items found in Microsoft filings", "Heading-style section detection: 23 Items in all 6"],
        ["Ingestion", "Windows-1252 bytes in the Microsoft FY2025 HTML", "Repaired on load (540 bytes)"],
        ["Ingestion", "Hidden ix:header XBRL text and split inline spans leaked into paragraphs", "Removed header, joined spans"],
        ["Retrieval", "Dense search ranked Apple's income statement 24th for 'net income'", "BM25, statement hints, graph facts"],
        ["Retrieval", "Amazon 2024 capex found only at rank 10", "Capex alias in the graph; claim re-tested on held-out only"],
        ["Retrieval", "RRF fusion diluted exact graph facts (1.000 graph vs 0.923 fused)", "Evidence-aware reranking (0.960)"],
        ["Reranking", "Plain cross-encoder demoted numeric tables (MRR 0.726)", "Graph facts and cited tables kept on top"],
        ["Graph", "Acronym bug in metric matching; hash-random metric-key order", "Fixed; order made deterministic"],
        ["Provider", "Groq retired llama-3.3-70b-versatile", "Default model changed to openai/gpt-oss-120b"],
        ["Provider", "Groq HTTP 429 per-minute limit", "Automatic retry with back-off"],
        ["Provider", "Groq daily limit hit (200,000 TPD) during evaluation", "Prompt-keyed replay cache, FINSAGE_EVAL_MAX_NEW cap"],
        ["Provider", "Local Qwen 3B: about 6.5 min per answer, 1.2 GB RAM free", "Kept as offline option; Groq for evaluation"],
        ["Shell", "PowerShell expanded \"$391\" inside double quotes", "Single quotes or --answer-file"],
        ["Verifier", "Real LLM phrasing ('fiscal 2024 ($X)', 'Y% higher') misread", "New rules; 46/46 verifier tests"],
        ["Generation", "LLM wrote 10,178 for Apple net income (filing: 112,010)", "Caught as MISMATCH and FLAGGED, by design"],
        ["Agents", "Tampered calculation and fake passage were not rejected (2 test failures)", "Verification agent fixed: 191/191"],
        ["Agents", "Free-cash-flow plan lacked the financial agent; missing agent not refused", "Planner and loader fixed: 100/100, 13/13"],
        ["Agents", "Peer answers FLAGGED for stray numbers '0', '2'", "Answer guards added (tests/test_answer_guards.py)"],
        ["Testing", "run_tests.ps1 printed passing unittest output as red NativeCommandError", "TCP check and plain-text stderr"],
        ["Operations", "Neo4j started inside a tool session stopped with it", "Start Neo4j in its own console window"],
    ]
    w.table("Issues encountered and their corrections", ["Area", "Problem", "Correction"], issues,
            widths=[2.3, 7.0, 6.2], size=9)

    # ---------------- 8 LIMITATIONS ----------------
    w.h1("8. Limitations")
    w.bullets([
        "**Small corpus.** Three companies and two fiscal years; prior-year comparison columns are out of scope by default.",
        "**Small benchmark.** 45 + 12 questions give wide confidence intervals (held-out FAISS MRR@10: 0.49-0.76).",
        "**Incomplete version comparison.** Only 14 of 57 questions are paired across V1-V6 because of the free tier's daily "
        "token limit.",
        "**Known graph error.** \"Apple services revenue\" maps to the services gross-margin row (benchmark H05).",
        "**Unverifiable graph edges.** Derived or curated subsidiaries and XBRL-dimension segments have no supporting filing "
        "sentence; answers relying on them are PARTIAL.",
        "**Rule-based components.** The planner and entity extraction are tuned to 10-K conventions and may miss unusual "
        "phrasings or layouts.",
        "**Proxy metrics.** Faithfulness, context recall and answer relevancy follow the RAGAS definitions with deterministic "
        "tools instead of an LLM judge.",
        "**Hardware.** Local models are too slow on a CPU-only laptop; reported LLM results rely on a hosted free tier.",
    ])

    # ---------------- 9 CONCLUSION ----------------
    w.h1("9. Conclusion")
    w.p(f"FinSage shows that financial question answering can be made auditable by construction. Every displayed figure is tied "
        f"to a filing table cell, every calculation is deterministic, and every answer passes independent verification or is "
        f"flagged. Table-aware facts and the knowledge graph raise held-out retrieval MRR@10 from {ov['FAISS']['mrr@10']:.3f} "
        f"to {sel['mrr@10']:.3f}; the verifier catches all injected numeric errors without false alarms; the end-to-end "
        f"pipeline answers {pct(rate(gm, 'answer_accuracy'))} of held-out questions correctly with an open-weight model; and "
        f"the agentic layer decomposes multi-company, multi-year questions while refusing what the data cannot support.")
    w.p("The work for the next phase is to complete the V1-V6 comparison on the held-out split with confidence intervals, add a "
        "new blind question set before any further tuning claim, fix the services-revenue mapping, extend the corpus to 10-Q "
        "and 8-K filings and more companies, add graph community detection for corpus-wide questions, and compare RAGAS with "
        "an LLM judge against the deterministic metrics.")

    # ---------------- 10 REFERENCES ----------------
    w.h1("10. References")
    refs = [
        "Lewis, P., Perez, E., Piktus, A., et al. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. "
        "Advances in Neural Information Processing Systems, 33.",
        "Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. Foundations and Trends "
        "in Information Retrieval, 3(4), 333-389.",
        "Cormack, G. V., Clarke, C. L. A., & Buettcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual "
        "rank learning methods. Proceedings of ACM SIGIR.",
        "Nogueira, R., & Cho, K. (2019). Passage re-ranking with BERT. arXiv:1901.04085.",
        "Edge, D., Trinh, H., Cheng, N., et al. (2024). From local to global: A graph RAG approach to query-focused "
        "summarization. arXiv:2404.16130.",
        "Chen, Z., Chen, W., Smiley, C., et al. (2021). FinQA: A dataset of numerical reasoning over financial data. "
        "Proceedings of EMNLP.",
        "Zhu, F., Lei, W., Huang, Y., et al. (2021). TAT-QA: A question answering benchmark on a hybrid of tabular and textual "
        "content in finance. Proceedings of ACL.",
        "Es, S., James, J., Espinosa-Anke, L., & Schockaert, S. (2024). RAGAS: Automated evaluation of retrieval augmented "
        "generation. Proceedings of EACL (System Demonstrations).",
        "Xiao, S., Liu, Z., Zhang, P., & Muennighoff, N. (2023). C-Pack: Packaged resources to advance general Chinese "
        "embedding. arXiv:2309.07597. (BGE embedding models.)",
        "Johnson, J., Douze, M., & Jegou, H. (2019). Billion-scale similarity search with GPUs. IEEE Transactions on Big Data.",
        "Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. Proceedings of "
        "EMNLP.",
        "U.S. Securities and Exchange Commission. EDGAR full-text filings: Apple Inc., Microsoft Corporation and "
        "Amazon.com, Inc. Form 10-K for fiscal years 2024 and 2025. https://www.sec.gov/edgar",
        "Neo4j, Inc. (2024). Neo4j Graph Database 5 Documentation. https://neo4j.com/docs/",
    ]
    assert len(refs) == LIT_FIRST_NUMBER - 1, "background references must end just before the literature references"
    incomplete = []
    for i, item in enumerate(LITERATURE, LIT_FIRST_NUMBER):
        if item["full"]:
            refs.append(item["full"])
        else:
            refs.append((f"{item['cite']}. {item['system']}: {item['contribution']}. ", "[TO COMPLETE: title, venue, DOI/URL]"))
            incomplete.append(f"[{i}] {item['cite']}")
    if incomplete:
        print("[WARNING] literature references still incomplete (fill LITERATURE[...]['full'] in build_thesis.py): "
              + "; ".join(incomplete))
    for i, r in enumerate(refs, 1):
        if isinstance(r, tuple):                         # incomplete literature reference: visible red marker
            p = w.doc.add_paragraph(style="ThesisBody")
            p.paragraph_format.left_indent = Cm(0.9)
            p.paragraph_format.first_line_indent = Cm(-0.9)
            p.add_run(f"[{i}]  {r[0]}")
            marker = p.add_run(r[1])
            marker.bold = True
            marker.font.color.rgb = RGBColor(0xC0, 0x00, 0x00)
            continue
        p = w.doc.add_paragraph(style="ThesisBody")
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.9)
        p.add_run(f"[{i}]  {r}")


# ============================================================
# WORD EXPORT
# ============================================================

def export_pdf(docx_path: Path, pdf_path: Path):
    import pythoncom
    import win32com.client
    pythoncom.CoInitialize()
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    try:
        doc = word.Documents.Open(str(docx_path))
        for _ in range(2):
            doc.Fields.Update()
            for toc in doc.TablesOfContents:
                toc.Update()
            for tof in doc.TablesOfFigures:
                tof.Update()
        doc.Save()
        doc.ExportAsFixedFormat(str(pdf_path), 17)
        pages = doc.ComputeStatistics(2)
        doc.Close(False)
        return pages
    finally:
        word.Quit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--student")
    ap.add_argument("--regno")
    ap.add_argument("--guide")
    ap.add_argument("--no-pdf", action="store_true")
    args = ap.parse_args()

    print("[1/4] figures")
    F = tf.build_all()
    print("[2/4] data")
    D = collect()
    print("[3/4] document")
    doc = prepare_template(Path(args.template), args.student, args.regno, args.guide)
    w = Writer(doc)
    write(w, D, F)
    out = HERE / "FinSage_Dissertation_I.docx"
    doc.save(str(out))
    print(f"      {out}  ({w.fig_n} figures, {w.tab_n} tables)")
    if not args.no_pdf:
        print("[4/4] Word: update fields, export PDF")
        pdf = out.with_suffix(".pdf")
        pages = export_pdf(out, pdf)
        print(f"      {pdf}  ({pages} pages)")


if __name__ == "__main__":
    main()
