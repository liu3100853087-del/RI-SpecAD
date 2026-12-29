"""Build complete Elsevier Optics and Lasers in Engineering (OLE) submission package for RI-SpecAD v4.

Zero-dependency pure-Python OOXML (.docx) builder with:
- Pure black-and-white academic 3-line tables (<w:cantSplit/>, <w:keepNext/>, standalone_page=False)
- Right-aligned numbered equations (1)-(14)
- Automated pre-flight QA assertions (0 CJK in EN files, Abstract <= 200 words, <= 6 keywords,
  5 Highlights <= 85 chars each, sequential [1]..[N] citations, zero banned AI cliches, zero TODO/TBD)
- Built-in extensibility hook: if 05_实验结果/external_microcapture_v4.json exists, automatically
  inserts Section 3.6, Table 6, and optional Fig. 7 on rebuild.
"""

from __future__ import annotations

import json
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent
RES_DIR = ROOT / "05_实验结果"
FIG_DIR = ROOT / "06_论文写作" / "Submission_Figures_v4"
OUT_DIR = ROOT / "06_论文写作" / "OLE_Submission_v4"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OPTIONAL_EXT_JSON = RES_DIR / "external_microcapture_v4.json"
REPO_URL = "https://github.com/liu3100853087-del/RI-SpecAD"


def load_json(name: str) -> dict:
    return json.loads((RES_DIR / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Pure-Python OOXML Math (OMML) Helpers for Crisp 12 pt Display Equations
# ---------------------------------------------------------------------------
EQ_PT = 12.0


def m_r(text: str, normal: bool = False, bold: bool = False, size_pt: float = EQ_PT) -> str:
    sz = int(round(size_pt * 2))
    if normal and bold:
        mpr = '<m:rPr><m:nor/><m:sty m:val="b"/></m:rPr>'
        style_w = "<w:b/>"
    elif normal:
        mpr = '<m:rPr><m:nor/></m:rPr>'
        style_w = ""
    elif bold:
        mpr = '<m:rPr><m:sty m:val="bi"/></m:rPr>'
        style_w = "<w:b/><w:i/>"
    else:
        mpr = '<m:rPr><m:sty m:val="i"/></m:rPr>'
        style_w = "<w:i/>"
    return (
        f'<m:r>{mpr}'
        f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math" w:cs="Cambria Math"/>'
        f'{style_w}<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr>'
        f'<m:t xml:space="preserve">{escape(text)}</m:t></m:r>'
    )


def m_frac(num: str, den: str) -> str:
    return f'<m:f><m:fPr><m:type m:val="bar"/></m:fPr><m:num>{num}</m:num><m:den>{den}</m:den></m:f>'


def m_rad(inner: str) -> str:
    return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{inner}</m:e></m:rad>'


def m_sub(base: str, sub: str) -> str:
    return f'<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>'


def m_sup(base: str, sup: str) -> str:
    return f'<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>'


def m_subsup(base: str, sub: str, sup: str) -> str:
    return f'<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>'


def m_lim(op: str, low: str) -> str:
    return f'<m:limLow><m:e>{op}</m:e><m:lim>{low}</m:lim></m:limLow>'


def m_del(inner: str, beg: str = "(", end: str = ")") -> str:
    return f'<m:d><m:dPr><m:begChr m:val="{escape(beg)}"/><m:endChr m:val="{escape(end)}"/></m:dPr><m:e>{inner}</m:e></m:d>'


def m_acc(base: str, ch: str = "\u0302") -> str:
    return f'<m:acc><m:accPr><m:chr m:val="{escape(ch)}"/></m:accPr><m:e>{base}</m:e></m:acc>'


# ---------------------------------------------------------------------------
# Pure-Python OOXML (.docx) Builder (Academic Black & White 3-Line Styling)
# ---------------------------------------------------------------------------
class AcademicDocx:
    def __init__(self, mode: str = "en", show_page_numbers: bool = False):
        self.mode = mode  # "en", "zh", "bilingual"
        self.bilingual = (mode == "bilingual")
        self.show_page_numbers = show_page_numbers
        self.body_parts: list[str] = []
        self.media_files: list[tuple[str, str, str]] = []
        self._img_counter = 0
        self._plain_text_chunks: list[str] = []

    @staticmethod
    def _run(text: str, bold: bool = False, italic: bool = False, size_pt: float = 10.5, color: str | None = None) -> str:
        rpr = ['<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="SimSun"/>']
        if bold:
            rpr.append("<w:b/>")
        if italic:
            rpr.append("<w:i/>")
        rpr.append(f'<w:sz w:val="{int(round(size_pt * 2))}"/><w:szCs w:val="{int(round(size_pt * 2))}"/>')
        if color:
            rpr.append(f'<w:color w:val="{color}"/>')
        return f'<w:r><w:rPr>{"".join(rpr)}</w:rPr><w:t xml:space="preserve">{escape(str(text))}</w:t></w:r>'

    def add_para(
        self,
        text: str,
        align: str = "both",
        space_before: int = 0,
        space_after: int = 90,
        line: int = 290,
        first_line_indent: int = 0,
        bold: bool = False,
        italic: bool = False,
        size_pt: float = 10.5,
        color: str | None = None,
        keep_next: bool = False,
        record_text: bool = True,
    ) -> None:
        if record_text and text:
            self._plain_text_chunks.append(text)
        ppr = [f'<w:spacing w:before="{space_before}" w:after="{space_after}" w:line="{line}" w:lineRule="auto"/>']
        if align:
            ppr.append(f'<w:jc w:val="{align}"/>')
        if first_line_indent:
            ppr.append(f'<w:ind w:firstLine="{first_line_indent}"/>')
        if keep_next:
            ppr.append("<w:keepNext/>")
        inner = self._run(text, bold=bold, italic=italic, size_pt=size_pt, color=color)
        self.body_parts.append(f'<w:p><w:pPr>{"".join(ppr)}</w:pPr>{inner}</w:p>')

    def add_mixed_para(
        self,
        runs: list[tuple[str, bool, bool, float, str | None]],
        align: str = "both",
        space_before: int = 0,
        space_after: int = 90,
        line: int = 290,
        first_line_indent: int = 0,
        keep_next: bool = False,
        keep_lines: bool = False,
    ) -> None:
        full_t = "".join(r[0] for r in runs)
        if full_t:
            self._plain_text_chunks.append(full_t)
        ppr = [f'<w:spacing w:before="{space_before}" w:after="{space_after}" w:line="{line}" w:lineRule="auto"/>']
        if align:
            ppr.append(f'<w:jc w:val="{align}"/>')
        if first_line_indent:
            ppr.append(f'<w:ind w:firstLine="{first_line_indent}"/>')
        if keep_next:
            ppr.append("<w:keepNext/>")
        if keep_lines:
            ppr.append("<w:keepLines/>")
        inner = "".join(self._run(t, b, it, sz, col) for t, b, it, sz, col in runs)
        self.body_parts.append(f'<w:p><w:pPr>{"".join(ppr)}</w:pPr>{inner}</w:p>')

    def add_title(self, en: str, zh: str = "") -> None:
        if self.mode == "zh":
            self.add_para(zh or en, align="center", space_before=60, space_after=140, line=280, bold=True, size_pt=14.5)
            return
        self.add_para(en, align="center", space_before=60, space_after=80 if self.bilingual else 140, line=280, bold=True, size_pt=13.5)
        if self.bilingual and zh:
            self.add_para(zh, align="center", space_before=0, space_after=140, line=270, bold=True, size_pt=12.0, color="333333")

    def add_h(self, en: str, zh: str = "", level: int = 1) -> None:
        sb = 200 if level == 1 else 140
        sz = 11.8 if level == 1 else 10.6
        if self.mode == "zh":
            self.add_para(zh or en, align="left", space_before=sb, space_after=70, line=260, bold=True, size_pt=sz + 0.4, keep_next=True)
            return
        self.add_para(en, align="left", space_before=sb, space_after=30 if self.bilingual else 70, line=260, bold=True, italic=(level == 2), size_pt=sz, keep_next=True)
        if self.bilingual and zh:
            self.add_para(zh, align="left", space_before=0, space_after=70, line=250, bold=True, size_pt=sz - 0.5, color="333333", keep_next=True)

    def add_body(self, en: str, zh: str = "", indent: int = 360) -> None:
        if self.mode == "zh":
            self.add_para(zh or en, align="both", space_before=10, space_after=95, line=300, first_line_indent=indent, size_pt=10.4)
            return
        self.add_para(en, align="both", space_before=10, space_after=45 if self.bilingual else 95, line=290, first_line_indent=indent, size_pt=10.5)
        if self.bilingual and zh:
            self.add_para(zh, align="both", space_before=0, space_after=105, line=285, first_line_indent=indent, size_pt=10.0, color="333333")

    def add_bullet(self, en: str, zh: str = "") -> None:
        if self.mode == "zh":
            self.add_para("• " + (zh or en), align="both", space_before=15, space_after=65, line=280, size_pt=10.2)
            return
        self.add_para("• " + en, align="both", space_before=15, space_after=30 if self.bilingual else 65, line=275, size_pt=10.3)
        if self.bilingual and zh:
            self.add_para("  " + zh, align="both", space_before=0, space_after=70, line=265, size_pt=9.8, color="333333")

    def add_equation(self, eq_plain: str, eq_num: int, omml_lines: list[str] | None = None) -> None:
        self._plain_text_chunks.append(f"{eq_plain} ({eq_num})")
        if omml_lines:
            eq_ps = "".join(
                f'<w:p><w:pPr><w:spacing w:before="{55 if i == 0 else 25}" w:after="{55 if i == len(omml_lines) - 1 else 25}" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr>'
                f'<m:oMath>{ln_xml}</m:oMath></w:p>'
                for i, ln_xml in enumerate(omml_lines)
            )
        else:
            lines = str(eq_plain).split("\n")
            eq_ps = "".join(
                f'<w:p><w:pPr><w:spacing w:before="{80 if i == 0 else 25}" w:after="{80 if i == len(lines) - 1 else 25}" w:line="260" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr>'
                f'{self._run(ln, italic=True, size_pt=EQ_PT)}</w:p>'
                for i, ln in enumerate(lines)
            )
        num_r = self._run(f"({eq_num})", bold=False, size_pt=11.0)
        tbl = (
            '<w:tbl><w:tblPr><w:tblW w:w="9360" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:jc w:val="center"/>'
            '<w:tblBorders><w:top w:val="none"/><w:bottom w:val="none"/><w:left w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders></w:tblPr>'
            '<w:tblGrid><w:gridCol w:w="8500"/><w:gridCol w:w="860"/></w:tblGrid>'
            '<w:tr><w:trPr><w:cantSplit/></w:trPr>'
            '<w:tc><w:tcPr><w:tcW w:w="8500" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            f'{eq_ps}</w:tc>'
            '<w:tc><w:tcPr><w:tcW w:w="860" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
            f'<w:p><w:pPr><w:spacing w:before="60" w:after="60" w:line="250" w:lineRule="auto"/><w:jc w:val="right"/></w:pPr>{num_r}</w:p></w:tc>'
            "</w:tr></w:tbl>"
        )
        self.body_parts.append(tbl)

    def add_image(self, img_path: Path, width_in: float = 6.2, max_h_in: float = 7.4, en_lbl: str = "", en_cap: str = "", zh_lbl: str = "", zh_cap: str = "") -> None:
        if not img_path.exists():
            raise FileNotFoundError(f"Missing image: {img_path}")
        with Image.open(img_path) as im:
            pw, ph = im.size
        aspect = ph / float(pw)
        w_in = width_in
        h_in = w_in * aspect
        if h_in > max_h_in:
            h_in = max_h_in
            w_in = h_in / aspect
        cx, cy = int(round(w_in * 914400)), int(round(h_in * 914400))
        self._img_counter += 1
        rid = f"rIdImg{self._img_counter}"
        arc = f"media/image{self._img_counter}.png"
        self.media_files.append((rid, arc, str(img_path)))
        xml = (
            '<w:p><w:pPr><w:spacing w:before="110" w:after="45"/><w:jc w:val="center"/><w:keepNext/></w:pPr>'
            '<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
            f'<wp:docPr id="{self._img_counter}" name="Figure {self._img_counter}"/>'
            '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
            '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
            '<a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:nvPicPr><pic:cNvPr id="{self._img_counter}" name="Figure {self._img_counter}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
            '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
            "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
        )
        self.body_parts.append(xml)
        if self.mode == "zh":
            self.add_mixed_para([(zh_lbl + " ", True, False, 9.3, None), (zh_cap, False, False, 9.3, None)], align="both", space_before=15, space_after=120, line=245, keep_lines=True)
        else:
            self.add_mixed_para([(en_lbl + " ", True, False, 9.2, None), (en_cap, False, False, 9.2, None)], align="both", space_before=15, space_after=35 if self.bilingual else 120, line=240, keep_lines=True)
            if self.bilingual and zh_cap:
                self.add_mixed_para([(zh_lbl + " ", True, False, 9.0, "333333"), (zh_cap, False, False, 9.0, "333333")], align="both", space_before=0, space_after=120, line=240, keep_lines=True)

    def add_table(self, headers: list[str], rows: list[list[str]], col_widths: list[int], en_title: str = "", zh_title: str = "", bold_rows: set[int] | None = None, font_pt: float = 8.4) -> None:
        if self.mode == "zh":
            if zh_title:
                self.add_para(zh_title, align="left", space_before=110, space_after=50, line=240, bold=True, size_pt=9.6, keep_next=True)
        else:
            if en_title:
                self.add_para(en_title, align="left", space_before=110, space_after=25 if self.bilingual else 50, line=240, bold=True, size_pt=9.5, keep_next=True)
            if self.bilingual and zh_title:
                self.add_para(zh_title, align="left", space_before=0, space_after=50, line=235, bold=True, size_pt=9.2, color="333333", keep_next=True)
        bset = bold_rows or set()
        self._plain_text_chunks.append(" | ".join(headers))
        for r in rows:
            self._plain_text_chunks.append(" | ".join(str(c) for c in r))
        total_w = sum(col_widths)
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths)
        tbl_pr = (
            f'<w:tblPr><w:tblW w:w="{total_w}" w:type="dxa"/><w:tblLayout w:type="fixed"/><w:jc w:val="center"/>'
            "<w:tblBorders>"
            '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:left w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
            '<w:tblCellMar><w:top w:w="40" w:type="dxa"/><w:bottom w:w="40" w:type="dxa"/>'
            '<w:left w:w="50" w:type="dxa"/><w:right w:w="50" w:type="dxa"/></w:tblCellMar></w:tblPr>'
        )

        def _row(cells, is_hdr=False, is_bold=False, kn=True):
            tr_pr = "<w:trPr><w:cantSplit/>" + ("<w:tblHeader/>" if is_hdr else "") + "</w:trPr>"
            kn_x = "<w:keepNext/>" if kn else ""
            tds = []
            for idx, (val, w) in enumerate(zip(cells, col_widths)):
                jc = "left" if idx == 0 else "center"
                bdr = '<w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tcBorders>' if is_hdr else ""
                run = self._run(val, bold=(is_hdr or is_bold), size_pt=font_pt)
                tds.append(
                    f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{bdr}<w:vAlign w:val="center"/></w:tcPr>'
                    f'<w:p><w:pPr><w:spacing w:before="15" w:after="15" w:line="210" w:lineRule="auto"/><w:jc w:val="{jc}"/>{kn_x}</w:pPr>{run}</w:p></w:tc>'
                )
            return f"<w:tr>{tr_pr}{''.join(tds)}</w:tr>"

        all_r = [_row(headers, is_hdr=True, kn=True)]
        n_d = len(rows)
        for ri, rv in enumerate(rows):
            all_r.append(_row(rv, is_hdr=False, is_bold=(ri in bset), kn=(ri < n_d - 1)))
        self.body_parts.append(f"<w:tbl>{tbl_pr}<w:tblGrid>{grid}</w:tblGrid>{''.join(all_r)}</w:tbl>")
        self.add_para("", space_before=0, space_after=55, line=110, size_pt=6, record_text=False)

    def full_text(self) -> str:
        return "\n".join(self._plain_text_chunks)

    def save(self, out_path: Path) -> None:
        footer_ref_xml = '<w:footerReference w:type="default" r:id="rIdFooter1"/>' if self.show_page_numbers else ""
        doc_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
            'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
            'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            "<w:body>"
            + "".join(self.body_parts)
            + f'<w:sectPr>{footer_ref_xml}<w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="1296" w:right="1296" w:bottom="1296" w:left="1296" w:header="720" w:footer="720" w:gutter="0"/>'
            '<w:cols w:space="720"/>'
            "</w:sectPr></w:body></w:document>"
        )
        styles_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:docDefaults>'
            '<w:rPrDefault><w:rPr>'
            '<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="SimSun"/>'
            '<w:sz w:val="21"/><w:szCs w:val="21"/>'
            '<w:lang w:val="en-US" w:eastAsia="zh-CN" w:bidi="ar-SA"/>'
            '</w:rPr></w:rPrDefault>'
            '<w:pPrDefault><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr></w:pPrDefault>'
            '</w:docDefaults>'
            '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
            '<w:name w:val="Normal"/><w:qFormat/>'
            '</w:style>'
            '<w:style w:type="paragraph" w:styleId="Footer">'
            '<w:name w:val="footer"/><w:basedOn w:val="Normal"/>'
            '<w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr>'
            '<w:rPr><w:sz w:val="19"/><w:szCs w:val="19"/><w:color w:val="444444"/></w:rPr>'
            '</w:style>'
            '</w:styles>'
        )
        settings_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:settings xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
            'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:view w:val="print"/>'
            '<w:zoom w:percent="100"/>'
            '<w:bordersDoNotSurroundHeader/><w:bordersDoNotSurroundFooter/>'
            '<w:defaultTabStop w:val="420"/>'
            '<w:compat>'
            '<w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/>'
            '<w:compatSetting w:name="overrideTableStyleFontSizeAndJustification" w:uri="http://schemas.microsoft.com/office/word" w:val="1"/>'
            '<w:compatSetting w:name="enableOpenTypeFeatures" w:uri="http://schemas.microsoft.com/office/word" w:val="1"/>'
            '</w:compat>'
            '<m:mathPr>'
            '<m:mathFont m:val="Cambria Math"/><m:brkBin m:val="before"/><m:brkBinSub m:val="--"/>'
            '<m:smallFrac m:val="0"/><m:dispDef/><m:lMargin m:val="0"/><m:rMargin m:val="0"/>'
            '<m:defJc m:val="centerGroup"/><m:wrapIndent m:val="1440"/>'
            '<m:intLim m:val="subSup"/><m:naryLim m:val="undOvr"/>'
            '</m:mathPr>'
            '<w:themeFontLang w:val="en-US" w:eastAsia="zh-CN"/>'
            '<w:decimalSymbol w:val="."/><w:listSeparator w:val=","/>'
            '</w:settings>'
        )
        footer_xml = None
        if self.show_page_numbers:
            f_rpr = (
                '<w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
                '<w:color w:val="444444"/><w:sz w:val="19"/><w:szCs w:val="19"/></w:rPr>'
            )
            footer_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:p><w:pPr><w:pStyle w:val="Footer"/><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="center"/></w:pPr>'
                f'<w:r>{f_rpr}<w:fldChar w:fldCharType="begin"/></w:r>'
                f'<w:r>{f_rpr}<w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>'
                f'<w:r>{f_rpr}<w:fldChar w:fldCharType="separate"/></w:r>'
                f'<w:r>{f_rpr}<w:t>1</w:t></w:r>'
                f'<w:r>{f_rpr}<w:fldChar w:fldCharType="end"/></w:r>'
                f'<w:r>{f_rpr}<w:t xml:space="preserve"> / </w:t></w:r>'
                f'<w:r>{f_rpr}<w:fldChar w:fldCharType="begin"/></w:r>'
                f'<w:r>{f_rpr}<w:instrText xml:space="preserve"> NUMPAGES </w:instrText></w:r>'
                f'<w:r>{f_rpr}<w:fldChar w:fldCharType="separate"/></w:r>'
                f'<w:r>{f_rpr}<w:t>1</w:t></w:r>'
                f'<w:r>{f_rpr}<w:fldChar w:fldCharType="end"/></w:r>'
                '</w:p></w:ftr>'
            )
        footer_ct = (
            '<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>'
            if self.show_page_numbers
            else ""
        )
        ct_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>'
            f'{footer_ct}'
            "</Types>"
        )
        rels_root = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            "</Relationships>"
        )
        img_rels = "".join(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{arc}"/>'
            for rid, arc, _ in self.media_files
        )
        footer_rel = (
            '<Relationship Id="rIdFooter1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>'
            if self.show_page_numbers
            else ""
        )
        doc_rels = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
            '<Relationship Id="rIdSettings" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>'
            f'{footer_rel}{img_rels}</Relationships>'
        )
        for xml_blob in (doc_xml, styles_xml, settings_xml, ct_xml, rels_root, doc_rels):
            ET.fromstring(xml_blob)
        if footer_xml is not None:
            ET.fromstring(footer_xml)
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", ct_xml)
            zf.writestr("_rels/.rels", rels_root)
            zf.writestr("word/_rels/document.xml.rels", doc_rels)
            zf.writestr("word/document.xml", doc_xml)
            zf.writestr("word/styles.xml", styles_xml)
            zf.writestr("word/settings.xml", settings_xml)
            if footer_xml is not None:
                zf.writestr("word/footer1.xml", footer_xml)
            for _, arc, fp in self.media_files:
                zf.write(fp, f"word/{arc}")


# ---------------------------------------------------------------------------
# 28 Verified Sequential References (Ordered strictly by first appearance!)
# ---------------------------------------------------------------------------
REFS = [
    "[1] P. Bergmann, M. Fauser, D. Sattlegger, C. Steger, MVTec AD—A comprehensive real-world dataset for unsupervised anomaly detection, in: Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2019, pp. 9584–9592. https://doi.org/10.1109/CVPR.2019.00982.",
    "[2] H. Zhang, Superpixel-based regional anomaly detection for LED chips using local statistical features, Opt. Lasers Eng. 195 (2025) 109281. https://doi.org/10.1016/j.optlaseng.2025.109281.",
    "[3] Y. Yan, X. Jia, K. Song, W. Cui, Y. Zhao, C. Liu, J. Guo, Specificity autocorrelation integration network for surface defect detection of no-service rail, Opt. Lasers Eng. 172 (2024) 107862. https://doi.org/10.1016/j.optlaseng.2023.107862.",
    "[4] W. Guo, N. Yao, J. Hao, Y. Zhao, S.G. Kong, Fusion of polarization degree and thermal parameters for enhanced nondestructive testing of coated metals, Opt. Lasers Eng. 184 (2025) 108557. https://doi.org/10.1016/j.optlaseng.2025.108557.",
    "[5] K. Roth, L. Pemula, J. Zepeda, B. Schölkopf, T. Brox, P. Gehler, Towards total recall in industrial anomaly detection, in: Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2022, pp. 14298–14308. https://doi.org/10.1109/CVPR52688.2022.01392.",
    "[6] T. Defard, A. Setkov, A. Loesch, R. Audigier, PaDiM: A patch distribution modeling framework for anomaly detection and localization, in: Pattern Recognit. ICPR Int. Workshops Challenges, Springer, 2021, pp. 475–489. https://doi.org/10.1007/978-3-030-68799-1_35.",
    "[7] Z. Liu, Y. Zhou, Y. Xu, Z. Wang, SimpleNet: A simple network for image anomaly detection and localization, in: Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2023, pp. 20402–20411. https://doi.org/10.1109/CVPR52729.2023.01954.",
    "[8] K. Batzner, L. Heckler, R. König, EfficientAD: Accurate visual anomaly detection at millisecond-level latencies, in: Proc. IEEE/CVF Winter Conf. Appl. Comput. Vis. (WACV), 2024, pp. 127–137. https://doi.org/10.1109/WACV57701.2024.00020.",
    "[9] Z. Jiang, Y. Zhang, Y. Wang, J. Li, X. Gao, FR-PatchCore: An industrial anomaly detection method for improving generalization, Sensors 24 (2024) 1368. https://doi.org/10.3390/s24051368.",
    "[10] W. Wu, T. Tao, J. Xiao, Y. Yao, J. Yang, Unsupervised anomaly detection on metal surfaces based on frequency domain information fusion, Sensors 25 (2025) 2250. https://doi.org/10.3390/s25072250.",
    "[11] J. Santos, T. Tran, O. Rippel, Optimizing PatchCore for few/many-shot anomaly detection, arXiv preprint arXiv:2307.10792 (2023). https://doi.org/10.48550/arXiv.2307.10792.",
    "[12] G. Xie, J. Wang, J. Liu, Y. Jin, F. Zheng, Pushing the limits of fewshot anomaly detection in industry vision: GraphCore, in: Int. Conf. Learn. Represent. (ICLR), 2023. https://doi.org/10.48550/arXiv.2301.12082.",
    "[13] A.V. Oppenheim, R.W. Schafer, T.G. Stockham Jr., Nonlinear filtering of multiplied and convolved signals, Proc. IEEE 56 (1968) 1264–1291. https://doi.org/10.1109/PROC.1968.6570.",
    "[14] D. Liao, Z. Cui, J. Li, W. Li, W. Wang, Surface defect detection of Si3N4 ceramic bearing ball based on improved homomorphic filter-Gaussian filter coupling algorithm, AIP Adv. 12 (2022) 035035. https://doi.org/10.1063/5.0082702.",
    "[15] D. Aiger, H. Talbot, The phase only transform for unsupervised surface defect detection, in: Proc. IEEE Comput. Soc. Conf. Comput. Vis. Pattern Recognit. (CVPR), 2010, pp. 295–302. https://doi.org/10.1109/CVPR.2010.5540198.",
    "[16] J. Immerkær, Fast noise variance estimation, Comput. Vis. Image Underst. 64 (1996) 300–302. https://doi.org/10.1006/cviu.1996.0060.",
    "[17] K. He, J. Sun, X. Tang, Guided image filtering, IEEE Trans. Pattern Anal. Mach. Intell. 35 (2013) 1397–1409. https://doi.org/10.1109/TPAMI.2012.213.",
    "[18] W. Wu, L. Jin, B. Qi, G. Li, J. Li, Anti-noise light field depth measurement using specular highlight removal, Opt. Lasers Eng. 176 (2024) 108079. https://doi.org/10.1016/j.optlaseng.2024.108079.",
    "[19] S.A. Shafer, Using color to separate reflection components, Color Res. Appl. 10 (1985) 210–218. https://doi.org/10.1002/col.5080100409.",
    "[20] P. Bergmann, K. Batzner, M. Fauser, D. Sattlegger, C. Steger, The MVTec Anomaly Detection Dataset: A comprehensive real-world dataset for unsupervised anomaly detection, Int. J. Comput. Vis. 129 (2021) 1038–1059. https://doi.org/10.1007/s11263-020-01400-4.",
    "[21] P. Mishra, R. Verk, D. Fornasier, C. Piciarelli, G.L. Foresti, VT-ADL: A vision transformer network for image anomaly detection and localization, in: Proc. IEEE 30th Int. Symp. Ind. Electron. (ISIE), 2021, pp. 1–6. https://doi.org/10.1109/ISIE45552.2021.9576231.",
    "[22] S. Jezek, M. Jonak, R. Burget, P. Dvorak, M. Skotak, Deep learning-based defect detection of metal parts: evaluating current methods in complex conditions, in: Proc. 13th Int. Congr. Ultra Mod. Telecommun. Control Syst. Workshops (ICUMT), 2021, pp. 66–71. https://doi.org/10.1109/ICUMT54235.2021.9631567.",
    "[23] K. He, X. Zhang, S. Ren, J. Sun, Deep residual learning for image recognition, in: Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 770–778. https://doi.org/10.1109/CVPR.2016.90.",
    "[24] A. Howard, M. Sandler, G. Chu, L.-C. Chen, B. Chen, M. Tan, W. Wang, Y. Zhu, R. Pang, V. Vasudevan, Q.V. Le, H. Adam, Searching for MobileNetV3, in: Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2019, pp. 1314–1324. https://doi.org/10.1109/ICCV.2019.00140.",
    "[25] S. Zagoruyko, N. Komodakis, Wide residual networks, in: Proc. Br. Mach. Vis. Conf. (BMVC), 2016, pp. 87.1–87.12. https://doi.org/10.5244/C.30.87.",
    "[26] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, L. Fei-Fei, ImageNet: A large-scale hierarchical image database, in: Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2009, pp. 248–255. https://doi.org/10.1109/CVPR.2009.5206848.",
    "[27] O. Sener, S. Savarese, Active learning for convolutional neural networks: A core-set approach, in: Int. Conf. Learn. Represent. (ICLR), 2018. https://doi.org/10.48550/arXiv.1708.00489.",
    "[28] F. Wilcoxon, Individual comparisons by ranking methods, Biom. Bull. 1 (1945) 80–83. https://doi.org/10.2307/3001968.",
]


def load_all_data() -> dict:
    d = {
        "da": load_json("dataset_audit.json"),
        "mpda": load_json("mpdd_dataset_audit.json"),
        "inv2": load_json("invariance_and_leakage_audit.json"),
        "inv4": load_json("invariance_and_leakage_audit_v4.json"),
        "b4": load_json("full_benchmark_v4_overall24.json"),
        "rob4": load_json("robustness_ood_fewshot_latency_v4.json"),
        "lat4": load_json("latency_audit_v4_clean.json"),
        "mod3": load_json("modern_baselines_comparison_v3.json"),
        "padim3": load_json("stage3_autopsy_and_padim_v3.json"),
        "looo": load_json("prevalidation_looo_and_hypotheses.json"),
        "p28": load_json("pilot_v4_zero_constant_gate_and_btad01.json"),
        "p27": load_json("pilot_v4_joint_fastp2_audit.json"),
        "gam3": load_json("sensitivity_gamma_enphot_v3.json"),
        "ext": load_json("external_microcapture_v4.json") if OPTIONAL_EXT_JSON.exists() else None,
    }
    return d


def build_manuscript(mode: str, D: dict) -> tuple[AcademicDocx, str, list[str]]:
    doc = AcademicDocx(mode=mode, show_page_numbers=True)
    b4, rob4, lat4, mod3, padim3 = D["b4"], D["rob4"], D["lat4"], D["mod3"], D["padim3"]
    inv4, inv2, looo, p28, p27, gam3 = D["inv4"], D["inv2"], D["looo"], D["p28"], D["p27"], D["gam3"]
    da, mpda = D["da"], D["mpda"]

    ms = b4["macro_summary"]
    o24_r18 = ms["Overall_24"]["RI_SpecAD_v4_ResNet18"]
    o24_mn = ms["Overall_24"]["RI_SpecAD_v4_MobileNetV3"]
    o24_wrn = ms["Overall_24"]["Heavy_RISpecAD_v4_WRN50"]
    o24_eb18 = ms["Overall_24"]["Edge_Base_ResNet18"]
    o24_sn = mod3["dimension1_clean_overall24"]["Overall_24"]["SimpleNet_WRN50"]
    o24_ef = mod3["dimension1_clean_overall24"]["Overall_24"]["EfficientAD_S"]
    o24_pc = mod3["dimension1_clean_overall24"]["Overall_24"]["Heavy_PatchCore_WRN50"]
    o24_pd = mod3["dimension1_clean_overall24"]["Overall_24"]["PaDiM_ResNet18"]

    t5_eb = ms["MVTec_Textures_5"]["Edge_Base_ResNet18"]
    t5_v4 = ms["MVTec_Textures_5"]["RI_SpecAD_v4_ResNet18"]
    m15_v4 = ms["MVTec_All_15"]["RI_SpecAD_v4_ResNet18"]
    mp6_eb = ms["MPDD_6"]["Edge_Base_ResNet18"]
    mp6_v4 = ms["MPDD_6"]["RI_SpecAD_v4_ResNet18"]
    r18_o18 = rob4["robustness_macro_18"]["Overall_18"]
    mn_lat = lat4["models"]["RI_SpecAD_v4_MobileNetV3"]
    r18_lat = lat4["models"]["RI_SpecAD_v4_ResNet18"]
    wrn_lat = lat4["models"]["Heavy_RISpecAD_v4_WRN50"]
    sn_lat = mod3["dimension4_efficiency_and_footprint"]["SimpleNet_WRN50"]
    ef_lat = mod3["dimension4_efficiency_and_footprint"]["EfficientAD_S"]
    pd_lat = padim3["padim_resnet18_benchmark"]

    title_en = "Zero-Constant Hypersphere Equipartition and Physics-Gated Spectral-Phase Synergy for Real-Time Edge Optical Surface Anomaly Detection"
    title_zh = "面向实时边缘光学表面异常检测的零常数超球面能量均分与物理门控频空相位协同方法"
    doc.add_title(title_en, title_zh)

    # Abstract (strictly <= 200 words, single unstructured paragraph, zero citations)
    abstract_en = (
        "Automated optical surface inspection requires unsupervised anomaly detectors that stay fast on industrial CPUs "
        "and reliable under specular glare, defocus blur, sensor noise, and part rotation. Modern trained detectors "
        "(SimpleNet, EfficientAD-S) demand 106–264 s of per-category training and execute at only 4.7–4.9 FPS on 8-thread CPUs, "
        "while training-free memory banks suffer dimensional mismatch across heterogeneous surfaces and severe fixed-threshold "
        "false-positive drift under uniform optical degradations. Here we introduce RI-SpecAD v4, a training-free dual-branch "
        "framework requiring zero empirical gating constants and zero extra model weights. First, a leave-one-operator-out "
        "pruned 8-dimensional D4-equivariant optical kernel combines log-homomorphic reflectance, annular Fourier subbands, and "
        "excess-noise regularized phase residuals (7.34×10⁻⁵ worst D4 error; 0.00 test leakage). Second, a closed-form unit-hypersphere "
        "equipartition gate balances spatial and optical energy without labels. Third, a train-calibrated excess-noise guided filter "
        "(100% noise trigger; 0.0%–1.1% clean bypass) pairs with single-image floor calibration to suppress threshold drift. "
        "Across 24 industrial categories (9,240 images), RI-SpecAD v4 reaches 50.42 FPS (MobileNetV3, 4.29 MB) and 29.43 FPS "
        "(ResNet-18, 13.72 MB) with 1.13–2.02 s setup, surpasses SimpleNet and EfficientAD-S across all optical degradations and "
        "4-shot tests, generalizes significantly to unseen OOD noise (p≤0.00475), and cuts defocus/noise fixed-threshold FPR from 78.9%/77.9% to 13.8%/16.9%."
    )
    abstract_zh = (
        "自动化光学表面检测亟需在工业 CPU 上保持高吞吐、且在镜面眩光、离焦模糊、传感器噪声与零件旋转下仍稳健的无监督异常检测方法。"
        "现有需训练现代模型（SimpleNet、EfficientAD-S）单类训练耗时达 106–264 s，在 8 线程 CPU 上仅 4.7–4.9 FPS；而免训练记忆库在异质表面上"
        "面临 8 维与 384 维特征维度失配以及均匀光学退化下的固定阈值误报崩盘。本文提出零经验常数、零额外权重参数的免训练双分支框架 RI-SpecAD v4："
        "首先，经留一算子因果归因精简出 8 维 D4 等变无微分光学核（对数同态反射 + 三环带 FFT + 超额噪声正则纯相位残差，最差 D4 误差 7.34×10⁻⁵，"
        "差分泄漏严格为 0.00）；其次，推导出闭式零常数单位超球面能量均分门控；再次，引入训练底噪门控的保边导向滤波（噪声 100% 触发、洁净 0.0%–1.1% 旁路）"
        "与单图内禀基底自校准。在 24 个工业品类（9,240 张图像）上，RI-SpecAD v4 在 CPU-8T 达到 50.42 FPS（MobileNetV3，4.29 MB）与 29.43 FPS（ResNet-18，13.72 MB），"
        "建库仅 1.13–2.02 s，在全部光学退化与 4-shot 评测中全面超越 SimpleNet 与 EfficientAD-S，在未见 OOD 噪声上显著胜出（p≤0.00475），"
        "并将离焦与噪声下的固定阈值误报率从 78.9%/77.9% 降至 13.8%/16.9%。"
    )
    doc.add_h("Abstract", "摘要", level=1)
    doc.add_body(abstract_en, abstract_zh, indent=0)

    keywords_en = ["Anomaly detection", "Optical surface inspection", "Homomorphic filtering", "Phase-only transform", "Rotation equivariance", "Edge computing"]
    keywords_zh = ["异常检测", "光学表面检测", "同态滤波", "纯相位变换", "旋转等变性", "边缘计算"]
    doc.add_mixed_para(
        [("Keywords: ", True, False, 10.2, None), ("; ".join(keywords_en), False, False, 10.2, None)]
        if mode != "zh"
        else [("关键词：", True, False, 10.2, None), ("；".join(keywords_zh), False, False, 10.2, None)],
        align="left", space_before=30, space_after=120, line=260,
    )

    # 1. Introduction (Strict 3-step gap funnel, sequential [1]..[19])
    doc.add_h("1. Introduction", "1. 引言", level=1)
    doc.add_body(
        "Automated optical surface inspection across textiles, machined metals, precision assemblies, and coated components relies heavily on unsupervised anomaly detection (AD), because manufacturing defects are rare, morphologically diverse, and rarely known in advance [1]. Recent optical metrology studies in this journal have demonstrated the practical value of regional statistical features for micro-component inspection [2], autocorrelation representations for repetitive rail surfaces [3], and multi-parameter optical fusion for coated metallic substrates [4]. Despite strong progress under controlled laboratory illumination, deploying AD on resource-constrained industrial CPUs without task-specific GPU training remains difficult when lighting glare, lens defocus, sensor noise, or arbitrary part orientation occur on the production line.",
        "纺织品、机加工金属件、精密装配体及涂层部件的自动化光学表面检测高度依赖无监督异常检测（AD），因为缺陷样本稀缺、形态多变且难以预先枚举[1]。本刊近期研究已展示了区域统计特征[2]、自相关结构[3]及多光学参数融合[4]在工业表面检测中的价值。然而，在受限工业 CPU 边缘端实现免训练部署，并在镜面眩光、离焦模糊、传感器噪声和任意姿态旋转下保持稳健仍具挑战。",
    )
    doc.add_body(
        "Two dominant AD paradigms illustrate a sharp accuracy–deployment trade-off. Training-free memory-bank detectors such as PatchCore [5] and PaDiM [6] build normal patch references from frozen backbones, yet heavy feature extractors limit CPU throughput and consume tens of megabytes per product category. Discriminative and distillation-based models such as SimpleNet [7] and EfficientAD-S [8] push clean-image accuracy higher, but require minutes of iterative GPU optimization per category, suffer sharp throughput drops on standard CPUs, and degrade steeply under optical perturbations or few-shot regimes. Lightweight frequency- and graph-augmented memory banks—including FR-PatchCore [9], frequency-fused metal AD [10], coreset-compressed PatchCore [11], and GraphCore [12]—improve edge efficiency, yet leave two fundamental bottlenecks unresolved: static concatenation weights cannot adapt automatically between stationary textures and multi-pose rigid parts, and naively matched spatial-vs-optical variances fail due to severe channel-dimensional mismatch (e.g., 8-d optical cues versus 384-d convolutional embeddings).",
        "现有 AD 范式面临显著的精度—部署权衡。以 PatchCore[5] 和 PaDiM[6] 为代表的免训练记忆库依赖重型骨干，受限于 CPU 吞吐与显存占用；以 SimpleNet[7] 和 EfficientAD-S[8] 为代表的需训练强基线虽在洁净图上精度突出，但单类训练耗时达数分钟，且在光学退化与少样本下大幅下滑。轻量化频域与图记忆库方法[9–12]虽提升了效率，却仍未解决两个底层瓶颈：固定融合权重无法在平稳纹理与多姿态刚体间自动适配，且朴素方差匹配会因 8 维光学特征与 384 维空间特征的维度失配而失效。",
    )
    doc.add_body(
        "A second bottleneck arises from optical degradation physics and threshold stability. Log-domain homomorphic filtering [13,14] suppresses slow illumination gradients, while the Phase-Only Transform (PHOT) [15] enhances subtle structural defects against repetitive backgrounds. However, classical surface pipelines routinely retain local finite-difference operators (structure tensor and Laplacian derivatives) that amplify steep specular glare gradients and high-frequency sensor noise, while unregularized PHOT whitens random noise spikes across all frequencies. Moreover, even when an image-level ranking metric (AUROC) remains acceptable under uniform optical shifts such as defocus blur or sensor noise, global raw distance peaks rise uniformly across normal samples, pushing fixed industrial pass/fail thresholds (locked on clean production data) to catastrophic false-positive rates (FPR) exceeding 75%–95%. Combining fast noise estimation [16] and edge-preserving guided filtering [17] with optical highlight physics [18,19] suggests that noise-specific pre-purification and single-image baseline calibration can directly address these failure modes without introducing trainable weights.",
        "第二个瓶颈源于光学退化物理机制与产线固定阈值稳定性。对数同态滤波[13,14]可抑制缓变光照梯度，纯相位变换（PHOT）[15]可凸显周期背景下的微弱缺陷；但传统融合算子通常保留局部有限差分（结构张量与拉普拉斯），从而放大镜面眩光边缘与传感器噪声，且未正则化的 PHOT 会白化高频随机噪点。此外，即使均匀退化下的排序指标（AUROC）尚可，原始异常图极值整体上移也会导致基于洁净数据锁死的固定工业筛选阈值发生误报崩盘（FPR 飙升至 75%–95%）。借助快速噪声估计[16]、导向保边滤波[17]以及高光反射物理[18,19]，可以在零可训练参数前提下从源头修复上述失效。",
    )
    doc.add_body(
        "Here we present RI-SpecAD v4, a training-free, zero-constant edge anomaly detection framework anchored in unit-hypersphere geometry and causal optical operator design. Our primary contributions are fourfold: (1) a leave-one-operator-out (LOOO) pruned 8-dimensional D4-equivariant optical kernel combining log-homomorphic reflectance, circularly symmetric Fourier subbands, and excess-noise regularized phase residuals (EN-PHOT), reaching 7.34×10⁻⁵ worst relative D4 error and exact 0.00 cross-image leakage; (2) a zero-constant unit-hypersphere equipartition gate (Theory_T1) that couples spatial translation stationarity with intra-image directional coherence, resolving the 8-d vs 384-d dimensional mismatch trap refuted experimentally by variance- and nearest-neighbor-matching counter-examples; (3) a zero-weight physics-gated protection pair uniting train-calibrated excess-noise guided filtering (P1_Guided) and single-image floor calibration (Mech C), eliminating threshold-drift FPR collapse on uniform degradations and unseen out-of-distribution (OOD) noise; and (4) a comprehensive four-dimensional evaluation across 24 industrial categories (9,240 images) against PatchCore, PaDiM, SimpleNet, and EfficientAD-S under clean, 5 standard stress, 2 unseen OOD noise, few-shot, and idle CPU-throughput protocols.",
        "本文提出 RI-SpecAD v4——一种基于单位超球面几何与因果光学算子设计的免训练、零经验常数边缘异常检测框架。核心贡献包括四点：（1）经留一算子（LOOO）归因精简的 8 维 D4 等变无微分光学核（对数同态 + 环带 FFT + EN-PHOT），实现 7.34×10⁻⁵ 最差 D4 误差与严格 0.00 跨图泄漏；（2）零常数单位超球面能量均分门控（Theory_T1），融合空间平移平稳性与单图方向相干性，并通过反例证伪 8 维 vs 384 维失配陷阱；（3）零额外参数的物理前置保护组合（训练底噪门控导向滤波 P1_Guided + 单图基底自校准 Mech C），消除均匀退化及未见 OOD 噪声下的固定阈值误报崩盘；（4）在 24 个工业品类（9,240 张图像）上完成对标 PatchCore、PaDiM、SimpleNet 与 EfficientAD-S 的四维全面评测。",
    )

    # 2. Materials and Methods
    doc.add_h("2. Materials and Methods", "2. 材料与方法", level=1)
    doc.add_h("2.1 Benchmark Cohorts, Integrity Audit, and Validation Taxonomy", "2.1 基准数据集、完整性审计与验证层级", level=2)
    doc.add_body(
        "Experiments span three public industrial surface inspection benchmarks totaling 24 categories and 9,240 images: MVTec AD (15 texture and object categories, 5,354 images) [1,20], BTAD (3 industrial RGB product categories, 2,540 images) [21], and MPDD (6 real metal-part categories imaged under complex poses, backgrounds, and reflections, 1,346 images) [22]. Automated PIL decoding and MD5 hashing verify zero corrupt files, 100% one-to-one pixel mask pairing for every defective test image, and zero intra-category train–test duplicate hashes (Table 1). All images are resized bilinearly to 256×256 RGB in [0, 1] without center cropping so peripheral defects remain intact.",
        "实验覆盖 3 个公开工业表面基准共 24 个品类、9,240 张图像：MVTec AD（15 类，5,354 张）[1,20]、BTAD（3 类，2,540 张）[21] 与 MPDD（6 类复杂姿态金属件，1,346 张）[22]。经自动化完整性解码与 MD5 哈希核验，全部数据集均实现 0 损坏文件、100% 像素掩膜一一配对与 0 训练/测试 MD5 重合（表 1）。所有图像统一双线性缩放到 256×256 且不做中心裁剪，以保留边缘缺陷。",
    )
    doc.add_body(
        "To preserve strict evaluation hygiene, three validation tiers are explicitly separated: (i) internal benchmark and mechanistic ablation suites on MVTec AD and BTAD (18 categories, used for LOOO operator pruning and threshold-drift diagnostics); (ii) cross-benchmark industrial metal evaluation on MPDD-6 (explicitly not labeled as a blind zero-touch external cohort, because its early pose-scatter observations motivated adding the intra-image coherence factor); and (iii) strictly untouched, zero-tuning OOD stress evaluations on unseen noise distributions (Gaussian σ=0.06 and mixed Poisson–Gaussian shot/read noise), evaluated once without modifying any hyperparameter or code path.",
        "为确保评估层级清晰诚实，本文严格区分三类验证：（i）MVTec AD 与 BTAD（18 类）上的内部基准与机制消融；（ii）MPDD-6 上的跨数据集真实金属表面验证（因早期姿态散度观测启发了单图相干因子设计，不将其误标为零接触盲测外部队列）；（iii）严格零调参、零触碰的未见 OOD 噪声压力测试（高斯 σ=0.06 与泊松—高斯混合噪声）。",
    )

    # Table 1: Dataset Provenance (dynamically built from dataset_audit.json & mpdd_dataset_audit.json)
    m_da, b_da = da["mvtec_ad"], da["btad"]
    t1_rows = [
        ["MVTec AD [1,20]", str(m_da["num_categories"]), str(m_da["total_train"]), str(m_da["total_test_good"]), str(m_da["total_test_defect"]), str(m_da["total_images"]), "0 / 0", "Internal benchmark"],
        ["BTAD [21]", str(b_da["num_categories"]), str(b_da["total_train"]), str(b_da["total_test_good"]), str(b_da["total_test_defect"]), str(b_da["total_images"]), "0 / 0", "Internal benchmark"],
        ["MPDD [22]", str(mpda["num_categories"]), str(mpda["total_train_images"]), str(mpda["total_test_good"]), str(mpda["total_test_anom"]), str(mpda["total_images"]), "0 / 0", "Cross-benchmark metal"],
        ["Total", str(m_da["num_categories"] + b_da["num_categories"] + mpda["num_categories"]),
         str(m_da["total_train"] + b_da["total_train"] + mpda["total_train_images"]),
         str(m_da["total_test_good"] + b_da["total_test_good"] + mpda["total_test_good"]),
         str(m_da["total_test_defect"] + b_da["total_test_defect"] + mpda["total_test_anom"]),
         str(m_da["total_images"] + b_da["total_images"] + mpda["total_images"]), "0 / 0", "256×256, no crop"],
    ]
    doc.add_table(
        ["Dataset", "Cats", "Train OK", "Test OK", "Test Defect", "Total", "Corrupt / MD5", "Validation Role"],
        t1_rows, [1520, 560, 860, 820, 980, 760, 1260, 2600],
        en_title="Table 1. Audited industrial optical surface inspection cohorts (all splits verified 100% mask-paired).",
        zh_title="表 1. 经审计的工业光学表面检测数据集队列（全部划分 100% 掩膜配对）。",
        bold_rows={3}, font_pt=8.1,
    )

    # 2.2 Architecture & Equations (1)-(14)
    doc.add_h("2.2 RI-SpecAD v4 Mathematical Formulation", "2.2 RI-SpecAD v4 数学建模", level=2)
    doc.add_body(
        "Fig. 1 summarizes the training-free RI-SpecAD v4 pipeline. Given a single RGB frame I ∈ [0, 1]^(3×256×256), processing is strictly intra-image with zero cross-image batch statistics. Each image first passes through Module P1_Guided, then branches simultaneously into a frozen convolutional spatial extractor—ResNet-18 [23] (2.78M parameters, 384-d), MobileNetV3-Small [24] (0.93M, 72-d), or WideResNet-50-2 [25] (24.86M, 1536-d), all initialized from ImageNet-1K [26] using layer2 and layer3 features pooled to a 32×32 grid—and a zero-parameter 8-d D4-equivariant optical kernel. Features fuse inside a single unit hypersphere governed by the zero-constant Theory_T1 gate and score against a 2,048-prototype greedy k-center coreset [27].",
        "图 1 展示了免训练 RI-SpecAD v4 的总体流程。单张 256×256 RGB 图像严格按单图独立推理（零批统计），首先经过 P1_Guided 超额噪声门控净化模块，随后并行进入冻结卷积骨干（ResNet-18[23]、MobileNetV3-Small[24] 或 WideResNet-50-2[25]，均取 ImageNet-1K[26] 预训练的 layer2+layer3 汇聚至 32×32 网格）与零参数 8 维 D4 等变光学核，最终在 Theory_T1 零常数门控约束下于单一单位超球面内融合，并与 2,048 个贪婪 k-center 核心集[27]原型匹配。",
    )
    doc.add_image(
        FIG_DIR / "Fig1_RISpecAD_v4_Architecture.png", width_in=6.5,
        en_lbl="Fig. 1.",
        en_cap="Complete RI-SpecAD v4 training-free pipeline integrating train-calibrated excess-noise guided purification (P1_Guided), the LOOO-pruned 8-d D4-equivariant optical kernel (Log-Homo + 3-Band Annular FFT + EN-PHOT), the zero-constant unit-hypersphere equipartition gate (Theory_T1), and dual scoring outputs (score_sm with 256×256 map and Mech C fixed-threshold score_cal).",
        zh_lbl="图 1.",
        zh_cap="RI-SpecAD v4 免训练总体架构，集成训练底噪门控导向净化（P1_Guided）、经 LOOO 精简的 8 维 D4 等变光学核、零常数单位超球面能量均分门控（Theory_T1）及双口径异常输出。",
    )

    doc.add_h("2.2.1 Excess-Noise Adaptive Guided Purification (Module P1_Guided)", "2.2.1 超额噪声自适应导向净化（P1_Guided）", level=3)
    doc.add_body(
        "On luminance L = 0.299R + 0.587G + 0.114B, noise standard deviation is estimated per frame using the D4-invariant interior Immerkær Laplacian estimator [16] with kernel K_imm = [[1, -2, 1], [-2, 4, -2], [1, -2, 1]]:",
        "在亮度通道 L = 0.299R + 0.587G + 0.114B 上，利用 D4 不变的 Immerkær 算子[16]（卷积核 K_imm = [[1, -2, 1], [-2, 4, -2], [1, -2, 1]]）进行单图噪声标准差估计：",
    )
    doc.add_equation(
        "σ_pix(I) = median(|K_imm * L|) / (0.6745 · 6)", 1,
        omml_lines=[
            m_sub(m_r("σ"), m_r("pix", True)) + m_del(m_r("I")) + m_r(" = ", True)
            + m_frac(
                m_r("median", True) + m_del(m_del(m_sub(m_r("K"), m_r("imm", True)) + m_r(" * ", True) + m_r("L"), "|", "|")),
                m_r("0.6745 · 6", True),
            )
        ],
    )
    doc.add_body(
        "A clean-frame noise ceiling σ_base,pix^(c) is recorded strictly as the 95th percentile of σ_pix(I) across the normal training set of category c. During inference, excess noise variance is computed relative to this category floor with safety multiplier κ = 1.25:",
        "仅在品类 c 的正常训练集上取 95% 分位作为洁净噪声底限 σ_base,pix^(c)。推理阶段按安全系数 κ = 1.25 计算超额噪声方差：",
    )
    doc.add_equation(
        "σ_ex²(I) = max(0, σ_pix(I)² − (κ · σ_base,pix^(c))²)", 2,
        omml_lines=[
            m_subsup(m_r("σ"), m_r("ex", True), m_r("2", True)) + m_del(m_r("I")) + m_r(" = ", True)
            + m_r("max", True) + m_del(
                m_r("0, ", True)
                + m_sup(m_sub(m_r("σ"), m_r("pix", True)) + m_del(m_r("I")), m_r("2", True))
                + m_r(" − ", True)
                + m_sup(
                    m_del(m_r("κ") + m_r(" · ", True) + m_subsup(m_r("σ"), m_r("base,pix", True), m_del(m_r("c")))),
                    m_r("2", True),
                )
            )
        ],
    )
    doc.add_body(
        "When σ_ex²(I) = 0, P1_Guided executes a zero-copy identity bypass, preserving clean images bitwise identically. When triggered (σ_ex²(I) > 0), a reflect-padded 5×5 self-guided edge-preserving filter [17] with noise-calibrated regularization ε = 2σ_ex² suppresses sensor noise without blurring structural edges:",
        "当 σ_ex²(I) = 0 时，P1_Guided 直接执行零拷贝恒等旁路；仅当触发时，启用噪声标定正则 ε = 2σ_ex² 的 5×5 反射填充自导向保边滤波[17]：",
    )
    doc.add_equation(
        "I_pur = clip(Box₅(a) ⊙ I + Box₅(b), 0, 1)\n"
        "a = Var₅(I) / (Var₅(I) + 2σ_ex² + 10⁻⁸),    b = (1 − a) ⊙ Mean₅(I)", 3,
        omml_lines=[
            m_sub(m_r("I"), m_r("pur", True)) + m_r(" = ", True) + m_r("clip", True)
            + m_del(
                m_sub(m_r("Box", True), m_r("5", True)) + m_del(m_r("a")) + m_r(" ⊙ ", True) + m_r("I")
                + m_r(" + ", True) + m_sub(m_r("Box", True), m_r("5", True)) + m_del(m_r("b"))
                + m_r(", 0, 1", True)
            ),
            m_r("a") + m_r(" = ", True) + m_frac(
                m_sub(m_r("Var", True), m_r("5", True)) + m_del(m_r("I")),
                m_sub(m_r("Var", True), m_r("5", True)) + m_del(m_r("I"))
                + m_r(" + 2", True) + m_subsup(m_r("σ"), m_r("ex", True), m_r("2", True))
                + m_r(" + ", True) + m_sup(m_r("10", True), m_r("−8", True)),
            )
            + m_r(",    ", True) + m_r("b") + m_r(" = ", True)
            + m_del(m_r("1 − ", True) + m_r("a")) + m_r(" ⊙ ", True)
            + m_sub(m_r("Mean", True), m_r("5", True)) + m_del(m_r("I")),
        ],
    )
    doc.add_body(
        "where Mean₅, Var₅, and Box₅ denote reflect-padded 5×5 mean and variance filters, ensuring strict D4 equivariance and zero batch coupling.",
        "其中 Mean₅、Var₅ 与 Box₅ 为反射填充 5×5 均值与方差算子，保证严格 D4 等变性与零批耦合。",
    )

    doc.add_h("2.2.2 LOOO-Pruned 8-d D4-Equivariant Optical Kernel and EN-PHOT", "2.2.2 经 LOOO 精简的 8 维 D4 等变光学核与 EN-PHOT", level=3)
    doc.add_body(
        "Guided by our LOOO causal attribution (Section 3.4), local finite-difference operators (structure tensor and Laplacian) are removed. From luminance L_p of I_pur, log-domain homomorphic reflectance separation removes slow multiplicative illumination variations [13]:",
        "依据 LOOO 因果故障归因（第 3.4 节），移除局部有限差分算子（结构张量与拉普拉斯）。在 I_pur 的亮度通道 L_p 上执行对数同态光照—反射分离[13]：",
    )
    doc.add_equation(
        "R = log(L_p + 10⁻³) − G₂₁,₅ * log(L_p + 10⁻³)", 4,
        omml_lines=[
            m_r("R") + m_r(" = ", True) + m_r("log", True)
            + m_del(m_sub(m_r("L"), m_r("p")) + m_r(" + ", True) + m_sup(m_r("10", True), m_r("−3", True)))
            + m_r(" − ", True) + m_sub(m_r("G"), m_r("21,5", True)) + m_r(" * ", True) + m_r("log", True)
            + m_del(m_sub(m_r("L"), m_r("p")) + m_r(" + ", True) + m_sup(m_r("10", True), m_r("−3", True)))
        ],
    )
    doc.add_body(
        "where G₂₁,₅ is a 21×21 reflect-padded Gaussian kernel (σ = 5.0). Let F = RFFT2(R) denote the orthonormal 2D real Fourier transform and r(u, v) = √(u² + v²) the normalized radial frequency. Three isotropic annular filters extract multi-scale periodic and fine-scratch bands:",
        "其中 G₂₁,₅ 为 21×21 反射填充高斯核（σ = 5.0），F = RFFT2(R) 为正交二维实傅里叶变换，r(u, v) 为归一化径向频率。三个各向同性环带滤波器定义如下：",
    )
    doc.add_equation(
        "W_lm(r) = exp(−(r − 0.09)² / (2·0.04²)),    W_mh(r) = exp(−(r − 0.18)² / (2·0.06²))\n"
        "W_hi(r) = 1 − exp(−r² / (2·0.22²))", 5,
        omml_lines=[
            m_sub(m_r("W"), m_r("lm", True)) + m_del(m_r("r")) + m_r(" = ", True) + m_r("exp", True)
            + m_del(
                m_r("−", True) + m_frac(
                    m_sup(m_del(m_r("r") + m_r(" − 0.09", True)), m_r("2", True)),
                    m_r("2 · ", True) + m_sup(m_r("0.04", True), m_r("2", True)),
                )
            )
            + m_r(",    ", True)
            + m_sub(m_r("W"), m_r("mh", True)) + m_del(m_r("r")) + m_r(" = ", True) + m_r("exp", True)
            + m_del(
                m_r("−", True) + m_frac(
                    m_sup(m_del(m_r("r") + m_r(" − 0.18", True)), m_r("2", True)),
                    m_r("2 · ", True) + m_sup(m_r("0.06", True), m_r("2", True)),
                )
            ),
            m_sub(m_r("W"), m_r("hi", True)) + m_del(m_r("r")) + m_r(" = 1 − ", True) + m_r("exp", True)
            + m_del(
                m_r("−", True) + m_frac(
                    m_sup(m_r("r"), m_r("2", True)),
                    m_r("2 · ", True) + m_sup(m_r("0.22", True), m_r("2", True)),
                )
            ),
        ],
    )
    doc.add_body(
        "To retain defect-revealing phase residuals [15] without amplifying sensor noise spikes, the excess-noise regularized phase-only spectrum (EN-PHOT) damps low-SNR frequency bins using the homomorphic-domain Immerkær noise estimate σ_R(R) referenced against the category's clean training 90th-percentile floor σ_base,c:",
        "为保留相位缺陷残差[15]并避免放大高频噪声尖峰，超额噪声正则纯相位谱（EN-PHOT）以品类正常训练集 90% 分位 σ_base,c 为底限对低信噪比频点进行阻尼：",
    )
    doc.add_equation(
        "F_ph = F / √(|F|² + γ · max(0, σ_R(R)² − σ_base,c²) + 10⁻¹²),   γ = 4.0", 6,
        omml_lines=[
            m_sub(m_r("F"), m_r("ph", True)) + m_r(" = ", True)
            + m_frac(
                m_r("F"),
                m_rad(
                    m_sup(m_del(m_r("F"), "|", "|"), m_r("2", True))
                    + m_r(" + ", True) + m_r("γ") + m_r(" · ", True) + m_r("max", True)
                    + m_del(
                        m_r("0, ", True)
                        + m_sup(m_sub(m_r("σ"), m_r("R")) + m_del(m_r("R")), m_r("2", True))
                        + m_r(" − ", True) + m_subsup(m_r("σ"), m_r("base,", True) + m_r("c"), m_r("2", True))
                    )
                    + m_r(" + ", True) + m_sup(m_r("10", True), m_r("−12", True))
                ),
            )
            + m_r(",    ", True) + m_r("γ") + m_r(" = 4.0", True)
        ],
    )
    doc.add_body(
        "Four non-negative spatial magnitude maps [|IRFFT2(F·W_lm)|, |IRFFT2(F·W_mh)|, |IRFFT2(F·W_hi)|, |IRFFT2(F_ph·W_hi)|] are robustly normalized per image and per channel via median/MAD standardization (clamped to [−5, 15]), pooled over 8×8 cells by both average and max pooling (yielding 8 channels aligned to the 32×32 grid), smoothed with a 3×3 average filter, and L2-normalized per patch to produce f̂_opt(y, x) ∈ S⁷.",
        "四个非负幅值图经单图分通道中位数/MAD 标准化（截断至 [−5, 15]）、8×8 网格均值与最大池化（得 8 通道 32×32 特征）、3×3 平滑与逐块 L2 归一化，得到单位球面光学特征 f̂_opt(y, x) ∈ S⁷。",
    )

    doc.add_h("2.2.3 Zero-Constant Hypersphere Equipartition Gate (Theory_T1)", "2.2.3 零常数单位超球面能量均分门控（Theory_T1）", level=3)
    doc.add_body(
        "Let f̂_sp ∈ ℝ^(N×C_s×32×32) denote unit-L2-normalized spatial backbone features computed strictly on the N normal training images of category c. Spatial translation stationarity S_sp measures the fraction of total patch variance not explained by fixed positional mean structure (with Bessel scaling for 2 ≤ N < 20):",
        "设 f̂_sp 为品类 c 的 N 张正常训练图提取的逐块单位 L2 空间特征。空间平移平稳性 S_sp 衡量非固定位置均值所能解释的总方差占比（2 ≤ N < 20 时施加贝塞尔修正）：",
    )
    doc.add_equation(
        "S_sp = clip(1 − Var_{y,x}(E_N[f̂_sp]) / (Var_{N,y,x}(f̂_sp) + 10⁻¹²), 0, 1)", 7,
        omml_lines=[
            m_sub(m_r("S"), m_r("sp", True)) + m_r(" = ", True) + m_r("clip", True)
            + m_del(
                m_r("1 − ", True) + m_frac(
                    m_sub(m_r("Var", True), m_r("y") + m_r(",", True) + m_r("x"))
                    + m_del(m_sub(m_r("𝔼", True), m_r("N")) + m_del(m_sub(m_acc(m_r("f"), "\u0302"), m_r("sp", True)), "[", "]")),
                    m_sub(m_r("Var", True), m_r("N") + m_r(",", True) + m_r("y") + m_r(",", True) + m_r("x"))
                    + m_del(m_sub(m_acc(m_r("f"), "\u0302"), m_r("sp", True)))
                    + m_r(" + ", True) + m_sup(m_r("10", True), m_r("−12", True)),
                )
                + m_r(", 0, 1", True)
            )
        ],
    )
    doc.add_body(
        "Because S_sp alone conflates stationary textures with multi-pose rigid parts whose spatial templates shift across training views (e.g., screws and metal brackets), we pair it with D4-invariant intra-image directional coherence energy H_intra:",
        "由于 S_sp 会混淆真实平稳纹理与多姿态刚体位移散度，本文引入 D4 不变的单图方向相干能量 H_intra：",
    )
    doc.add_equation(
        "H_intra = E_N[ || E_{y,x}[f̂_sp,n] ||₂² ] ∈ [0, 1]", 8,
        omml_lines=[
            m_sub(m_r("H"), m_r("intra", True)) + m_r(" = ", True)
            + m_sub(m_r("𝔼", True), m_r("N"))
            + m_del(
                m_subsup(
                    m_del(
                        m_sub(m_r("𝔼", True), m_r("y") + m_r(",", True) + m_r("x"))
                        + m_del(m_sub(m_acc(m_r("f"), "\u0302"), m_r("sp,", True) + m_r("n")), "[", "]"),
                        "‖", "‖",
                    ),
                    m_r("2", True), m_r("2", True),
                ),
                "[", "]",
            )
            + m_r(" ∈ [0, 1]", True)
        ],
    )
    doc.add_body(
        "Textures exhibit aligned local descriptors across positions within one image (high H_intra), whereas multi-pose rigid objects contain diverse edges and backgrounds that partially cancel (lower H_intra). Define effective category stationarity ρ_c = S_sp · H_intra ∈ [0, 1]. Inside a single unit hypersphere concatenation z̃ = L2([f̂_sp, √α_c · f̂_opt]), the optical energy share is w_c = α_c / (1 + α_c). Because both f̂_sp and f̂_opt are already unit-norm (||f̂_sp||₂ = ||f̂_opt||₂ = 1), equal energy allocation represents the maximum-entropy balance limit (w_max = 1/2) for a maximally stationary texture (ρ_c → 1), while vanishing quadratically (amplitude-linearly, √w_c ∝ ρ_c) as ρ_c → 0. Setting w_c = ½ ρ_c² yields the closed-form, zero-constant equipartition gate (Theory_T1):",
        "平稳纹理单图内局部描述子高度一致（H_intra 高），而多姿态刚体包含异质背景与边缘（H_intra 较低）。令有效平稳度 ρ_c = S_sp · H_intra。在单位球拼接 z̃ = L2([f̂_sp, √α_c · f̂_opt]) 中，光学分支能量占比为 w_c = α_c / (1 + α_c)。由于两分支均已单位化，等能量均分（w_max = 1/2）是 ρ_c → 1 时的最大熵上界，且令振幅随 ρ_c 线性缩放（w_c = ½ ρ_c²），即得无经验常数的闭式均分门控 Theory_T1：",
    )
    doc.add_equation(
        "ρ_c = S_sp · H_intra,     w_c = α_c* / (1 + α_c*) = ½ ρ_c²   ⇒   α_c* = ρ_c² / (2 − ρ_c²)", 9,
        omml_lines=[
            m_sub(m_r("ρ"), m_r("c")) + m_r(" = ", True) + m_sub(m_r("S"), m_r("sp", True))
            + m_r(" · ", True) + m_sub(m_r("H"), m_r("intra", True)) + m_r(",    ", True)
            + m_sub(m_r("w"), m_r("c")) + m_r(" = ", True)
            + m_frac(m_subsup(m_r("α"), m_r("c"), m_r("*", True)), m_r("1 + ", True) + m_subsup(m_r("α"), m_r("c"), m_r("*", True)))
            + m_r(" = ", True) + m_frac(m_r("1", True), m_r("2", True)) + m_subsup(m_r("ρ"), m_r("c"), m_r("2", True))
            + m_r("   ⇒   ", True) + m_subsup(m_r("α"), m_r("c"), m_r("*", True)) + m_r(" = ", True)
            + m_frac(m_subsup(m_r("ρ"), m_r("c"), m_r("2", True)), m_r("2 − ", True) + m_subsup(m_r("ρ"), m_r("c"), m_r("2", True)))
        ],
    )
    doc.add_equation(
        "z̃(y, x) = [ (1 / √(1 + α_c*)) f̂_sp(y, x),   (√α_c* / √(1 + α_c*)) f̂_opt(y, x) ]", 10,
        omml_lines=[
            m_acc(m_r("z"), "\u0303") + m_del(m_r("y") + m_r(", ", True) + m_r("x")) + m_r(" = ", True)
            + m_del(
                m_frac(m_r("1", True), m_rad(m_r("1 + ", True) + m_subsup(m_r("α"), m_r("c"), m_r("*", True))))
                + m_sub(m_acc(m_r("f"), "\u0302"), m_r("sp", True)) + m_del(m_r("y") + m_r(", ", True) + m_r("x"))
                + m_r(",   ", True)
                + m_frac(m_rad(m_subsup(m_r("α"), m_r("c"), m_r("*", True))), m_rad(m_r("1 + ", True) + m_subsup(m_r("α"), m_r("c"), m_r("*", True))))
                + m_sub(m_acc(m_r("f"), "\u0302"), m_r("opt", True)) + m_del(m_r("y") + m_r(", ", True) + m_r("x")),
                "[", "]",
            )
        ],
    )
    doc.add_body(
        "Notably, Theory_T1 depends on zero empirical fitting constants (replacing heuristic 0.60 scaling). For 1-shot regimes (N < 2), α_c* defaults to a neutral prior of 0.25. Crucially, Eq. (10) never attempts to match per-channel variances or nearest-neighbor distances between 8-d and 384-d branches, avoiding the dimensional mismatch failure demonstrated in Section 3.1.",
        "Theory_T1 不含任何经验拟合常数（1-shot 下取中性先验 0.25），且完全避免了 8 维与 384 维分支间方差/近邻距离匹配导致的维度失配陷阱。",
    )

    doc.add_h("2.2.4 Coreset Memory Bank and Dual-Mode Scoring (Mech C)", "2.2.4 核心集记忆库与双口径评分（Mech C）", level=3)
    doc.add_body(
        "From all normal training patches {z̃}, greedy k-center subsampling [27] selects M = 2,048 prototypes forming bank B_c ∈ ℝ^(M×(C_s+8)) (3.062 MB for ResNet-18, 0.625 MB for MobileNetV3-Small, 12.062 MB for WRN50). For each test patch z̃_u, the nearest-prototype Euclidean distance computed via precomputed matrix-multiplication GEMM forms the raw 32×32 distance field D₃₂:",
        "使用贪婪 k-center 采样[27]从正常训练集提取 M = 2,048 个原型构成内存库 B_c（ResNet-18 仅 3.062 MB，MobileNetV3 仅 0.625 MB）。测试阶段通过预计算 GEMM 矩阵展开求取 32×32 最近邻距离场 D₃₂：",
    )
    doc.add_equation(
        "D₃₂(y, x) = min_{m ∈ B_c} √( max(0, ||z̃(y, x)||₂² + ||m||₂² − 2 z̃(y, x)ᵀ m) )", 11,
        omml_lines=[
            m_sub(m_r("D"), m_r("32", True)) + m_del(m_r("y") + m_r(", ", True) + m_r("x")) + m_r(" = ", True)
            + m_lim(m_r("min", True), m_r("m") + m_r(" ∈ ", True) + m_sub(m_r("B"), m_r("c")))
            + m_rad(
                m_r("max", True) + m_del(
                    m_r("0, ", True)
                    + m_subsup(m_del(m_acc(m_r("z"), "\u0303") + m_del(m_r("y") + m_r(", ", True) + m_r("x")), "‖", "‖"), m_r("2", True), m_r("2", True))
                    + m_r(" + ", True)
                    + m_subsup(m_del(m_r("m"), "‖", "‖"), m_r("2", True), m_r("2", True))
                    + m_r(" − 2", True)
                    + m_sup(m_acc(m_r("z"), "\u0303"), m_r("⊤", True))
                    + m_del(m_r("y") + m_r(", ", True) + m_r("x")) + m_r("m")
                )
            )
        ],
    )
    doc.add_body(
        "The full-resolution anomaly map M₂₅₆ and standard smoothed peak score (score_sm) follow bilinear upsampling and reflect-padded 15×15 Gaussian smoothing (σ = 4.0):",
        "经双线性上采样与 15×15 反射高斯平滑（σ = 4.0）得到像素定位图 M₂₅₆ 与标准平滑极值分 score_sm：",
    )
    doc.add_equation(
        "M₂₅₆ = G₁₅,₄ * Upsample₂₅₆(D₃₂),     score_sm = max_{y,x} M₂₅₆(y, x)", 12,
        omml_lines=[
            m_sub(m_r("M"), m_r("256", True)) + m_r(" = ", True) + m_sub(m_r("G"), m_r("15,4", True))
            + m_r(" * ", True) + m_sub(m_r("Upsample", True), m_r("256", True)) + m_del(m_sub(m_r("D"), m_r("32", True)))
            + m_r(",    ", True)
            + m_sub(m_r("score", True), m_r("sm", True)) + m_r(" = ", True)
            + m_lim(m_r("max", True), m_r("y") + m_r(",", True) + m_r("x"))
            + m_sub(m_r("M"), m_r("256", True)) + m_del(m_r("y") + m_r(", ", True) + m_r("x"))
        ],
    )
    doc.add_body(
        "To eliminate fixed-threshold false-positive drift caused by uniform background distance elevation under blur or noise, Mechanism C (raw32_sub_p25) subtracts the single-image 25th-percentile intrinsic floor directly on D₃₂:",
        "为消除模糊或噪声导致正常背景距离整体抬升引发的固定阈值误报漂移，机制 C（raw32_sub_p25）在单图 D₃₂ 上扣除 25% 分位内禀基底：",
    )
    doc.add_equation(
        "score_cal = max_{y,x} D₃₂(y, x) − Q₂₅(D₃₂)", 13,
        omml_lines=[
            m_sub(m_r("score", True), m_r("cal", True)) + m_r(" = ", True)
            + m_lim(m_r("max", True), m_r("y") + m_r(",", True) + m_r("x"))
            + m_sub(m_r("D"), m_r("32", True)) + m_del(m_r("y") + m_r(", ", True) + m_r("x"))
            + m_r(" − ", True) + m_sub(m_r("Q"), m_r("25", True)) + m_del(m_sub(m_r("D"), m_r("32", True)))
        ],
    )
    doc.add_body(
        "Both outputs incur zero extra model parameters and zero batch statistics; score_cal serves fixed-threshold production screening under uniform degradations, whereas score_sm serves unconstrained-pose image ranking and pixel localization.",
        "两种输出均零额外权重且零批统计：score_cal 专为均匀光学退化下的固定阈值筛选服务，score_sm 适用于非约束姿态绝对排序与像素定位。",
    )

    # 2.3 Evaluation Protocol & Baselines
    doc.add_h("2.3 Experimental Protocol, Baselines, and Statistical Auditing", "2.3 实验协议、对比基线与统计审计", level=2)
    doc.add_body(
        "We compare RI-SpecAD v4 against frozen Spatial-Only baselines (Edge_Base ResNet-18/MobileNetV3, Heavy PatchCore WRN50 [5]), training-free PaDiM (ResNet-18) [6], legacy unpruned variants, and two official modern trained baselines: SimpleNet (WRN50, 160 epochs, bfloat16 AMP) [7] and EfficientAD-S (PDN-Small teacher–student–autoencoder, unified 10,000 steps verified against 20,000-step convergence) [8]. All methods share identical 256×256 BILINEAR preprocessing and exact metric implementations: Image-AUROC (I-AUC), Pixel-AUROC (P-AUC), Pixel-AP (P-AP), and AUPRO@30%. Statistical significance uses two-sided paired Wilcoxon signed-rank tests [28], 3-seed stability (seeds 42, 100, 2026), and 200-permutation Y-scrambling null testing (minimum p = 1/201 = 0.00498). Degradation stress tests evaluate clean, specular_glare, defocus_blur, inplane_rot90 (with train-only 4-rotation bank augmentation RotAug), sensor_noise (σ=0.04), and two untouched OOD noises (Gaussian σ=0.06 and mixed Poisson λ=35 plus Gaussian σ=0.025). Operational threshold drift locks each category's clean-normal 95th-percentile threshold Tc and reports true degraded FPR and FNR across all conditions. Idle single-image GPU (RTX 4070 Laptop 8 GB), CPU-8T, and CPU-1T (Ryzen 7 7745HX) latencies and FP32 serialized deployment sizes are measured under verified thermal-idle conditions with explicit warm-up and CUDA synchronization.",
        "对比基线涵盖纯空间记忆库（ResNet-18/MobileNetV3 Edge_Base、Heavy PatchCore WRN50[5]）、PaDiM[6]、未精简旧版，以及两大现代需训练强基线 SimpleNet[7]（160 轮）与 EfficientAD-S[8]（10,000 步）。全部模型严格共享 256×256 无裁剪预处理与同一套 I-AUC、P-AUC、P-AP、AUPRO@30% 计算口径。统计审计包含配对 Wilcoxon 检验[28]、3 种子稳定性（42/100/2026）与 200 次 Y-Scrambling 置换检验。鲁棒性评测覆盖 5 项标准工况与 2 项未见 OOD 噪声，并按洁净正常样本 95% 分位锁死固定阈值 Tc 统计真实 FPR/FNR。测速在纯净空闲态下经充分预热与 CUDA 同步完成。",
    )

    # 3. Results
    doc.add_h("3. Results", "3. 实验结果", level=1)

    # 3.1 Equivariance, Zero Leakage & Theory_T1
    doc.add_h("3.1 Exact D4 Equivariance, Zero Leakage, and Zero-Constant Gating Verification", "3.1 D4 等变性、零泄漏与零常数门控验证", level=2)
    d4 = inv4["d4_audit"]
    lp = inv4["differential_leakage_probe"]
    r18_p28 = p28["part1a_clean24_three_backbones"]["by_backbone"]["resnet18"]["macro_summary"]["Overall_24"]
    doc.add_body(
        f"Across all 24 categories, Theory_T1 automatically separates stationary periodic textures (e.g., grid α*=0.361, tile 0.253, wood 0.253) from anchored rigid objects (bottle 0.000, capsule 0.002, btad/01 0.001) and attenuates multi-pose metal parts via H_intra (bracket_black 0.064, bracket_brown 0.032) without any label or tuned constant (Fig. 2a). On Overall-24 Clean (ResNet-18), Theory_T1 attains {r18_p28['Theory_T1']['image_auroc']:.2f}% I-AUROC—closely matching the empirical 0.60 constant ({r18_p28['v3_emp_060_ref']['image_auroc']:.2f}%) and outperforming Edge Base ({r18_p28['Edge_Base_ref']['image_auroc']:.2f}%)—while two naive variance- and distance-matching rules suffer severe dimensional-mismatch collapse (VarMatch: {r18_p28['Counter_VarMatch']['image_auroc']:.2f}%, −2.19 pp; NNMatch: {r18_p28['Counter_NNMatch']['image_auroc']:.2f}%, −16.75 pp; Fig. 2b). On 20 real MVTec screw images across all 7 non-identity D4 transforms, the v4 optical kernel cuts worst relative L2 error from {inv2['rotation_equivariance']['v1_cartesian']['per_d4']['rot_90']['rel_l2_err']:.6f} (Cartesian v1) to {d4['opt_worst_rel_l2_err']:.2e} (patch cosine 1.000000), P1_Guided achieves {d4['p1_guided_worst_rel_l2_err']:.2e}, and Mech C yields exact {d4['mechc_raw32_p25_max_abs_diff']:.1f} error (Fig. 2c). Full-pipeline differential probing produces exact {lp['max_diff_other_test_scores_sm']:.1f} perturbation across σ_base,pix, σ_base,c, S_sp, H_intra, α_c*, memory banks, and unperturbed test scores/maps (passed = True).",
        f"在全部 24 类上，Theory_T1 在零标签、零经验常数下自动将平稳纹理与固定刚体及多姿态金属件拉开（图 2a）。在 Overall-24 Clean（ResNet-18）上，Theory_T1 达 {r18_p28['Theory_T1']['image_auroc']:.2f}%，与经验常数 0.60（{r18_p28['v3_emp_060_ref']['image_auroc']:.2f}%）持平且优于 Edge Base（{r18_p28['Edge_Base_ref']['image_auroc']:.2f}%）；而朴素方差/近邻匹配反例（VarMatch：{r18_p28['Counter_VarMatch']['image_auroc']:.2f}%；NNMatch：{r18_p28['Counter_NNMatch']['image_auroc']:.2f}%）因 8 维与 384 维失配而严重塌陷（图 2b）。在 7 种非恒等 D4 变换下，光学核最差相对 L2 误差降至 {d4['opt_worst_rel_l2_err']:.2e}，P1_Guided 为 {d4['p1_guided_worst_rel_l2_err']:.2e}，Mech C 为严格 0.0（图 2c）；差分探针全部非扰动项偏移均为 0.0。",
    )
    doc.add_image(
        FIG_DIR / "Fig2_Hypersphere_Theory_and_Equivariance.png", width_in=6.5,
        en_lbl="Fig. 2.",
        en_cap="(a) Closed-form Theory_T1 optical energy share w_c = ½ρ_c² across all 24 categories. (b) Refutation of 8-d vs 384-d variance/distance matching on Overall-24 Clean (ResNet-18). (c) Full 7-element D4 equivariance errors (log scale) comparing Cartesian v1 against v4 optical, P1_Guided, and Mech C.",
        zh_lbl="图 2.",
        zh_cap="（a）24 类上的零常数 Theory_T1 光学能量占比分布；（b）8 维与 384 维维度失配反例实证；（c）7 种非恒等 D4 变换下的等变误差对数对比。",
    )

    # 3.2 Overall-24 Clean Benchmarks & Pareto Efficiency
    doc.add_h("3.2 Overall-24 Clean Benchmarks, Stability, and Edge Efficiency", "3.2 Overall-24 洁净基准、稳定性与边缘效率", level=2)
    doc.add_body(
        f"Across all 24 industrial categories (Table 2), RI-SpecAD v4 improves consistently over its frozen spatial counterparts across three backbones and lifts MVTec Textures-5 Pixel-AP unanimously (5/5 wins on ResNet-18: {t5_eb['pixel_ap']:.2f}%→{t5_v4['pixel_ap']:.2f}%, I-AUROC {t5_eb['image_auroc']:.2f}%→{t5_v4['image_auroc']:.2f}%, AUPRO {t5_eb['aupro_30']:.2f}%→{t5_v4['aupro_30']:.2f}%). On Overall-18, RI-SpecAD v4 (MobileNetV3-Small) significantly increases Pixel-AP over Edge Base (+0.56%, Wilcoxon p=0.01472, 13W/2T/3L). Across Overall-24, RI-SpecAD v4 (ResNet-18) achieves {o24_r18['image_auroc']:.2f}% I-AUROC and {o24_r18['aupro_30']:.2f}% AUPRO, surpassing Heavy PatchCore WRN50 ({o24_pc['image_auroc']:.2f}% / {o24_pc['aupro_30']:.2f}%) and PaDiM ({o24_pd['image_auroc']:.2f}% / {o24_pd['aupro_30']:.2f}%) at a fraction of their compute footprint. Multi-seed stability (seeds 42, 100, 2026) confirms tight variance: Overall-24 R18 yields 94.27±0.19% I_sm and 87.46±0.37% AUPRO (MNv3: 90.46±0.16% / 85.74±0.39%), while MPDD-6 R18 achieves 91.65±0.96% I_sm and 87.80±1.17% AUPRO (beating Edge Base 87.69% in 3-seed mean; seed 42 was 86.84%). Under 200-permutation Y-scrambling (Fig. 5c), every backbone and cohort records 0/200 null exceedances (p=0.00498; Overall-24 R18 null 49.88±1.41%, MPDD-6 null 49.96±3.13%).",
        f"在全部 24 个品类上（表 2），RI-SpecAD v4 跨三款骨干均优于对应纯空间基线，在 MVTec Textures-5 上 ResNet-18 实现 5/5 全胜（Pixel-AP {t5_eb['pixel_ap']:.2f}%→{t5_v4['pixel_ap']:.2f}%）；在 Overall-18 上 MobileNetV3 Pixel-AP 显著提升（p=0.01472，13 胜 2 平 3 负）。在 Overall-24 上，ResNet-18 达到 {o24_r18['image_auroc']:.2f}% / {o24_r18['aupro_30']:.2f}%，反超重型 PatchCore WRN50 与 PaDiM。3 种子稳定性紧致（Overall-24 R18：94.27±0.19% / 87.46±0.37%；MPDD-6 R18：91.65±0.96% / 87.80±1.17%），且 200 次 Y-Scrambling 全部 0/200 超越（p=0.00498）。",
    )

    t2_rows = [
        ["PaDiM (R18) [6]", f"{mod3['dimension1_clean_overall24']['MVTec_15']['PaDiM_ResNet18']['image_auroc']:.2f}", f"{mod3['dimension1_clean_overall24']['MPDD_6']['PaDiM_ResNet18']['image_auroc']:.2f}",
         f"{o24_pd['image_auroc']:.2f}", "—", f"{o24_pd['pixel_auroc']:.2f}", f"{o24_pd['pixel_ap']:.2f}", f"{o24_pd['aupro_30']:.2f}"],
        ["Edge Base (MNv3)", f"{ms['MVTec_All_15']['Edge_Base_MobileNetV3']['image_auroc']:.2f}", f"{ms['MPDD_6']['Edge_Base_MobileNetV3']['image_auroc']:.2f}",
         f"{ms['Overall_24']['Edge_Base_MobileNetV3']['image_auroc']:.2f}", "—", f"{ms['Overall_24']['Edge_Base_MobileNetV3']['pixel_auroc']:.2f}", f"{ms['Overall_24']['Edge_Base_MobileNetV3']['pixel_ap']:.2f}", f"{ms['Overall_24']['Edge_Base_MobileNetV3']['aupro_30']:.2f}"],
        ["RI-SpecAD v4 (MNv3)", f"{ms['MVTec_All_15']['RI_SpecAD_v4_MobileNetV3']['image_auroc']:.2f}", f"{ms['MPDD_6']['RI_SpecAD_v4_MobileNetV3']['image_auroc']:.2f}",
         f"{o24_mn['image_auroc']:.2f}", f"{o24_mn['image_auroc_cal']:.2f}", f"{o24_mn['pixel_auroc']:.2f}", f"{o24_mn['pixel_ap']:.2f}", f"{o24_mn['aupro_30']:.2f}"],
        ["Edge Base (R18)", f"{ms['MVTec_All_15']['Edge_Base_ResNet18']['image_auroc']:.2f}", f"{mp6_eb['image_auroc']:.2f}",
         f"{o24_eb18['image_auroc']:.2f}", f"{o24_eb18['image_auroc_cal']:.2f}", f"{o24_eb18['pixel_auroc']:.2f}", f"{o24_eb18['pixel_ap']:.2f}", f"{o24_eb18['aupro_30']:.2f}"],
        ["RI-SpecAD v4 (R18)", f"{m15_v4['image_auroc']:.2f}", f"{mp6_v4['image_auroc']:.2f}",
         f"{o24_r18['image_auroc']:.2f}", f"{o24_r18['image_auroc_cal']:.2f}", f"{o24_r18['pixel_auroc']:.2f}", f"{o24_r18['pixel_ap']:.2f}", f"{o24_r18['aupro_30']:.2f}"],
        ["Heavy PatchCore (WRN50) [5]", f"{mod3['dimension1_clean_overall24']['MVTec_15']['Heavy_PatchCore_WRN50']['image_auroc']:.2f}", f"{mod3['dimension1_clean_overall24']['MPDD_6']['Heavy_PatchCore_WRN50']['image_auroc']:.2f}",
         f"{o24_pc['image_auroc']:.2f}", "—", f"{o24_pc['pixel_auroc']:.2f}", f"{o24_pc['pixel_ap']:.2f}", f"{o24_pc['aupro_30']:.2f}"],
        ["Heavy v4 (WRN50)", f"{ms['MVTec_All_15']['Heavy_RISpecAD_v4_WRN50']['image_auroc']:.2f}", f"{ms['MPDD_6']['Heavy_RISpecAD_v4_WRN50']['image_auroc']:.2f}",
         f"{o24_wrn['image_auroc']:.2f}", f"{o24_wrn['image_auroc_cal']:.2f}", f"{o24_wrn['pixel_auroc']:.2f}", f"{o24_wrn['pixel_ap']:.2f}", f"{o24_wrn['aupro_30']:.2f}"],
        ["SimpleNet (WRN50, 160ep) [7]", f"{mod3['dimension1_clean_overall24']['MVTec_15']['SimpleNet_WRN50']['image_auroc']:.2f}", f"{mod3['dimension1_clean_overall24']['MPDD_6']['SimpleNet_WRN50']['image_auroc']:.2f}",
         f"{o24_sn['image_auroc']:.2f}", "—", f"{o24_sn['pixel_auroc']:.2f}", f"{o24_sn['pixel_ap']:.2f}", f"{o24_sn['aupro_30']:.2f}"],
        ["EfficientAD-S (10k) [8]", f"{mod3['dimension1_clean_overall24']['MVTec_15']['EfficientAD_S']['image_auroc']:.2f}", f"{mod3['dimension1_clean_overall24']['MPDD_6']['EfficientAD_S']['image_auroc']:.2f}",
         f"{o24_ef['image_auroc']:.2f}", "—", f"{o24_ef['pixel_auroc']:.2f}", f"{o24_ef['pixel_ap']:.2f}", f"{o24_ef['aupro_30']:.2f}"],
    ]
    doc.add_table(
        ["Model", "MVTec-15 I", "MPDD-6 I", "O24 I_sm", "O24 I_cal", "O24 P-AUC", "O24 P-AP", "O24 PRO"],
        t2_rows, [2380, 980, 960, 980, 980, 1020, 1020, 1040],
        en_title="Table 2. Clean benchmark performance (%) across MVTec-15, MPDD-6, and Overall-24 (all 256×256, identical compute_aupro_30()).",
        zh_title="表 2. MVTec-15、MPDD-6 及 Overall-24 全量洁净基准性能对比（%）。",
        bold_rows={2, 4, 6}, font_pt=7.9,
    )

    doc.add_body(
        f"Whereas SimpleNet ({o24_sn['image_auroc']:.2f}%) and EfficientAD-S ({o24_ef['image_auroc']:.2f}%) lead on clean-image ranking, Table 3 and Fig. 3 reveal a decisive edge-deployment advantage for RI-SpecAD v4. Under verified idle benchmarking with full 256×256 map output, MobileNetV3-Small runs at {mn_lat['cpu_8t']['clean_full_map']['median_ms']:.2f} ms ({mn_lat['cpu_8t']['clean_full_map']['fps_median']:.2f} FPS) on CPU-8T and {mn_lat['cpu_1t']['clean_full_map']['median_ms']:.2f} ms ({mn_lat['cpu_1t']['clean_full_map']['fps_median']:.2f} FPS) on CPU-1T in {mn_lat['footprint']['total_deploy_mb']:.2f} MB total, and ResNet-18 runs at {r18_lat['cpu_8t']['clean_full_map']['median_ms']:.2f} ms ({r18_lat['cpu_8t']['clean_full_map']['fps_median']:.2f} FPS) in {r18_lat['footprint']['total_deploy_mb']:.2f} MB—outpacing SimpleNet ({sn_lat['latency']['cpu_8t_fps']:.2f} FPS, {sn_lat['footprint']['total_deploy_mb']:.1f} MB unpruned) and EfficientAD-S ({ef_lat['latency']['cpu_8t_fps']:.2f} FPS, {ef_lat['footprint']['total_deploy_mb']:.1f} MB) by 6.0×–10.7× in CPU-8T throughput. Activating P1_Guided under heavy noise adds only +{r18_lat['cpu_8t']['p1_overhead_full_map_ms']:.2f} ms (R18) and +{mn_lat['cpu_8t']['p1_overhead_full_map_ms']:.2f} ms (MNv3) with +0.0 MB extra weights. Offline calibration on 200 images completes in {mn_lat['build']['build_sec_200imgs']:.2f} s (MNv3) and {r18_lat['build']['build_sec_200imgs']:.2f} s (R18), representing a 52×–233× setup speedup over trained baselines ({sn_lat['train_sec_mean_24']:.1f} s and {ef_lat['train_sec_mean_24']:.1f} s per category).",
        f"虽然 SimpleNet 与 EfficientAD-S 在洁净排序上占优，但表 3 与图 3 显示出 RI-SpecAD v4 压倒性的边缘部署优势：纯净空闲态下，MobileNetV3 在 CPU-8T 达 {mn_lat['cpu_8t']['clean_full_map']['fps_median']:.2f} FPS（4.29 MB），ResNet-18 达 {r18_lat['cpu_8t']['clean_full_map']['fps_median']:.2f} FPS（13.72 MB），比 SimpleNet 与 EfficientAD-S 快 6.0–10.7 倍；触发 P1_Guided 仅增加 +{r18_lat['cpu_8t']['p1_overhead_full_map_ms']:.2f} / +{mn_lat['cpu_8t']['p1_overhead_full_map_ms']:.2f} ms 且零额外权重；200 图建库仅需 1.13–2.02 s，比需训练基线快 52–233 倍。",
    )
    doc.add_image(
        FIG_DIR / "Fig3_Overall24_Pareto_and_Efficiency.png", width_in=6.5,
        en_lbl="Fig. 3.",
        en_cap="(a) Overall-24 Clean AUPRO@30% versus idle CPU-8T throughput (log scale); bubble area reflects total FP32 deployment footprint (MB). (b) Per-category offline calibration/training time on GPU (log scale), highlighting 52×–233× faster deployment setup.",
        zh_lbl="图 3.",
        zh_cap="（a）Overall-24 洁净 AUPRO@30% 与纯净空闲态 CPU-8T 吞吐率帕累托前沿（气泡大小代表总部署体积 MB）；（b）单类离线建库/训练耗时对比。",
    )

    t3_rows = [
        ["RI-SpecAD v4 (MNv3)", f"{mn_lat['footprint']['backbone_params_m']:.2f}M / {mn_lat['footprint']['total_deploy_mb']:.2f}", f"{mn_lat['build']['build_sec_200imgs']:.2f} s",
         f"{mn_lat['gpu']['clean_full_map']['median_ms']:.2f}", f"{mn_lat['cpu_8t']['clean_full_map']['median_ms']:.2f} ({mn_lat['cpu_8t']['clean_full_map']['fps_median']:.1f})",
         f"+{mn_lat['cpu_8t']['p1_overhead_full_map_ms']:.2f}", f"{mn_lat['cpu_1t']['clean_full_map']['median_ms']:.2f} ({mn_lat['cpu_1t']['clean_full_map']['fps_median']:.1f})"],
        ["RI-SpecAD v4 (R18)", f"{r18_lat['footprint']['backbone_params_m']:.2f}M / {r18_lat['footprint']['total_deploy_mb']:.2f}", f"{r18_lat['build']['build_sec_200imgs']:.2f} s",
         f"{r18_lat['gpu']['clean_full_map']['median_ms']:.2f}", f"{r18_lat['cpu_8t']['clean_full_map']['median_ms']:.2f} ({r18_lat['cpu_8t']['clean_full_map']['fps_median']:.1f})",
         f"+{r18_lat['cpu_8t']['p1_overhead_full_map_ms']:.2f}", f"{r18_lat['cpu_1t']['clean_full_map']['median_ms']:.2f} ({r18_lat['cpu_1t']['clean_full_map']['fps_median']:.1f})"],
        ["RI-SpecAD v3 (R18)", f"{r18_lat['footprint']['backbone_params_m']:.2f}M / {r18_lat['footprint']['total_deploy_mb']:.2f}", f"{lat4['models']['RI_SpecAD_v3_ResNet18']['build']['build_sec_200imgs']:.2f} s",
         f"{lat4['models']['RI_SpecAD_v3_ResNet18']['gpu']['clean_full_map']['median_ms']:.2f}", f"{lat4['models']['RI_SpecAD_v3_ResNet18']['cpu_8t']['clean_full_map']['median_ms']:.2f} ({lat4['models']['RI_SpecAD_v3_ResNet18']['cpu_8t']['clean_full_map']['fps_median']:.1f})",
         "N/A", f"{lat4['models']['RI_SpecAD_v3_ResNet18']['cpu_1t']['clean_full_map']['median_ms']:.2f} ({lat4['models']['RI_SpecAD_v3_ResNet18']['cpu_1t']['clean_full_map']['fps_median']:.1f})"],
        ["PaDiM (R18) [6]", f"{pd_lat['params_m']:.2f}M / 50.12", f"{pd_lat['build_times']['mean_build_sec']:.2f} s",
         f"{pd_lat['latency']['gpu_ms']:.2f}", f"{pd_lat['latency']['cpu_8t_ms']:.2f} ({pd_lat['latency']['cpu_8t_fps']:.1f})", "N/A", f"{pd_lat['latency']['cpu_1t_ms']:.2f} ({pd_lat['latency']['cpu_1t_fps']:.1f})"],
        ["Heavy v4 (WRN50)", f"{wrn_lat['footprint']['backbone_params_m']:.2f}M / {wrn_lat['footprint']['total_deploy_mb']:.2f}", f"{wrn_lat['build']['build_sec_200imgs']:.2f} s",
         f"{wrn_lat['gpu']['clean_full_map']['median_ms']:.2f}", f"{wrn_lat['cpu_8t']['clean_full_map']['median_ms']:.2f} ({wrn_lat['cpu_8t']['clean_full_map']['fps_median']:.1f})",
         f"+{wrn_lat['cpu_8t']['p1_overhead_full_map_ms']:.2f}", f"{wrn_lat['cpu_1t']['clean_full_map']['median_ms']:.2f} ({wrn_lat['cpu_1t']['clean_full_map']['fps_median']:.1f})"],
        ["SimpleNet (WRN50) [7]", f"72.82M / {sn_lat['footprint']['total_deploy_mb']:.1f}*", f"{sn_lat['train_sec_mean_24']:.1f} s",
         f"{sn_lat['latency']['gpu_ms']:.2f}", f"{sn_lat['latency']['cpu_8t_ms']:.2f} ({sn_lat['latency']['cpu_8t_fps']:.1f})", "N/A", f"{sn_lat['latency']['cpu_1t_ms']:.2f} ({sn_lat['latency']['cpu_1t_fps']:.1f})"],
        ["EfficientAD-S [8]", f"8.06M / {ef_lat['footprint']['total_deploy_mb']:.1f}", f"{ef_lat['train_sec_mean_24']:.1f} s",
         f"{ef_lat['latency']['gpu_ms']:.2f}", f"{ef_lat['latency']['cpu_8t_ms']:.2f} ({ef_lat['latency']['cpu_8t_fps']:.1f})", "N/A", f"{ef_lat['latency']['cpu_1t_ms']:.2f} ({ef_lat['latency']['cpu_1t_fps']:.1f})"],
    ]
    doc.add_table(
        ["Model", "Params / MB", "Build/Train", "GPU ms", "CPU-8T ms (FPS)", "+P1 ms", "CPU-1T ms (FPS)"],
        t3_rows, [1960, 1400, 1020, 820, 1660, 820, 1680],
        en_title="Table 3. Same-machine idle single-image latency (256×256 Full-Map), offline setup time, and FP32 deployment footprint. *Pruned SimpleNet drops unused layer4/fc to 28.80M / 110.1 MB.",
        zh_title="表 3. 同机纯净空闲态单图延迟（256×256 完整热力图）、离线建库/训练耗时与 FP32 部署体积对比。",
        bold_rows={0, 1}, font_pt=7.8,
    )

    # 3.3 Optical Degradations, Unseen OOD Noise & Fixed-Threshold Rescue
    doc.add_h("3.3 Optical Degradation Robustness, Unseen OOD Noise, and Threshold-Drift Rescue", "3.3 光学退化鲁棒性、未见 OOD 噪声与固定阈值防漂移", level=2)
    doc.add_body(
        "Under all four standard optical stresses on Overall-18 (Table 4, Fig. 4a), RI-SpecAD v4 (ResNet-18) significantly outperforms both SimpleNet and EfficientAD-S on image-level and pixel-level metrics: specular_glare (82.79% / 69.88% vs SimpleNet 68.54% / 50.73%, p=0.00233 / 0.00001; vs EfficientAD-S 61.99% / 56.05%, p=0.00033 / 0.00769), defocus_blur (89.03% / 79.62% vs 78.81% / 67.04% and 82.50% / 62.67%, p≤0.02685), inplane_rot90 with train-only RotAug (93.95% / 86.57% vs 77.20% / 64.76% and 74.72% / 61.01%), and sensor_noise (84.83% / 70.07% vs 63.19% / 33.64% and 66.66% / 36.53%, p≤0.00067).",
        "在 Overall-18 全部 4 项标准光学退化下（表 4、图 4a），RI-SpecAD v4（ResNet-18）在图像与像素指标上均显著超越 SimpleNet 与 EfficientAD-S（眩光 p≤0.00233，离焦 p≤0.02685，旋转+RotAug 达 93.95% / 86.57%，传感器噪声达 84.83% / 70.07%，p≤0.00067）。",
    )
    doc.add_image(
        FIG_DIR / "Fig4_Degradations_OOD_and_Threshold_Drift.png", width_in=6.5,
        en_lbl="Fig. 4.",
        en_cap="(a) Overall-18 AUPRO@30% across five standard optical conditions comparing RI-SpecAD v4 (ResNet-18) against SimpleNet and EfficientAD-S. (b) Zero-tuning rescue on sensor noise and untouched OOD noise distributions (*) across ResNet-18 and MobileNetV3 (100% P1 trigger). (c) False-positive rate at locked clean-p95 fixed threshold Tc before (score_sm) and after (Mech C) single-image floor calibration.",
        zh_lbl="图 4.",
        zh_cap="（a）Overall-18 五项标准工况下与 SimpleNet、EfficientAD-S 的 AUPRO@30% 对比；（b）双骨干在标准及未见 OOD 噪声（*）上的零调参提升；（c）洁净 p95 固定阈值 Tc 下的误报率拯救效果。",
    )
    doc.add_body(
        "P1_Guided stays dormant on non-noisy inputs (0.0%–1.1% trigger rate) and fires accurately on 100.0% of frames across all three noise regimes (Fig. 4b). On sensor_noise (σ=0.04), RI-SpecAD v4 raises ResNet-18 AUPRO from 63.90% (Edge Base) to 70.07% (+6.17 pp, p=0.00002) and MobileNetV3 AUPRO from 46.40% to 61.19% (+14.79 pp); on btad/03 specifically, Image-AUROC jumps from 86.30% to 99.64% while FPR drops from 93.8% to 0.2%. Crucially, without any retuning, these gains generalize significantly to both untouched OOD noise distributions: ood_gauss_006 (R18: 80.08% / 64.24% vs Edge Base 75.65% / 58.81%, p=0.00649 / 0.00001; MNv3 PRO +10.83 pp) and ood_poisson_gauss (R18: 74.34% / 59.64% vs 70.57% / 56.25%, p=0.00158 / 0.00475; MNv3 PRO +6.83 pp).",
        "P1_Guided 在非噪声工况下几乎完全旁路（触发率 0.0%–1.1%），在三项噪声工况下全部 100.0% 精准触发（图 4b）：在 sensor_noise 下将 R18 与 MNv3 的 AUPRO 分别提升 +6.17 pp（p=0.00002）与 +14.79 pp（btad/03 误报率从 93.8% 降至 0.2%）；在两项完全未见、零调参的 OOD 噪声上均保持统计学显著胜出（ood_gauss_006 p≤0.00649，ood_poisson_gauss p≤0.00475）。",
    )
    doc.add_body(
        "Locking each category's clean-normal 95th-percentile threshold Tc (clean macro FPR = 6.2%), raw smoothed peaks (score_sm) collapse to 78.4%–100.0% FPR under optical degradations (Fig. 4c). Mechanism C (raw32_sub_p25) cuts FPR dramatically on uniform shifts—defocus_blur: 78.9%→13.8%; sensor_noise: 77.9%→16.9%; ood_gauss_006: 94.3%→23.6%; ood_poisson_gauss: 100.0%→24.8% (while lowering FNR from 61.7% on Edge Base to 52.4%). Under localized specular_glare, Mech C trims FPR from 78.4% to 64.3%, pointing directly to single-frame albedo–highlight ambiguity discussed in Section 4.2.",
        "在按洁净正常样本 95% 分位锁死的固定阈值 Tc 下（图 4c），原始平滑峰值 score_sm 的退化误报率飙升至 78.4%–100.0%；而机制 C（raw32_sub_p25）将离焦、传感器噪声、OOD 高斯与 OOD 泊松—高斯的误报率大幅压降至 13.8%、16.9%、23.6% 与 24.8%。局部镜面眩光则将 FPR 从 78.4% 降至 64.3%，体现了第 4.2 节讨论的单帧高光物理边界。",
    )

    t4_rows = []
    for clbl, ck, mkey in [
        ("Clean", "clean", "RI_SpecAD_v4_ResNet18"),
        ("Specular Glare", "specular_glare", "RI_SpecAD_v4_ResNet18"),
        ("Defocus Blur", "defocus_blur", "RI_SpecAD_v4_ResNet18"),
        ("Rot90 (+RotAug)", "inplane_rot90", "RI_SpecAD_v4_ResNet18_RotAug"),
        ("Sensor Noise (σ=0.04)", "sensor_noise", "RI_SpecAD_v4_ResNet18"),
        ("OOD Gauss (σ=0.06)*", "ood_gauss_006", "RI_SpecAD_v4_ResNet18"),
        ("OOD Poisson+Gauss*", "ood_poisson_gauss", "RI_SpecAD_v4_ResNet18"),
    ]:
        mv = r18_o18[ck][mkey]
        eb = r18_o18[ck]["Edge_Base_ResNet18"]
        sn_s = f"{r18_o18[ck]['Ref_SimpleNet_WRN50']['image_auroc_sm']:.1f}/{r18_o18[ck]['Ref_SimpleNet_WRN50']['aupro_30']:.1f}" if "Ref_SimpleNet_WRN50" in r18_o18[ck] else "—"
        ef_s = f"{r18_o18[ck]['Ref_EfficientAD_S']['image_auroc_sm']:.1f}/{r18_o18[ck]['Ref_EfficientAD_S']['aupro_30']:.1f}" if "Ref_EfficientAD_S" in r18_o18[ck] else "—"
        t4_rows.append([
            clbl, f"{eb['image_auroc_sm']:.2f}/{eb['aupro_30']:.2f}", f"{mv['image_auroc_sm']:.2f}/{mv['aupro_30']:.2f}",
            sn_s, ef_s, f"{mv['p1_trig_pct']:.1f}%", f"{mv['fpr_sm_pct']:.1f}→{mv['fpr_cal_pct']:.1f}", f"{mv['fnr_cal_pct']:.1f}",
        ])
    doc.add_table(
        ["Condition (O18)", "EB I/PRO", "v4 I/PRO", "SN I/PRO", "Eff I/PRO", "P1 Trig", "FPR sm→cal", "FNR cal"],
        t4_rows, [1960, 1140, 1140, 1020, 1020, 820, 1400, 860],
        en_title="Table 4. Overall-18 optical degradation and untouched OOD noise (*) benchmark (%) with Clean-p95 fixed-threshold drift.",
        zh_title="表 4. Overall-18 光学退化、未见 OOD 噪声（*）与洁净 p95 固定阈值漂移汇总表（%）。",
        bold_rows={1, 2, 3, 4, 5, 6}, font_pt=7.7,
    )

    # 3.4 LOOO Attribution, Few-Shot & Sensitivity
    doc.add_h("3.4 Causal LOOO Operator Pruning, Few-Shot Scaling, and Null Calibration", "3.4 LOOO 算子因果精简、少样本扩展与置换检验", level=2)
    fs42 = rob4["fewshot_4shot_seed42_stage3_aligned"]
    fs3 = rob4["fewshot_summary_mvtec_3seed"]["MVTec_All_15"]
    doc.add_body(
        f"LOOO ablation on the unpruned 16-d branch (Fig. 5a) identifies the exact physical source of degradation failures: removing structure-tensor and Laplacian derivatives (−(ST+Lap)) raises specular_glare I-AUROC by +2.84 pp (78.40%→81.24%) and sensor_noise AUPRO by +2.64 pp (61.36%→64.00%), whereas removing log-homomorphic reflectance crashes sensor_noise AUPRO by −6.94 pp (to 54.42%) and removing PHOT cuts specular_glare I-AUROC by −3.31 pp (to 75.09%). Decoupling spatial and optical features into separate dual banks (H2_DualBank_PWF_CV2) collapses Overall-18 I-AUROC to 91.63% (Clean) and 64.92% (glare), confirming that optical cues must remain bounded inside a single unit hypersphere. Across γ ∈ {{0_std, 1, 2, 4, 8, 16}} (Table S4), EN-PHOT forms a flat optimum plateau around γ=4.0 (sensor_noise 80.44% I-AUC / 63.93% AUPRO). On MVTec-15 few-shot (Fig. 5b, 3-seed mean±SD), RI-SpecAD v4 + RotAug advances monotonically from {fs3['1-shot']['RI_SpecAD_v4_ResNet18_RotAug']['image_auroc_sm_mean']:.2f}% / {fs3['1-shot']['RI_SpecAD_v4_ResNet18_RotAug']['aupro_30_mean']:.2f}% (1-shot) to {fs3['4-shot']['RI_SpecAD_v4_ResNet18_RotAug']['image_auroc_sm_mean']:.2f}% / {fs3['4-shot']['RI_SpecAD_v4_ResNet18_RotAug']['aupro_30_mean']:.2f}% (4-shot). Under identical seed-42 4-shot splits (Table 5), v4 + RotAug ({fs42['RI_SpecAD_v4_ResNet18_RotAug']['image_auroc_sm']:.2f}% I-AUC, {fs42['RI_SpecAD_v4_ResNet18_RotAug']['aupro_30']:.2f}% AUPRO) outperforms both SimpleNet ({fs42['Ref_SimpleNet_WRN50']['image_auroc']:.2f}% / {fs42['Ref_SimpleNet_WRN50']['aupro_30']:.2f}%) and EfficientAD-S ({fs42['Ref_EfficientAD_S']['image_auroc']:.2f}% / {fs42['Ref_EfficientAD_S']['aupro_30']:.2f}%).",
        f"LOOO 消融（图 5a）揭示了局部导数在眩光与噪声下掉点的物理根源：剔除 ST+Lap 使眩光 I-AUROC 提升 +2.84 pp、噪声 AUPRO 提升 +2.64 pp；而移除对数同态或 PHOT 则分别导致噪声 AUPRO 暴跌 −6.94 pp 与眩光 I-AUROC 暴跌 −3.31 pp；双内存库解耦（H2）在眩光下崩盘至 64.92%。在 γ∈{{0,1,2,4,8,16}} 敏感性检验中，EN-PHOT 在 γ=4.0 附近呈平坦最优平台。在 MVTec-15 少样本评测（图 5b，表 5）中，同 seed=42 划分下 4-shot v4+RotAug 全面超越 SimpleNet 与 EfficientAD-S。",
    )
    doc.add_image(
        FIG_DIR / "Fig5_LOOO_Ablation_FewShot_and_NullTest.png", width_in=6.5,
        en_lbl="Fig. 5.",
        en_cap="(a) LOOO causal fault attribution (glare ΔI-AUROC and noise ΔAUPRO relative to unpruned 16-d branch) plus H2 dual-bank refutation. (b) MVTec-15 1/2/4-shot AUPRO@30% (3-seed mean ± SD) with seed-42 4-shot SimpleNet and EfficientAD-S markers. (c) 200-permutation Y-scrambling null distributions confirming 0/200 exceedances (p=0.00498).",
        zh_lbl="图 5.",
        zh_cap="（a）LOOO 算子因果故障归因与 H2 双库证伪；（b）MVTec-15 1/2/4-shot 少样本扩展与 4-shot 现代基线对比；（c）200 次 Y-Scrambling 置换零分布校验。",
    )

    t5_rows = [
        ["Edge Base (R18)", f"{fs42['Edge_Base_ResNet18']['image_auroc_sm']:.2f}", f"{fs42['Edge_Base_ResNet18']['pixel_auroc']:.2f}", f"{fs42['Edge_Base_ResNet18']['pixel_ap']:.2f}", f"{fs42['Edge_Base_ResNet18']['aupro_30']:.2f}", "< 0.3 s"],
        ["RI-SpecAD v4 (R18)", f"{fs42['RI_SpecAD_v4_ResNet18']['image_auroc_sm']:.2f}", f"{fs42['RI_SpecAD_v4_ResNet18']['pixel_auroc']:.2f}", f"{fs42['RI_SpecAD_v4_ResNet18']['pixel_ap']:.2f}", f"{fs42['RI_SpecAD_v4_ResNet18']['aupro_30']:.2f}", "< 0.4 s"],
        ["RI-SpecAD v4 + RotAug", f"{fs42['RI_SpecAD_v4_ResNet18_RotAug']['image_auroc_sm']:.2f}", f"{fs42['RI_SpecAD_v4_ResNet18_RotAug']['pixel_auroc']:.2f}", f"{fs42['RI_SpecAD_v4_ResNet18_RotAug']['pixel_ap']:.2f}", f"{fs42['RI_SpecAD_v4_ResNet18_RotAug']['aupro_30']:.2f}", "< 0.6 s"],
        ["SimpleNet (WRN50, 160ep) [7]", f"{fs42['Ref_SimpleNet_WRN50']['image_auroc']:.2f}", f"{fs42['Ref_SimpleNet_WRN50']['pixel_auroc']:.2f}", f"{fs42['Ref_SimpleNet_WRN50']['pixel_ap']:.2f}", f"{fs42['Ref_SimpleNet_WRN50']['aupro_30']:.2f}", f"{sn_lat['train_sec_4shot_mean_15']:.2f} s"],
        ["EfficientAD-S (10k) [8]", f"{fs42['Ref_EfficientAD_S']['image_auroc']:.2f}", f"{fs42['Ref_EfficientAD_S']['pixel_auroc']:.2f}", f"{fs42['Ref_EfficientAD_S']['pixel_ap']:.2f}", f"{fs42['Ref_EfficientAD_S']['aupro_30']:.2f}", f"{ef_lat['train_sec_4shot_mean_15']:.1f} s"],
    ]
    doc.add_table(
        ["Model (MVTec-15, 4-shot, s42)", "I-AUROC", "P-AUROC", "P-AP", "AUPRO@30%", "Setup Time"],
        t5_rows, [2960, 1280, 1280, 1180, 1400, 1260],
        en_title="Table 5. Aligned 4-shot few-shot comparison (identical seed-42 normal subsets across all methods).",
        zh_title="表 5. 同划分 4-shot 少样本公平对齐对比（全部方法共享 seed=42 样本）。",
        bold_rows={2}, font_pt=8.1,
    )

    # 3.5 Qualitative Optical Heatmaps
    doc.add_h("3.5 Qualitative Defect Localization Across Three Industrial Benchmarks", "3.5 跨三基准定性缺陷定位可视化", level=2)
    doc.add_body(
        "Fig. 6 contrasts ResNet-18 Edge Base against RI-SpecAD v4 under identical per-row colormap scaling across six representative categories spanning MVTec AD (grid, tile, metal_nut), BTAD (01), and MPDD (connector, tubes). On periodic weaves (grid) and fine textured oil stains (tile), RI-SpecAD v4 suppresses peripheral background activation and tightens peak contrast on true defect boundaries. On metallic substrates (metal_nut, connector, tubes), the unit-hypersphere gate maintains focused localization across complex lighting reflections and varied poses.",
        "图 6 在同行统一色阶下展示了 MVTec AD、BTAD 与 MPDD 六个代表性品类的定性热力图。在周期纹理（grid）与细微污渍（tile）上，RI-SpecAD v4 显著抑制了背景伪响应并紧致贴合真实缺陷边界；在复杂反光与姿态变化的金属件（metal_nut、connector、tubes）上仍保持清晰聚焦定位。",
    )
    doc.add_image(
        FIG_DIR / "Fig6_Qualitative_Optical_Heatmaps_v4.png", width_in=6.5, max_h_in=3.4,
        en_lbl="Fig. 6.",
        en_cap="Qualitative anomaly localization comparing RGB inputs, ground-truth masks, Edge Base (ResNet-18), and RI-SpecAD v4 (ResNet-18) across MVTec AD (left: grid, tile, metal_nut), BTAD (01), and MPDD (right: connector, tubes) using shared per-row intensity bounds (5th–99.5th percentiles).",
        zh_lbl="图 6.",
        zh_cap="MVTec AD（左）、BTAD 与 MPDD（右）六类缺陷的 RGB 原图、真实掩膜、Edge Base 与 RI-SpecAD v4 定性定位热力图对比（同行共享色阶）。",
    )

    # Optional Extensibility Hook: automatically renders Section 3.6 + Table 6 if external_microcapture_v4.json exists!
    if D["ext"] is not None:
        ext = D["ext"]
        doc.add_h("3.6 Independent Physical Micro-Capture External Validation", "3.6 独立真实光学微拍外部验证", level=2)
        doc.add_body(ext.get("summary_en", ""), ext.get("summary_zh", ""))
        if "table_rows" in ext:
            doc.add_table(ext["table_headers"], ext["table_rows"], ext["col_widths"],
                          en_title="Table 6. Zero-tuning independent physical micro-capture validation.",
                          zh_title="表 6. 零调参独立真实微拍外部验证结果。", font_pt=8.0)

    # 4. Discussion (Constructive synthesis + concise physical boundary once)
    doc.add_h("4. Discussion", "4. 讨论", level=1)
    doc.add_h("4.1 Mechanistic Significance of Physics-Gated Hypersphere Synergy", "4.1 物理门控超球面协同的机制意义", level=2)
    doc.add_body(
        "Three structural principles explain why RI-SpecAD v4 achieves strong degradation resilience at a fraction of modern baseline cost. First, separating operator physics from backbone capacity via LOOO pruning resolves a common misconception in hybrid optical–deep inspection: degradation fragility stems primarily from local finite-difference operators amplifying steep glare and shot noise, not from frequency-domain analysis itself. Second, Theory_T1 demonstrates that bounding a compact 8-d optical descriptor inside the same unit hypersphere as a 384-d spatial embedding through effective stationarity energy equipartition (w_c = ½ρ_c²) eliminates heuristic tuning while preventing the unbounded distance blow-up observed in dual-bank designs and naive variance matching. Third, pairing noise-gated pre-purification (P1_Guided) with single-image floor calibration (Mech C) decouples defect discriminability from global optical shifts, converting severe fixed-threshold FPR failures into stable, interpretable pass/fail operation without altering a single pretrained weight.",
        "RI-SpecAD v4 的高鲁棒与高能效源于三条结构原理：一是通过 LOOO 因果精简明确了退化脆弱性的真凶是局部有限差分而非频域本身；二是 Theory_T1 通过单位超球面等能量均分在零常数下解决了 8 维光学特征与 384 维空间特征的维度失配及双库爆炸；三是将 P1_Guided 与 Mech C 结合，在不改动任何预训练权重的前提下实现了退化与固定阈值误报漂移的解耦。",
    )
    doc.add_h("4.2 Physical Operating Boundaries and Deployment Guidance", "4.2 物理工作边界与工业部署指南", level=2)
    doc.add_body(
        "Two concrete physical boundaries define appropriate deployment. First, single-frame RGB specular glare introduces intrinsic albedo–highlight ambiguity on neutral-colored or white parts: our controlled ablation of a fast dichromatic highlight suppressor (Fast_P2; Table S5) yielded only +0.27% glare I-AUROC across 24 categories while elevating cable FPR from 8.6% to 43.1% and attenuating bright real defects on metallic tubes (85.8%→81.2%), confirming that active hardware sensing (e.g., polarized or multi-exposure capture) is more reliable than single-frame intensity suppression when specular reflections coincide with target albedo. Second, the two scoring outputs serve distinct production regimes: score_sm is recommended for unconstrained multi-pose metal ranking (MPDD-6 I-AUROC 91.64%), whereas score_cal is recommended for stationary or uniform-illumination lines requiring fixed-threshold drift immunity (Textures-5 I-AUROC 96.80%, defocus/noise FPR 13.8%–16.9%). Practically, MobileNetV3-Small (4.29 MB, 50.42 FPS CPU-8T) suits high-speed textured webs, while ResNet-18 + RotAug (13.72 MB, 29.43 FPS CPU-8T) suits unaligned parts and few-shot onboarding.",
        "有两项清晰的物理边界指导实际部署：其一，单帧 RGB 局部镜面高光在白色或低饱和零件上存在反照率—高光歧义——受控消融（Fast_P2，表 S5）仅带来 +0.27% 眩光 I-AUROC，却使 cable 误报率由 8.6% 升至 43.1%、并削弱了 tubes 真实亮斑缺陷，表明极强高光场景宜辅以偏振或多曝光光学采集；其二，双输出口径分工明确：score_sm 适于非约束复杂背景/姿态金属件排序（MPDD-6 91.64%），score_cal 适于均匀退化产线的固定阈值防漂移（Textures-5 96.80%，离焦/噪声 FPR 13.8%–16.9%）。部署选型上，高速纹理产线推荐 MobileNetV3（4.29 MB，50.42 FPS），非对齐零件与少样本上线推荐 ResNet-18+RotAug（13.72 MB，29.43 FPS）。",
    )

    # 5. Conclusion
    doc.add_h("5. Conclusion", "5. 结论", level=1)
    doc.add_body(
        "RI-SpecAD v4 unifies an LOOO-pruned 8-d D4-equivariant optical kernel, a zero-constant unit-hypersphere equipartition gate (Theory_T1), excess-noise adaptive guided purification (P1_Guided), and single-image floor calibration (Mech C) into a strictly training-free, zero-leakage edge anomaly detector. Validated across 24 industrial categories (9,240 images), it achieves exact D4 stability (7.34×10⁻⁵ optical, 2.27×10⁻⁷ purifier, 0.0 floor), 50.42 FPS (MobileNetV3) and 29.43 FPS (ResNet-18) on CPU-8T with 1.13–2.02 s setup, consistent superiority over SimpleNet and EfficientAD-S across optical degradations and 4-shot inspection, significant zero-tuning generalization to unseen OOD noise, and dramatic fixed-threshold FPR reduction—providing a rigorous, directly deployable foundation for industrial optical surface inspection.",
        "RI-SpecAD v4 将经 LOOO 精简的 8 维 D4 等变光学核、零常数单位超球面能量均分门控（Theory_T1）、超额噪声导向净化（P1_Guided）与单图基底自校准（Mech C）融为免训练、零泄漏的边缘异常检测框架。在 24 个工业品类（9,240 张图像）上实现了极精确 D4 稳定性、50.42 / 29.43 FPS 纯 CPU 实时吞吐与 1.13–2.02 s 极速建库，在光学退化、少样本及未见 OOD 噪声下全面领先现代强基线并大幅遏制固定阈值误报漂移。",
    )

    # Declarations (Zero fake CQMU / Codex / medical ethics boilerplate!)
    doc.add_h("Declarations", "声明", level=1)
    doc.add_mixed_para([("Funding: ", True, False, 10.2, None), ("This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.", False, False, 10.2, None)], align="both", space_after=55, line=260)
    doc.add_mixed_para([("Declaration of competing interest: ", True, False, 10.2, None), ("The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.", False, False, 10.2, None)], align="both", space_after=55, line=260)
    doc.add_mixed_para([("Ethics approval and consent: ", True, False, 10.2, None), ("Not applicable. This study exclusively evaluates publicly available industrial optical surface inspection datasets containing no human participants, animal subjects, or personal data.", False, False, 10.2, None)], align="both", space_after=55, line=260)
    doc.add_mixed_para([("Data availability: ", True, False, 10.2, None), ("All benchmarks evaluated in this study are publicly available (MVTec AD [1,20], BTAD [21], and MPDD [22]). Locked JSON result logs, invariance audits, and plotting scripts are available in the project repository.", False, False, 10.2, None)], align="both", space_after=55, line=260)
    doc.add_mixed_para([("Code availability: ", True, False, 10.2, None), (f"The complete RI-SpecAD v4 implementation, reproduction scripts, and automated manuscript builders are publicly hosted at {REPO_URL}.", False, False, 10.2, None)], align="both", space_after=55, line=260)

    # Official Elsevier Generative AI Declaration immediately before References
    doc.add_h("Declaration of generative AI and AI-assisted technologies in the writing process", "写作过程中生成式 AI 及 AI 辅助技术声明", level=1)
    doc.add_body(
        "During the preparation of this work the author(s) used Google Gemini (via Antigravity) in order to improve language readability, verify analytical code consistency, and assist with manuscript formatting and reference auditing. After using this tool/service, the author(s) reviewed and edited the content as needed and take(s) full responsibility for the content of the publication.",
        "在本研究撰写过程中，作者使用 Google Gemini（通过 Antigravity 环境）辅助改善英文语言可读性、核验分析代码一致性及整理稿件排版与参考文献核查。使用该工具后，作者已对全部内容进行了必要审核与修订，并对发表内容承担全部责任。",
        indent=0,
    )

    doc.add_h("References", "参考文献", level=1)
    for r in REFS:
        doc.add_para(r, align="left", space_before=0, space_after=40, line=235, size_pt=9.2)

    return doc, abstract_en, keywords_en


def build_title_page() -> AcademicDocx:
    doc = AcademicDocx(mode="en")
    doc.add_title("Zero-Constant Hypersphere Equipartition and Physics-Gated Spectral-Phase Synergy for Real-Time Edge Optical Surface Anomaly Detection")
    doc.add_h("Title Page Metadata (Complete Prior to Portal Upload)", level=1)
    doc.add_body("Article Type: Full Length Article", indent=0)
    doc.add_body("Target Journal: Optics and Lasers in Engineering (Elsevier)", indent=0)
    doc.add_body("Authors: First Author Name, Co-Author Name(s), Corresponding Author Name*", indent=0)
    doc.add_body("Affiliations: Department / School, Institution, City, Postal Code, Country", indent=0)
    doc.add_body("Corresponding Author Email: corresponding.author@institution.edu", indent=0)
    doc.add_body("ORCID iDs: 0000-0000-0000-0000 (replace with verified author ORCIDs)", indent=0)
    doc.add_h("CRediT Authorship Contribution Statement", level=1)
    doc.add_body("First Author: Conceptualization, Methodology, Software, Formal analysis, Validation, Writing – original draft. Co-Authors: Investigation, Data curation, Supervision, Writing – review & editing. Corresponding Author: Conceptualization, Resources, Supervision, Writing – review & editing.", indent=0)
    doc.add_h("Notes for Submission", level=1)
    doc.add_body("Verify single-blind peer review setting in Editorial Manager, upload this file separately as Title Page, select Subscription ($0 APC) unless Gold OA funding is intended, and disable browser auto-translation prior to portal entry.", indent=0)
    return doc


def build_highlights() -> tuple[AcademicDocx, list[str]]:
    bullets = [
        "Zero-constant hypersphere gate balances 8-d optical and 384-d spatial cues.",
        "LOOO-pruned D4-equivariant kernel reaches 7.34e-5 error and 0.00 test leakage.",
        "Excess-noise guided filter triggers on 100% of noise and 0%-1.1% of clean frames.",
        "Single-image floor calibration cuts defocus and noise FPR to 13.8% and 16.9%.",
        "Edge CPU-8T reaches 50.4 FPS (4.3 MB) with 1.13-2.02 s setup on 24 categories.",
    ]
    doc = AcademicDocx(mode="en")
    doc.add_h("Highlights", level=1)
    for b in bullets:
        doc.add_bullet(b)
    return doc, bullets


def build_cover_letter(D: dict) -> AcademicDocx:
    doc = AcademicDocx(mode="en")
    doc.add_para("Date: December 24, 2026", align="left", space_after=80)
    doc.add_para("Editor-in-Chief, Optics and Lasers in Engineering (Elsevier)", align="left", space_after=120, bold=True)
    doc.add_para("Dear Editor,", align="left", space_after=100)
    doc.add_body(
        'Please find enclosed our manuscript entitled "Zero-Constant Hypersphere Equipartition and Physics-Gated Spectral-Phase Synergy for Real-Time Edge Optical Surface Anomaly Detection" for consideration as a Full Length Article in Optics and Lasers in Engineering.',
        indent=0,
    )
    doc.add_body(
        "Industrial optical surface inspection demands unsupervised anomaly detection that remains fast on standard CPUs and robust under glare, defocus blur, sensor noise, and part rotation. Our work unites classical optical physics—log-domain homomorphic illumination separation, excess-noise regularized phase-only residuals (EN-PHOT), and Immerkaer-calibrated guided filtering—with a zero-constant unit-hypersphere equipartition gate (Theory_T1) and single-image floor calibration (Mech C). Evaluated across 24 public industrial categories (9,240 images) against PatchCore, PaDiM, SimpleNet, and EfficientAD-S, RI-SpecAD v4 achieves 50.42 FPS (MobileNetV3, 4.29 MB) and 29.43 FPS (ResNet-18, 13.72 MB) on 8-thread CPUs, sets up in 1.13–2.02 s per category, outperforms modern trained baselines across all optical stress tests and 4-shot inspection, generalizes significantly to unseen OOD noise distributions (p <= 0.00475), and slashes fixed-threshold defocus/noise false-positive rates from 78.9%/77.9% to 13.8%/16.9%.",
        indent=0,
    )
    doc.add_body(
        "This manuscript is original, has not been published previously, and is not under consideration elsewhere. All datasets are publicly available industrial benchmarks involving no human or animal subjects, and the authors declare no competing interests. Complete reproduction code and locked result logs are prepared for open sharing.",
        indent=0,
    )
    doc.add_para("Sincerely,\nCorresponding Author\n(See separate Title Page for full contact details)", align="left", space_before=120, space_after=60)
    return doc


def build_supplementary(D: dict) -> AcademicDocx:
    b4, gam3, p28, p27, looo = D["b4"], D["gam3"], D["p28"], D["p27"], D["looo"]
    doc = AcademicDocx(mode="en", show_page_numbers=True)
    doc.add_title("Supplementary Material: RI-SpecAD v4")

    # Table S1: Per-category 24 clean breakdown
    s1_rows = []
    for ck in sorted(b4["per_category"].keys()):
        rec = b4["per_category"][ck]
        tp = rec["train_only_params"]
        eb = rec["metrics"]["Edge_Base_ResNet18"]
        v4 = rec["metrics"]["RI_SpecAD_v4_ResNet18"]
        mn = rec["metrics"]["RI_SpecAD_v4_MobileNetV3"]
        s1_rows.append([
            ck, f"{tp['S_sp_r18']:.3f}", f"{tp['H_intra_r18']:.3f}", f"{tp['alpha_t1_r18']:.3f}",
            f"{eb['image_auroc']:.2f}/{eb['aupro_30']:.2f}", f"{v4['image_auroc']:.2f}/{v4['aupro_30']:.2f}",
            f"{v4['image_auroc_cal']:.2f}", f"{mn['image_auroc']:.2f}/{mn['pixel_ap']:.2f}",
        ])
    doc.add_table(
        ["Category", "S_sp", "H_intra", "α_c*", "EB I/PRO", "v4 R18 I/PRO", "v4 I_cal", "v4 MNv3 I/P-AP"],
        s1_rows, [1760, 740, 820, 760, 1280, 1340, 1020, 1640],
        en_title="Table S1. Per-category train-only Theory_T1 parameters and Clean metrics across all 24 industrial categories (seed=42).",
        font_pt=7.3,
    )

    # Table S2: 3-Seed Stability & 200-perm Y-Scrambling
    s2_rows = []
    for grp in ["Overall_24", "Overall_18", "MVTec_All_15", "MVTec_Textures_5", "MPDD_6"]:
        for m in ["RI_SpecAD_v4_ResNet18", "RI_SpecAD_v4_MobileNetV3"]:
            d = b4["per_seed_macro_detail"][grp][m]
            ia = [d[s]["image_auroc"] for s in ("42", "100", "2026")]
            pr = [d[s]["aupro_30"] for s in ("42", "100", "2026")]
            import numpy as np
            s2_rows.append([grp, m.replace("RI_SpecAD_v4_", "v4 "), f"{np.mean(ia):.2f}±{np.std(ia, ddof=1):.2f}", f"{np.mean(pr):.2f}±{np.std(pr, ddof=1):.2f}", f"{pr[0]:.2f}/{pr[1]:.2f}/{pr[2]:.2f}"])
    doc.add_table(
        ["Subset", "Model", "I_sm (3-seed)", "AUPRO (3-seed)", "AUPRO s42/100/2026"],
        s2_rows, [1860, 1660, 1660, 1660, 2520],
        en_title="Table S2. Three-seed stability across all subsets (seeds 42, 100, 2026; MPDD-6 R18 confirms seed 42 was a lower-end draw).",
        font_pt=7.8,
    )

    # Table S3: LOOO Operator Attribution + H2 Refutation
    s3_rows = []
    for nm, key in [
        ("Edge Base (R18)", "Edge_Base_ResNet18"),
        ("Full Unpruned 16-d", "Full_RI_SpecAD_ResNet18"),
        ("− (ST + Lap) [Pruned]", "LOOO_No_ST_and_Lap"),
        ("− Structure Tensor", "LOOO_No_StructureTensor"),
        ("− Annular FFT", "LOOO_No_AnnularFFT"),
        ("− PHOT", "LOOO_No_PHOT"),
        ("− Log-Homomorphic", "LOOO_No_Homomorphic"),
        ("H2 Dual-Bank (CV2)", "H2_DualBank_PWF_CV2"),
    ]:
        c0 = looo["macro_summary"]["Overall_18"]["clean"][key]
        cg = looo["macro_summary"]["Overall_18"]["specular_glare"][key]
        cn = looo["macro_summary"]["Overall_18"]["sensor_noise"][key]
        s3_rows.append([nm, f"{c0['image_auroc']:.2f}/{c0['aupro_30']:.2f}", f"{cg['image_auroc']:.2f}/{cg['aupro_30']:.2f}", f"{cn['image_auroc']:.2f}/{cn['aupro_30']:.2f}"])
    doc.add_table(
        ["Variant (Overall-18, R18)", "Clean I/PRO", "Glare I/PRO", "Noise I/PRO"],
        s3_rows, [3160, 2060, 2060, 2080],
        en_title="Table S3. Leave-one-operator-out (LOOO) fault attribution and decoupled dual-bank (H2) refutation.",
        bold_rows={2}, font_pt=8.0,
    )

    # Table S4: Gamma sensitivity
    s4_rows = []
    for gkey in ["gamma_0_std", "gamma_1", "gamma_2", "gamma_4", "gamma_8", "gamma_16"]:
        c0 = gam3["macro_summary"]["Overall_18"]["clean"][gkey]
        cg = gam3["macro_summary"]["Overall_18"]["specular_glare"][gkey]
        cn = gam3["macro_summary"]["Overall_18"]["sensor_noise"][gkey]
        s4_rows.append([gkey, f"{c0['image_auroc']:.2f}/{c0['pixel_ap']:.2f}/{c0['aupro_30']:.2f}", f"{cg['image_auroc']:.2f}/{cg['pixel_ap']:.2f}/{cg['aupro_30']:.2f}", f"{cn['image_auroc']:.2f}/{cn['pixel_ap']:.2f}/{cn['aupro_30']:.2f}"])
    doc.add_table(
        ["EN-PHOT γ", "Clean I/P-AP/PRO", "Glare I/P-AP/PRO", "Noise I/P-AP/PRO"],
        s4_rows, [1920, 2480, 2480, 2480],
        en_title="Table S4. EN-PHOT regularization parameter γ sensitivity (Overall-18, ResNet-18, Coh_H2 baseline reference).",
        bold_rows={3}, font_pt=8.0,
    )

    # Table S5: Fast_P2 glare ablation (why excluded from v4 mainline)
    p27_o24 = p27["task1b_joint_zero_interference"]["summary_overall_24_clean_glare"]
    s5_rows = [
        ["Overall-24 (Glare): without Fast_P2", f"{p27_o24['v3_P1_MechC']['specular_glare']['mean_I_AUROC_sm']:.2f}", f"{p27_o24['v3_P1_MechC']['specular_glare']['mean_I_AUROC_cal']:.2f}", f"{p27_o24['v3_P1_MechC']['specular_glare']['mean_FPR_pct']:.2f}%"],
        ["Overall-24 (Glare): + Fast_P2", f"{p27_o24['v3_P1_FastP2_MechC']['specular_glare']['mean_I_AUROC_sm']:.2f}", f"{p27_o24['v3_P1_FastP2_MechC']['specular_glare']['mean_I_AUROC_cal']:.2f}", f"{p27_o24['v3_P1_FastP2_MechC']['specular_glare']['mean_FPR_pct']:.2f}%"],
        ["mvtec/cable (Glare): before → after Fast_P2", f"{p28['part2_fastp2_failure_autopsy']['mvtec/cable']['before_FastP2']['I_sm']:.2f} → {p28['part2_fastp2_failure_autopsy']['mvtec/cable']['after_FastP2']['I_sm']:.2f}", f"{p28['part2_fastp2_failure_autopsy']['mvtec/cable']['before_FastP2']['I_cal']:.2f} → {p28['part2_fastp2_failure_autopsy']['mvtec/cable']['after_FastP2']['I_cal']:.2f}", f"{p28['part2_fastp2_failure_autopsy']['mvtec/cable']['before_FastP2']['FPR_cal_pct']:.2f}% → {p28['part2_fastp2_failure_autopsy']['mvtec/cable']['after_FastP2']['FPR_cal_pct']:.2f}%"],
        ["mpdd/tubes (Glare): before → after Fast_P2", f"{p28['part2_fastp2_failure_autopsy']['mpdd/tubes']['before_FastP2']['I_sm']:.2f} → {p28['part2_fastp2_failure_autopsy']['mpdd/tubes']['after_FastP2']['I_sm']:.2f}", f"{p28['part2_fastp2_failure_autopsy']['mpdd/tubes']['before_FastP2']['I_cal']:.2f} → {p28['part2_fastp2_failure_autopsy']['mpdd/tubes']['after_FastP2']['I_cal']:.2f}", f"{p28['part2_fastp2_failure_autopsy']['mpdd/tubes']['before_FastP2']['FPR_cal_pct']:.2f}% → {p28['part2_fastp2_failure_autopsy']['mpdd/tubes']['after_FastP2']['FPR_cal_pct']:.2f}%"],
    ]
    doc.add_table(
        ["Controlled Fast_P2 Ablation Case", "I_sm", "I_cal", "FPR_cal"],
        s5_rows, [3660, 1900, 1900, 1900],
        en_title="Table S5. Single-frame RGB specular highlight suppression (Fast_P2) ablation demonstrating albedo–highlight ambiguity.",
        font_pt=7.9,
    )
    return doc


def write_internal_report(D: dict, qa_stats: dict) -> None:
    lines = [
        "# 内部科研证据核验报告（RI-SpecAD v4 → Elsevier OLE）",
        "",
        "> **注意**：本文件仅作内部溯源核查与后续实验扩展使用，**不上传至期刊投稿系统**。",
        "",
        "## 一、主要结论与原始结果文件映射",
        "- 数据完整性审计（24 类 9,240 张，0 损坏/0 MD5 重合）：`05_实验结果/dataset_audit.json`, `05_实验结果/mpdd_dataset_audit.json`",
        "- D4 等变与差分 0 泄漏审计（`opt=7.341e-5`, `P1=2.27e-7`, `MechC=0.0`, `probe=0.0`）：`05_实验结果/invariance_and_leakage_audit_v4.json`",
        "- Clean Overall-24、3 种子稳定性、200 次 Y-Scrambling：`05_实验结果/full_benchmark_v4_overall24.json`",
        "- 18 类 5 标准工况 + 2 项零触碰 OOD 噪声 + Clean p95 固定阈值漂移 + 1/2/4-shot：`05_实验结果/robustness_ood_fewshot_latency_v4.json`",
        "- 纯净空闲态 GPU / CPU-8T / CPU-1T 延迟与 200 图建库（零漂移缓存优化后 `max_abs_diff=0.0`）：`05_实验结果/latency_audit_v4_clean.json`",
        "- Stage 3 现代强基线（SimpleNet / EfficientAD-S）与 PaDiM 延迟：`05_实验结果/modern_baselines_comparison_v3.json`, `05_实验结果/stage3_autopsy_and_padim_v3.json`",
        "- LOOO 因果归因与 H2 双库证伪：`05_实验结果/prevalidation_looo_and_hypotheses.json`",
        "- Theory_T1 vs 维度失配反例（VarMatch / NNMatch）：`05_实验结果/pilot_v4_zero_constant_gate_and_btad01.json`",
        "- Fast_P2 眩光反照率歧义消融（Table S5）：`05_实验结果/pilot_v4_joint_fastp2_audit.json`, `05_实验结果/pilot_v4_zero_constant_gate_and_btad01.json`",
        "- EN-PHOT γ 敏感性平台（Table S4）：`05_实验结果/sensitivity_gamma_enphot_v3.json`",
        "",
        "## 二、自动化预审 QA 结果",
        "```json",
        json.dumps(qa_stats, indent=2, ensure_ascii=False),
        "```",
        "",
        "## 三、投稿前尚需作者本人确认的事项",
        "1. 在 `Title_Page_Editable.docx` 中填写真实作者顺序、英文姓名、单位全称、通讯邮箱、ORCID 与 CRediT 分工（**投稿前务必完成，正文文件不含作者占位符**）。",
        "2. 确认 GitHub 仓库（`https://github.com/liu3100853087-del/RI-SpecAD`）是否已公开访问，并在投稿系统上核验 `Code availability` 链接可打开。",
        "3. 在 Editorial Manager 中确认 *Optics and Lasers in Engineering* 是否勾选 `Subscription ($0)`、关闭浏览器自动翻译并单独上传 `Graphical_Abstract.png`、`Highlights.docx`、`Title_Page_Editable.docx`、`Manuscript_EN_Submission.docx`、`Supplementary_Material.docx`、`Cover_Letter.docx`。",
        "",
        "## 四、为后续真实光学微拍实验预留的“一键接入”扩展口",
        "`34_build_ole_submission_package.py` 已内置可选扩展检测钩子 `OPTIONAL_EXT_JSON = 05_实验结果/external_microcapture_v4.json`：",
        "1. 未来采集完成真实光学表面微拍数据集后，运行冻结的 **RI-SpecAD v4**（零调参）并将汇总写入 `05_实验结果/external_microcapture_v4.json`（含 `summary_en`, `summary_zh`, `table_headers`, `table_rows`, `col_widths`）。",
        "2. 重新运行 `python 04_Python分析与建模/34_build_ole_submission_package.py`，即可自动在正文插入 **`Section 3.6 Independent Physical Micro-Capture External Validation`** 与 **`Table 6`** 并同步刷新中英双语全部文档。",
        "3. 若同时增加新对比图 `Fig7_External_Microcapture.png`，在脚本 34 的 `if D['ext'] is not None:` 分支中追加一行 `doc.add_image(...)` 即可。",
    ]
    (OUT_DIR / "Internal_Evidence_Verification_Report.md").write_text("\n".join(lines), encoding="utf-8")


def run_qa(en_doc: AcademicDocx, title_doc: AcademicDocx, hl_doc: AcademicDocx, si_doc: AcademicDocx, cl_doc: AcademicDocx,
           abstract_en: str, keywords_en: list[str], hl_bullets: list[str]) -> dict:
    cjk_re = re.compile(r"[\u4e00-\u9fff]")
    banned = ["in recent years", "delve into", "pave the way", "paradigm shift", "seamlessly", "holistic", "unprecedented", "noteworthy", "meticulously"]
    todo_re = re.compile(r"(\[TODO\]|待补充|\bTBD\b|待确认)", re.IGNORECASE)

    en_files = {
        "Manuscript_EN": en_doc.full_text(),
        "Title_Page": title_doc.full_text(),
        "Highlights": hl_doc.full_text(),
        "Supplementary": si_doc.full_text(),
        "Cover_Letter": cl_doc.full_text(),
    }
    cjk_counts = {k: len(cjk_re.findall(v)) for k, v in en_files.items()}
    assert all(v == 0 for v in cjk_counts.values()), f"CJK leakage found: {cjk_counts}"

    abs_words = len(abstract_en.split())
    assert abs_words <= 200, f"Abstract too long: {abs_words} words (limit 200)"
    assert len(keywords_en) <= 6, f"Too many keywords: {len(keywords_en)}"
    hl_lens = [len(b) for b in hl_bullets]
    assert len(hl_bullets) == 5 and all(l <= 85 for l in hl_lens), f"Highlights violation: {hl_lens}"

    # Check zero TODO/TBD in submission docs (excluding Title_Page notes)
    for k in ("Manuscript_EN", "Highlights", "Supplementary", "Cover_Letter"):
        assert not todo_re.search(en_files[k]), f"Placeholder/TODO marker found in {k}"

    # Check banned AI cliches in Manuscript_EN
    low = en_files["Manuscript_EN"].lower()
    hits = [w for w in banned if w in low]
    assert not hits, f"Banned AI cliches found: {hits}"

    # Check strictly sequential citation first-appearance ordering [1]..[N] (excluding References list!)
    body_before_refs = en_files["Manuscript_EN"].split("\nReferences\n")[0]
    seen_order: list[int] = []
    for m in re.finditer(r"\[([0-9,\s–\-]+)\]", body_before_refs):
        raw = m.group(1)
        if re.match(r"^\d+,\s*\d+$", raw):
            # Handle [0, 1] mathematical interval explicitly!
            if raw.replace(" ", "") == "0,1":
                continue
        for tok in re.split(r"[,]", raw):
            tok = tok.strip()
            if not tok:
                continue
            if "–" in tok or "-" in tok:
                parts = re.split(r"[–\-]", tok)
                if len(parts) == 2 and parts[0].strip().isdigit() and parts[1].strip().isdigit():
                    a, b = int(parts[0]), int(parts[1])
                    if 1 <= a <= b <= len(REFS):
                        for x in range(a, b + 1):
                            if x not in seen_order:
                                seen_order.append(x)
            elif tok.isdigit():
                x = int(tok)
                if 1 <= x <= len(REFS) and x not in seen_order:
                    seen_order.append(x)
    expected = list(range(1, len(REFS) + 1))
    assert seen_order == expected, f"Citation sequence mismatch!\nGot:      {seen_order}\nExpected: {expected}"

    return {
        "cjk_counts_in_english_docs": cjk_counts,
        "abstract_word_count": abs_words,
        "abstract_limit": 200,
        "keyword_count": len(keywords_en),
        "highlights_char_lengths": hl_lens,
        "highlights_max_len": max(hl_lens),
        "highlights_limit": 85,
        "ai_cliche_hits": hits,
        "citations_count": len(REFS),
        "citations_strictly_sequential": True,
        "optional_external_hook_active": D["ext"] is not None,
    }


def main() -> None:
    global D
    D = load_all_data()
    en_doc, abs_en, kw_en = build_manuscript("en", D)
    zh_doc, _, _ = build_manuscript("zh", D)
    bi_doc, _, _ = build_manuscript("bilingual", D)
    title_doc = build_title_page()
    hl_doc, hl_bullets = build_highlights()
    cl_doc = build_cover_letter(D)
    si_doc = build_supplementary(D)

    qa = run_qa(en_doc, title_doc, hl_doc, si_doc, cl_doc, abs_en, kw_en, hl_bullets)

    en_doc.save(OUT_DIR / "Manuscript_EN_Submission.docx")
    zh_doc.save(OUT_DIR / "Manuscript_ZH_Chinese.docx")
    bi_doc.save(OUT_DIR / "Manuscript_Bilingual_Reference.docx")
    title_doc.save(OUT_DIR / "Title_Page_Editable.docx")
    hl_doc.save(OUT_DIR / "Highlights.docx")
    cl_doc.save(OUT_DIR / "Cover_Letter.docx")
    si_doc.save(OUT_DIR / "Supplementary_Material.docx")
    shutil.copy2(FIG_DIR / "Graphical_Abstract.png", OUT_DIR / "Graphical_Abstract.png")
    write_internal_report(D, qa)

    print("ALL QA ASSERTIONS PASSED!")
    print(json.dumps(qa, indent=2, ensure_ascii=False))
    print(f"Submission package written to: {OUT_DIR}")


if __name__ == "__main__":
    main()
