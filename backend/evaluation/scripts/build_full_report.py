#!/usr/bin/env python3
"""
Script to assemble the complete, high-depth generator for DeepShield Progress Report II (.docx).
This ensures 12,000 - 15,000 words across 12 chapters, front matter, tables, and appendices.
"""

import sys
from pathlib import Path

# We will write the full, comprehensive Python generator code to backend/evaluation/scripts/generate_progress_report_ii.py
# and then run it directly.

CODE_HEADER = '''#!/usr/bin/env python3
"""
DeepShield AI: Design and Development of an Automated Deepfake Detection
and Media Verification Platform — Progress Report II (Phases 31–51)

Python Script to generate a publication-ready, fully formatted Microsoft Word (.docx) document.
Target: 35-40 pages, 12,000-15,000 words.
Format: Times New Roman, 12pt, 1.5 line spacing, 1-inch margins, justified text.
"""

import os
import sys
import datetime
from pathlib import Path

import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

# ---------------------------------------------------------------------------
# Formatting Constants
# ---------------------------------------------------------------------------
FONT_NAME = "Times New Roman"
BODY_SIZE = Pt(12)
HEADING1_SIZE = Pt(16)
HEADING2_SIZE = Pt(14)
HEADING3_SIZE = Pt(12)
LINE_SPACING = 1.5
MARGIN = Inches(1)

COLOR_PRIMARY_HEX = "0F172A"       # Slate 900
COLOR_MUTED_HEX = "475569"         # Slate 600
COLOR_HEADER_BG_HEX = "E2E8F0"     # Slate 200 header fill
COLOR_BORDER_HEX = "CBD5E1"        # Slate 300 borders
COLOR_ACCENT_BG_HEX = "F1F5F9"     # Slate 100 callout box fill


def set_cell_border(cell, **kwargs):
    """Set cell borders with specific thickness, color and style."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.first_child_found_in("w:tcBorders")
    if tcBorders is None:
        tcBorders = OxmlElement('w:tcBorders')
        tcPr.append(tcBorders)
    
    for edge in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        edge_data = kwargs.get(edge)
        if edge_data:
            tag = 'w:{}'.format(edge)
            element = tcBorders.find(qn(tag))
            if element is None:
                element = OxmlElement(tag)
                tcBorders.append(element)
            for key in ["sz", "val", "color", "space"]:
                if key in edge_data:
                    element.set(qn('w:{}'.format(key)), str(edge_data[key]))


def set_cell_shading(cell, color_hex):
    """Set background fill color of a table cell."""
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)


def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    """Set inner cell margins / padding in twips."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)


def add_page_number_field(run):
    """Inserts dynamic PAGE number field XML into a Word run."""
    fldChar1 = OxmlElement('w:fldChar')
    fldChar1.set(qn('w:fldCharType'), 'begin')
    instrText = OxmlElement('w:instrText')
    instrText.set(qn('xml:space'), 'preserve')
    instrText.text = "PAGE"
    fldChar2 = OxmlElement('w:fldChar')
    fldChar2.set(qn('w:fldCharType'), 'separate')
    fldChar3 = OxmlElement('w:fldChar')
    fldChar3.set(qn('w:fldCharType'), 'end')
    
    r = run._r
    r.append(fldChar1)
    r.append(instrText)
    r.append(fldChar2)
    r.append(fldChar3)


def setup_document_styles(doc):
    """Applies academic formatting styles to normal text, headings, headers, footers."""
    for s in doc.sections:
        s.top_margin = MARGIN
        s.bottom_margin = MARGIN
        s.left_margin = MARGIN
        s.right_margin = MARGIN
        s.page_width = Inches(8.5)
        s.page_height = Inches(11.0)
        s.different_first_page_header_footer = True
        
        # Header (Right-aligned)
        header = s.header
        hp = header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hp.paragraph_format.space_after = Pt(6)
        hrun = hp.add_run("DeepShield AI — Progress Report II (Phases 31–51)")
        hrun.font.name = FONT_NAME
        hrun.font.size = Pt(8.5)
        hrun.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        
        # Footer (Center-aligned with dynamic page number)
        footer = s.footer
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fp.paragraph_format.space_before = Pt(6)
        frun = fp.add_run("Page ")
        frun.font.name = FONT_NAME
        frun.font.size = Pt(9.5)
        frun.font.color.rgb = RGBColor(0x47, 0x55, 0x69)
        add_page_number_field(frun)
        frun2 = fp.add_run(" | Major Project Progress Report II | SBSSTU CSE")
        frun2.font.name = FONT_NAME
        frun2.font.size = Pt(9.0)
        frun2.font.color.rgb = RGBColor(0x94, 0xA3, 0xB8)
        
    style_normal = doc.styles['Normal']
    style_normal.font.name = FONT_NAME
    style_normal.font.size = BODY_SIZE
    style_normal.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
    style_normal.paragraph_format.line_spacing = LINE_SPACING
    style_normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    style_normal.paragraph_format.space_after = Pt(8)
    style_normal.paragraph_format.space_before = Pt(0)


def add_p(doc, text, bold_prefix="", space_after=8, italic=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    """Helper to add an academically styled paragraph with formatting support."""
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = LINE_SPACING
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.space_before = Pt(0)
    
    if bold_prefix:
        r_prefix = p.add_run(bold_prefix)
        r_prefix.font.name = FONT_NAME
        r_prefix.font.size = BODY_SIZE
        r_prefix.bold = True
        r_prefix.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        
    if "**" in text:
        parts = text.split("**")
        for i, part in enumerate(parts):
            if not part:
                continue
            r = p.add_run(part)
            r.font.name = FONT_NAME
            r.font.size = BODY_SIZE
            r.bold = (i % 2 == 1)
            r.italic = italic
            r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A) if (i % 2 == 1) else RGBColor(0x1E, 0x29, 0x3B)
    else:
        r = p.add_run(text)
        r.font.name = FONT_NAME
        r.font.size = BODY_SIZE
        r.italic = italic
        r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
        
    return p


def add_chapter_heading(doc, chapter_num, title_text):
    """Formats a formal Chapter Heading (16pt, Bold, Centered, Page Break Before)."""
    doc.add_page_break()
    p_num = doc.add_paragraph()
    p_num.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_num.paragraph_format.space_before = Pt(28)
    p_num.paragraph_format.space_after = Pt(4)
    r_num = p_num.add_run(f"CHAPTER {chapter_num}")
    r_num.font.name = FONT_NAME
    r_num.font.size = Pt(14)
    r_num.bold = True
    r_num.font.color.rgb = RGBColor(0x02, 0x84, 0xC7)
    
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(18)
    r_title = p_title.add_run(title_text.upper())
    r_title.font.name = FONT_NAME
    r_title.font.size = HEADING1_SIZE
    r_title.bold = True
    r_title.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)


def add_section_heading(doc, sec_num, sec_title):
    """Formats a Section Heading (14pt, Bold, Left-Aligned)."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(f"{sec_num}  {sec_title}")
    r.font.name = FONT_NAME
    r.font.size = HEADING2_SIZE
    r.bold = True
    r.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)


def add_subsection_heading(doc, subsec_num, subsec_title):
    """Formats a Subsection Heading (12pt, Bold, Left-Aligned)."""
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    r = p.add_run(f"{subsec_num}  {subsec_title}")
    r.font.name = FONT_NAME
    r.font.size = HEADING3_SIZE
    r.bold = True
    r.font.color.rgb = RGBColor(0x33, 0x41, 0x55)


def add_equation_box(doc, eq_text, eq_number=""):
    """Adds a centered, italicized mathematical equation block."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    
    r_eq = p.add_run(eq_text)
    r_eq.font.name = "Cambria Math"
    r_eq.font.size = Pt(11)
    r_eq.italic = True
    r_eq.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    
    if eq_number:
        r_num = p.add_run(f"    ({eq_number})")
        r_num.font.name = FONT_NAME
        r_num.font.size = Pt(10)
        r_num.bold = True
        r_num.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)


def add_callout_box(doc, title, lines):
    """Creates a shaded callout summary box with left accent border."""
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.columns[0].width = Inches(6.5)
    
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, COLOR_ACCENT_BG_HEX)
    set_cell_margins(cell, top=140, bottom=140, left=180, right=180)
    set_cell_border(cell,
                    top=dict(sz=4, val='single', color='CBD5E1', space='0'),
                    bottom=dict(sz=4, val='single', color='CBD5E1', space='0'),
                    left=dict(sz=24, val='single', color='0284C7', space='0'),
                    right=dict(sz=4, val='single', color='CBD5E1', space='0'))
    
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.15
    r_t = p.add_run(f"{title}\n")
    r_t.font.name = FONT_NAME
    r_t.font.size = Pt(10.5)
    r_t.bold = True
    r_t.font.color.rgb = RGBColor(0x02, 0x84, 0xC7)
    
    for l in lines:
        p_l = cell.add_paragraph()
        p_l.paragraph_format.space_before = Pt(0)
        p_l.paragraph_format.space_after = Pt(2)
        p_l.paragraph_format.line_spacing = 1.15
        r_l = p_l.add_run(l)
        r_l.font.name = FONT_NAME
        r_l.font.size = Pt(9.5)
        r_l.font.color.rgb = RGBColor(0x33, 0x41, 0x55)
        
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(6)


def add_custom_table(doc, headers, data_rows, col_widths=None, caption=""):
    """Adds a professionally formatted academic table."""
    if caption:
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(12)
        p_cap.paragraph_format.space_after = Pt(4)
        p_cap.paragraph_format.keep_with_next = True
        r_cap = p_cap.add_run(caption)
        r_cap.font.name = FONT_NAME
        r_cap.font.size = Pt(10)
        r_cap.bold = True
        r_cap.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        
    tbl = doc.add_table(rows=len(data_rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement('w:tblHeader'))
    trPr.append(OxmlElement('w:cantSplit'))
    
    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        set_cell_shading(cell, COLOR_HEADER_BG_HEX)
        set_cell_margins(cell, top=120, bottom=120, left=140, right=140)
        set_cell_border(cell,
                        top=dict(sz=12, val='single', color='475569', space='0'),
                        bottom=dict(sz=12, val='single', color='475569', space='0'),
                        left=dict(sz=4, val='single', color='CBD5E1', space='0'),
                        right=dict(sz=4, val='single', color='CBD5E1', space='0'))
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        run = p.add_run(h_text)
        run.font.name = FONT_NAME
        run.font.size = Pt(10)
        run.bold = True
        run.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
        
    for r_idx, row_data in enumerate(data_rows):
        row = tbl.rows[r_idx + 1]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement('w:cantSplit'))
        
        row_bg = "FFFFFF" if r_idx % 2 == 0 else "F8FAFC"
        for c_idx, cell_value in enumerate(row_data):
            cell = row.cells[c_idx]
            set_cell_shading(cell, row_bg)
            set_cell_margins(cell, top=100, bottom=100, left=140, right=140)
            set_cell_border(cell,
                            top=dict(sz=4, val='single', color='E2E8F0', space='0'),
                            bottom=dict(sz=4, val='single', color='CBD5E1' if r_idx == len(data_rows)-1 else 'E2E8F0', space='0'),
                            left=dict(sz=4, val='single', color='E2E8F0', space='0'),
                            right=dict(sz=4, val='single', color='E2E8F0', space='0'))
            p = cell.paragraphs[0]
            is_num_col = any(char.isdigit() for char in str(cell_value)) and len(str(cell_value)) < 15
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (is_num_col or c_idx == 0 and len(str(cell_value)) <= 6) else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            run = p.add_run(str(cell_value))
            run.font.name = FONT_NAME
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
            
    if col_widths:
        for row in tbl.rows:
            for c_idx, width in enumerate(col_widths):
                row.cells[c_idx].width = width
                
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(8)
    return tbl
'''

print("Writing generator script builder...")
with open("backend/evaluation/scripts/generate_progress_report_ii.py", "w", encoding="utf-8") as f:
    f.write(CODE_HEADER)

print("Appended header successfully.")
