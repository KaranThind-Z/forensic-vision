# -*- coding: utf-8 -*-
"""
DeepShield AI: Report Builder Helpers & Formatting Constants
"""

import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

# Formatting Constants
FONT_NAME = "Times New Roman"
TITLE_SIZE = Pt(22.0)
H1_SIZE = Pt(16.0)
H2_SIZE = Pt(14.0)
H3_SIZE = Pt(12.0)
BODY_SIZE = Pt(12.0)
LINE_SPACING = 1.485
MARGIN = Inches(1.0)
PAGE_TARGET = 60

COLOR_PRIMARY = RGBColor(15, 23, 42)       # Slate 900
COLOR_SECONDARY = RGBColor(30, 41, 59)     # Slate 800
COLOR_MUTED = RGBColor(71, 85, 105)        # Slate 600
COLOR_ACCENT = RGBColor(2, 132, 199)       # Sky 600

def sanitize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    replacements = {
        "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "--",
        "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2026": "...",
        "\u00a0": " ", "\u202f": " ", "\u2265": ">=", "\u2264": "<=", "\u2248": "~",
        "\u00b1": "+/-", "\u2192": "->", "\u2190": "<-", "\u00d7": "x",
    }
    for orig, repl in replacements.items():
        text = text.replace(orig, repl)
    return text

def set_cell_background(cell, color_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=70, bottom=70, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)

def set_table_borders(table, color="CBD5E1"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="none"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)

def add_page_break(doc):
    doc.add_page_break()

def configure_base_styles(doc):
    normal_style = doc.styles["Normal"]
    normal_style.font.name = FONT_NAME
    normal_style.font.size = BODY_SIZE
    normal_style.font.color.rgb = COLOR_PRIMARY
    normal_style.paragraph_format.line_spacing = LINE_SPACING
    normal_style.paragraph_format.space_after = Pt(3.2)
    normal_style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

def add_centered_line(doc, text, size_pt, bold=False, italic=False, space_before=0, space_after=4, color=COLOR_PRIMARY):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run(sanitize_text(text))
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return p

def add_chapter(doc, number: int, title: str):
    doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run_num = p.add_run(f"CHAPTER {number}\n")
    run_num.font.name = FONT_NAME
    run_num.font.size = H1_SIZE
    run_num.font.bold = True
    run_num.font.color.rgb = COLOR_PRIMARY
    run_title = p.add_run(sanitize_text(title.upper()))
    run_title.font.name = FONT_NAME
    run_title.font.size = H1_SIZE
    run_title.font.bold = True
    run_title.font.color.rgb = COLOR_PRIMARY
    return p

def add_major_unnumbered_heading(doc, title: str, page_break_before=True):
    if page_break_before:
        doc.add_page_break()
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(8)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(sanitize_text(title.upper()))
    run.font.name = FONT_NAME
    run.font.size = H1_SIZE
    run.font.bold = True
    run.font.color.rgb = COLOR_PRIMARY
    return p

def add_section(doc, number: str, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(f"{number}  {sanitize_text(title)}")
    run.font.name = FONT_NAME
    run.font.size = H2_SIZE
    run.font.bold = True
    run.font.color.rgb = COLOR_SECONDARY
    return p

def add_subsection(doc, number: str, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(f"{number}  {sanitize_text(title)}")
    run.font.name = FONT_NAME
    run.font.size = H3_SIZE
    run.font.bold = True
    run.font.italic = True
    run.font.color.rgb = COLOR_SECONDARY
    return p

def add_body_paragraph(doc, text: str, space_after=3.2, line_spacing=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing if line_spacing else LINE_SPACING
    run = p.add_run(sanitize_text(text))
    run.font.name = FONT_NAME
    run.font.size = BODY_SIZE
    run.font.color.rgb = COLOR_PRIMARY
    return p

def add_code_extract(doc, code_text: str, caption: str):
    p_cap = doc.add_paragraph()
    p_cap.paragraph_format.space_before = Pt(4)
    p_cap.paragraph_format.space_after = Pt(2)
    p_cap.paragraph_format.keep_with_next = True
    run_cap = p_cap.add_run(sanitize_text(caption))
    run_cap.font.name = FONT_NAME
    run_cap.font.size = Pt(9.5)
    run_cap.font.bold = True
    run_cap.font.color.rgb = COLOR_SECONDARY

    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_background(cell, "F8FAFC")
    set_cell_margins(cell, top=80, bottom=80, left=120, right=120)

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.05
    run = p.add_run(sanitize_text(code_text))
    run.font.name = "Courier New"
    run.font.size = Pt(8.5)
    run.font.color.rgb = COLOR_PRIMARY

    p_post = doc.add_paragraph()
    p_post.paragraph_format.space_before = Pt(0)
    p_post.paragraph_format.space_after = Pt(3)

def add_callout(doc, text: str, title="KEY TECHNICAL INSIGHT:"):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_background(cell, "F1F5F9")
    set_cell_margins(cell, top=80, bottom=80, left=120, right=120)

    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="0284C7"/>'
        f'<w:top w:val="none"/>'
        f'<w:bottom w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(tcBorders)

    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.15
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    rt = p.add_run(f"{sanitize_text(title)} ")
    rt.font.name = FONT_NAME
    rt.font.size = Pt(10.5)
    rt.font.bold = True
    rt.font.color.rgb = COLOR_ACCENT

    rb = p.add_run(sanitize_text(text))
    rb.font.name = FONT_NAME
    rb.font.size = Pt(10.5)
    rb.font.italic = True
    rb.font.color.rgb = COLOR_PRIMARY

    p_post = doc.add_paragraph()
    p_post.paragraph_format.space_before = Pt(0)
    p_post.paragraph_format.space_after = Pt(3)

def add_equation(doc, equation_text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.15
    run = p.add_run(sanitize_text(equation_text))
    run.font.name = "Cambria Math"
    run.font.size = Pt(11.0)
    run.font.bold = True
    run.font.color.rgb = COLOR_SECONDARY
    return p

def add_table(doc, headers, rows, caption: str, col_widths=None, font_size=9.0):
    if caption:
        p_cap = doc.add_paragraph()
        p_cap.paragraph_format.space_before = Pt(5)
        p_cap.paragraph_format.space_after = Pt(2)
        p_cap.paragraph_format.keep_with_next = True
        run_cap = p_cap.add_run(sanitize_text(caption))
        run_cap.font.name = FONT_NAME
        run_cap.font.size = Pt(9.5)
        run_cap.font.bold = True
        run_cap.font.color.rgb = COLOR_SECONDARY

    num_rows = len(rows) + 1
    num_cols = len(headers)
    tbl = doc.add_table(rows=num_rows, cols=num_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl, "CBD5E1")

    hdr_row = tbl.rows[0]
    hdr_trPr = hdr_row._tr.get_or_add_trPr()
    hdr_trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))

    for col_idx, header_text in enumerate(headers):
        cell = hdr_row.cells[col_idx]
        set_cell_background(cell, "0F172A")
        set_cell_margins(cell, top=70, bottom=70, left=80, right=80)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.05
        run = p.add_run(sanitize_text(header_text))
        run.font.name = FONT_NAME
        run.font.size = Pt(font_size)
        run.font.bold = True
        run.font.color.rgb = RGBColor(255, 255, 255)

    for row_idx, row_data in enumerate(rows):
        row = tbl.rows[row_idx + 1]
        bg_color = "F8FAFC" if row_idx % 2 == 1 else "FFFFFF"
        for col_idx, val in enumerate(row_data):
            cell = row.cells[col_idx]
            if bg_color != "FFFFFF":
                set_cell_background(cell, bg_color)
            set_cell_margins(cell, top=50, bottom=50, left=80, right=80)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.05
            run = p.add_run(sanitize_text(str(val)))
            run.font.name = FONT_NAME
            run.font.size = Pt(font_size)
            run.font.color.rgb = COLOR_PRIMARY

    if col_widths:
        for row in tbl.rows:
            for idx, width in enumerate(col_widths):
                if idx < len(row.cells):
                    row.cells[idx].width = Inches(width)

    p_post = doc.add_paragraph()
    p_post.paragraph_format.space_before = Pt(0)
    p_post.paragraph_format.space_after = Pt(3)

def add_diagram(doc, image_path: str, caption: str, width_inches=5.8):
    if not os.path.exists(image_path):
        p_err = doc.add_paragraph()
        p_err.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p_err.add_run(f"[Diagram pending: {image_path}]")
        run.font.name = FONT_NAME
        run.font.size = Pt(10.0)
        run.font.italic = True
        return

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(5)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run_img = p_img.add_run()
    run_img.add_picture(image_path, width=Inches(width_inches))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(1)
    p_cap.paragraph_format.space_after = Pt(4)
    run_cap = p_cap.add_run(sanitize_text(caption))
    run_cap.font.name = FONT_NAME
    run_cap.font.size = Pt(9.5)
    run_cap.font.bold = True
    run_cap.font.color.rgb = COLOR_SECONDARY

def add_toc_field(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.15
    
    r1 = p.add_run()
    fld1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    r1._r.append(fld1)
    
    r2 = p.add_run()
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> TOC \o "1-3" \h \z \u </w:instrText>' % nsdecls("w"))
    r2._r.append(instr)
    
    r3 = p.add_run()
    fld2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    r3._r.append(fld2)
    
    r4 = p.add_run()
    fld3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    r4._r.append(fld3)

def configure_page_setup(doc):
    for section in doc.sections:
        section.page_width = Inches(8.27)
        section.page_height = Inches(11.69)
        section.top_margin = MARGIN
        section.bottom_margin = MARGIN
        section.left_margin = MARGIN
        section.right_margin = MARGIN
        section.different_first_page_header_footer = True

        header = section.header
        header.is_linked_to_previous = False
        if header.paragraphs:
            header.paragraphs[0].text = ""

        if section.first_page_header.paragraphs:
            section.first_page_header.paragraphs[0].text = ""
        if section.first_page_footer.paragraphs:
            section.first_page_footer.paragraphs[0].text = ""

        footer = section.footer
        p_ftr = footer.paragraphs[0]
        p_ftr.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_ftr.paragraph_format.space_before = Pt(2)
        r_lbl = p_ftr.add_run("Page ")
        r_lbl.font.name = FONT_NAME
        r_lbl.font.size = Pt(10.0)
        r_lbl.font.color.rgb = COLOR_MUTED

        fld1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
        instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
        fld2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
        fld3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
        run_pg = p_ftr.add_run()
        run_pg.font.name = FONT_NAME
        run_pg.font.size = Pt(10.0)
        run_pg.font.color.rgb = COLOR_MUTED
        run_pg._r.extend([fld1, instr, fld2, fld3])
