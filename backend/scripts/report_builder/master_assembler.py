# -*- coding: utf-8 -*-
"""
DeepShield AI: Master Document Assembler
Assembles all modules into backend/evaluation/reports/DeepShield_Final_Report.docx
Target: Exactly 60 Pages in Microsoft Word layout engine.
"""

import os
import sys
from docx import Document

from report_builder.helpers import configure_base_styles, configure_page_setup
from report_builder.front_matter import (
    add_annexure1_cover_or_title_page,
    add_annexure2_declaration_page,
    add_annexure3_certificate_page,
    add_acknowledgement_page,
    add_abstract_page,
    add_toc_page
)
from report_builder.chapter1 import add_chapter_1
from report_builder.chapter2 import add_chapter_2
from report_builder.chapter3 import add_chapter_3
from report_builder.chapter4 import add_chapter_4
from report_builder.chapter5 import add_chapter_5
from report_builder.chapter6 import add_chapter_6
from report_builder.chapter7 import add_chapter_7
from report_builder.conclusion_bib import (
    add_conclusion_and_recommendations,
    add_bibliography
)

def assemble_document(output_path="backend/evaluation/reports/DeepShield_Final_Report.docx"):
    print("=" * 80)
    print("DEEPSHIELD AI: GENERATING 60-PAGE FINAL PROJECT REPORT (.docx)")
    print(f"Output Target: {output_path}")
    print("Modifications: Headers Removed | Conclusion Elaborated | Target: Exactly 60 Pages")
    print("=" * 80)

    doc = Document()
    configure_base_styles(doc)

    print("[1/3] Assembling Mandatory Front Matter (Annexures 1, 2, 3, Acknowledgement, Abstract, TOC)...")
    add_annexure1_cover_or_title_page(doc, page_break_after=True)  # Page 1: Cover Page
    add_annexure1_cover_or_title_page(doc, page_break_after=True)  # Page 2: Title Page
    add_annexure2_declaration_page(doc)                            # Page 3: Declaration
    add_annexure3_certificate_page(doc)                            # Page 4: Certificate
    add_acknowledgement_page(doc)                                  # Page 5: Acknowledgement
    add_abstract_page(doc)                                         # Page 6: Abstract
    add_toc_page(doc)                                              # Page 7: Table of Contents & Lists

    print("[2/3] Assembling Chapters 1–7, Elaborated Conclusion & Recommendations, and Bibliography...")
    add_chapter_1(doc)                                             # Pages 8–11 (4 pages)
    add_chapter_2(doc)                                             # Pages 12–19 (8 pages)
    add_chapter_3(doc)                                             # Pages 20–25 (6 pages)
    add_chapter_4(doc)                                             # Pages 26–34 (9 pages)
    add_chapter_5(doc)                                             # Pages 35–45 (11 pages)
    add_chapter_6(doc)                                             # Pages 46–54 (9 pages)
    add_chapter_7(doc)                                             # Pages 55–57 (3 pages)
    add_conclusion_and_recommendations(doc)                         # Pages 58–59 (2 pages)
    add_bibliography(doc)                                          # Page 60 (1 page)

    print("[3/3] Configuring page setup: Removing running headers, applying centered footers...")
    configure_page_setup(doc)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc.save(output_path)
    print(f"Successfully generated: {output_path}")

    # Summary statistics
    total_paras = len(doc.paragraphs)
    total_tables = len(doc.tables)
    total_words = sum(len(p.text.split()) for p in doc.paragraphs)
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                total_words += sum(len(p.text.split()) for p in c.paragraphs)
    print(f"Total Paragraphs: {total_paras} | Total Tables: {total_tables} | Total Words: {total_words}")
    print(f"Estimated Page Count (~250 words/page w/ figures & tables): {total_words / 250:.1f} pages")
    print("\nOpen the Word file, press Ctrl+A then F9 to update the Table of Contents.")
    return doc

if __name__ == "__main__":
    assemble_document()
