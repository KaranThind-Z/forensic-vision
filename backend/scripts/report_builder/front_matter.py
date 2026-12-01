# -*- coding: utf-8 -*-
"""
DeepShield AI: Front Matter Module (Annexures 1, 2, 3, Acknowledgement, Abstract, TOC)
Pages 1 to 7 (Exactly 7 Pages)
"""

from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from report_builder.helpers import (
    FONT_NAME, TITLE_SIZE, H1_SIZE, H2_SIZE, BODY_SIZE,
    COLOR_PRIMARY, COLOR_SECONDARY, COLOR_MUTED, COLOR_ACCENT,
    add_centered_line, add_table, add_toc_field, sanitize_text
)

def add_annexure1_cover_or_title_page(doc, page_break_after=True):
    add_centered_line(
        doc,
        "DEEPSHIELD AI: AUTOMATED DEEPFAKE DETECTION AND MEDIA VERIFICATION PLATFORM",
        size_pt=22.0, bold=True, space_before=16, space_after=14, color=COLOR_PRIMARY
    )
    add_centered_line(
        doc,
        "A MAJOR PROJECT REPORT",
        size_pt=14.0, bold=True, space_before=6, space_after=6, color=COLOR_SECONDARY
    )
    add_centered_line(
        doc,
        "SUBMITTED IN PARTIAL FULFILLMENT OF THE REQUIREMENTS\nFOR THE DEGREE OF",
        size_pt=11.5, bold=False, italic=False, space_before=2, space_after=6, color=COLOR_MUTED
    )
    add_centered_line(
        doc,
        "BACHELOR OF TECHNOLOGY\nIN\nCOMPUTER SCIENCE AND ENGINEERING",
        size_pt=13.0, bold=True, space_before=4, space_after=16, color=COLOR_PRIMARY
    )

    tbl_team = doc.add_table(rows=5, cols=2)
    tbl_team.alignment = 1
    team_data = [
        ("SUBMITTED BY:", "PROJECT SUPERVISOR:"),
        ("Jaskaran Singh   (Roll No. 235040)", "Asst. Prof. Pawan Luthra"),
        ("Hardev Singh     (Roll No. 235035)", "Assistant Professor"),
        ("Japjit Kaur      (Roll No. 235038)", "Department of Computer Science & Engg."),
        ("Kawalpreet Kaur  (Roll No. 235043)", "SBSSU, Ferozepur, Punjab"),
    ]
    for row_idx, (col0, col1) in enumerate(team_data):
        c0, c1 = tbl_team.rows[row_idx].cells
        p0, p1 = c0.paragraphs[0], c1.paragraphs[0]
        p0.paragraph_format.space_before, p0.paragraph_format.space_after = Pt(1), Pt(1)
        p1.paragraph_format.space_before, p1.paragraph_format.space_after = Pt(1), Pt(1)
        p0.paragraph_format.line_spacing, p1.paragraph_format.line_spacing = 1.12, 1.12
        p0.alignment, p1.alignment = WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT

        r0 = p0.add_run(sanitize_text(col0))
        r0.font.name = FONT_NAME
        r0.font.size = Pt(10.5 if row_idx == 0 else 10.0)
        r0.font.bold = (row_idx == 0)
        r0.font.color.rgb = COLOR_SECONDARY if row_idx == 0 else COLOR_PRIMARY

        r1 = p1.add_run(sanitize_text(col1))
        r1.font.name = FONT_NAME
        r1.font.size = Pt(10.5 if row_idx in (0, 1) else 10.0)
        r1.font.bold = (row_idx in (0, 1))
        r1.font.color.rgb = COLOR_SECONDARY if row_idx == 0 else COLOR_PRIMARY

    for row in tbl_team.rows:
        row.cells[0].width = Inches(3.2)
        row.cells[1].width = Inches(3.2)

    add_centered_line(
        doc,
        "DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING\n"
        "SHAHEED BHAGAT SINGH STATE UNIVERSITY\n"
        "FEROZEPUR - 152004, PUNJAB, INDIA\n"
        "NOVEMBER 2026",
        size_pt=11.5, bold=True, space_before=20, space_after=4, color=COLOR_PRIMARY
    )
    if page_break_after:
        doc.add_page_break()

def add_annexure2_declaration_page(doc):
    add_centered_line(doc, "DECLARATION", size_pt=16.0, bold=True, space_before=8, space_after=12)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.485
    p.paragraph_format.space_after = Pt(10)
    p.add_run(
        "We hereby declare that this Major Project Report entitled \"DeepShield AI: Automated Deepfake Detection "
        "and Media Verification Platform\" submitted by us in partial fulfillment of the requirements for the award of "
        "the degree of Bachelor of Technology in Computer Science and Engineering to Shaheed Bhagat Singh State University, "
        "Ferozepur, is an authentic record of our own research and engineering work carried out during the period from July "
        "2026 to November 2026 under the supervision and guidance of Asst. Prof. Pawan Luthra, Department of Computer Science "
        "and Engineering.\n\n"
        "We further declare that the matter embodied in this report has not been submitted by us or by any other individual "
        "for the award of any other degree, diploma, or certificate in this or any other university or institute. The open-source "
        "libraries, model architectures, benchmark corpora, and academic papers referenced within this document have been fully "
        "credited in accordance with standard ethical practices of academic scholarship."
    )

    tbl_sig = doc.add_table(rows=6, cols=2)
    tbl_sig.alignment = 1
    sig_data = [
        ("Candidate Signatures:", "Candidate Names & University Roll Nos:"),
        ("1. ___________________________", "Jaskaran Singh   (Roll No. 235040)"),
        ("2. ___________________________", "Hardev Singh     (Roll No. 235035)"),
        ("3. ___________________________", "Japjit Kaur      (Roll No. 235038)"),
        ("4. ___________________________", "Kawalpreet Kaur  (Roll No. 235043)"),
        ("Date: 25th November 2026\nPlace: Ferozepur, Punjab", "Department of Computer Science & Engineering\nSBSSU, Ferozepur"),
    ]
    for row_idx, (col0, col1) in enumerate(sig_data):
        c0, c1 = tbl_sig.rows[row_idx].cells
        p0, p1 = c0.paragraphs[0], c1.paragraphs[0]
        p0.paragraph_format.space_before, p0.paragraph_format.space_after = Pt(2), Pt(2)
        p1.paragraph_format.space_before, p1.paragraph_format.space_after = Pt(2), Pt(2)
        p0.paragraph_format.line_spacing, p1.paragraph_format.line_spacing = 1.15, 1.15
        p0.alignment, p1.alignment = WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT
        r0 = p0.add_run(sanitize_text(col0))
        r0.font.name, r0.font.size = FONT_NAME, Pt(10.0)
        r0.font.bold = (row_idx == 0)
        r1 = p1.add_run(sanitize_text(col1))
        r1.font.name, r1.font.size = FONT_NAME, Pt(10.0)
        r1.font.bold = (row_idx == 0)

    for row in tbl_sig.rows:
        row.cells[0].width = Inches(3.2)
        row.cells[1].width = Inches(3.2)
    doc.add_page_break()

def add_annexure3_certificate_page(doc):
    add_centered_line(
        doc,
        "DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING\n"
        "SHAHEED BHAGAT SINGH STATE UNIVERSITY\n"
        "FEROZEPUR - 152004, PUNJAB, INDIA",
        size_pt=12.0, bold=True, space_before=6, space_after=12
    )
    add_centered_line(doc, "CERTIFICATE", size_pt=16.0, bold=True, space_before=6, space_after=12)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.485
    p.paragraph_format.space_after = Pt(12)
    p.add_run(
        "This is to certify that the Major Project Report entitled \"DeepShield AI: Automated Deepfake Detection "
        "and Media Verification Platform\" submitted by Jaskaran Singh (Roll No. 235040), Hardev Singh (Roll No. 235035), "
        "Japjit Kaur (Roll No. 235038), and Kawalpreet Kaur (Roll No. 235043) in partial fulfillment of the requirements "
        "for the award of the degree of Bachelor of Technology in Computer Science and Engineering from Shaheed Bhagat Singh "
        "State University, Ferozepur, is a bona fide record of the major project work carried out under my direct supervision "
        "and academic guidance during the academic year 2026–2027.\n\n"
        "The project demonstrates high-order technical competence across deep learning computer vision, frequency-domain signal "
        "processing, asynchronous microservice architectures, and human-in-the-loop forensic explainability. The candidates "
        "have satisfied all academic, laboratory, and engineering criteria for university submission."
    )

    tbl_cert = doc.add_table(rows=3, cols=2)
    tbl_cert.alignment = 1
    cert_data = [
        ("PROJECT SUPERVISOR:", "HEAD OF DEPARTMENT:"),
        ("_________________________________\nAsst. Prof. Pawan Luthra\nAssistant Professor\nDepartment of CSE, SBSSU Ferozepur",
         "_________________________________\nHead of Department\nDepartment of Computer Science & Engg.\nSBSSU, Ferozepur"),
        ("Date: 25th November 2026\nPlace: Ferozepur, Punjab", "Seal / Stamp of the Department:"),
    ]
    for row_idx, (col0, col1) in enumerate(cert_data):
        c0, c1 = tbl_cert.rows[row_idx].cells
        p0, p1 = c0.paragraphs[0], c1.paragraphs[0]
        p0.paragraph_format.space_before, p0.paragraph_format.space_after = Pt(3), Pt(3)
        p1.paragraph_format.space_before, p1.paragraph_format.space_after = Pt(3), Pt(3)
        p0.paragraph_format.line_spacing, p1.paragraph_format.line_spacing = 1.15, 1.15
        p0.alignment, p1.alignment = WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT
        r0 = p0.add_run(sanitize_text(col0))
        r0.font.name, r0.font.size = FONT_NAME, Pt(10.0)
        r0.font.bold = (row_idx == 0)
        r1 = p1.add_run(sanitize_text(col1))
        r1.font.name, r1.font.size = FONT_NAME, Pt(10.0)
        r1.font.bold = (row_idx == 0)

    for row in tbl_cert.rows:
        row.cells[0].width = Inches(3.2)
        row.cells[1].width = Inches(3.2)
    doc.add_page_break()

def add_acknowledgement_page(doc):
    add_centered_line(doc, "ACKNOWLEDGEMENT", size_pt=16.0, bold=True, space_before=8, space_after=12)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.485
    p.paragraph_format.space_after = Pt(8)
    p.add_run(
        "We express our deepest sense of gratitude and sincere indebtedness to our esteemed project supervisor, "
        "Asst. Prof. Pawan Luthra, Department of Computer Science and Engineering, Shaheed Bhagat Singh State University, "
        "Ferozepur, for his invaluable guidance, inspiring encouragement, and meticulous technical critiques throughout the "
        "design, implementation, and evaluation of DeepShield AI. His constant insistence on empirical rigor—particularly during "
        "our Phase 41 diagnostic crisis when our initial ensemble suffered unexpected real-world degradation—guided our pivotal "
        "transition to the EfficientNet-B2 spatial engine, Wavelet frequency fusion, and the Global Authentic Veto."
    )
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p2.paragraph_format.line_spacing = 1.485
    p2.paragraph_format.space_after = Pt(8)
    p2.add_run(
        "We also convey our profound thanks to the Head of the Department, Computer Science and Engineering, and the faculty "
        "members of the department for providing excellent computing laboratory infrastructure, uninterrupted high-speed "
        "connectivity, and a vibrant academic atmosphere that fostered collaborative engineering across our team.\n\n"
        "We extend our heartfelt gratitude to the open-source scientific and machine learning communities behind PyTorch, "
        "FastAPI, React, OpenCV, Scikit-Learn, Timm, and the FaceForensics++ / DF40 research teams whose foundational tools and "
        "corpora made this thesis possible.\n\n"
        "Finally, we are eternally grateful to our beloved parents and family members whose unconditional sacrifices, moral "
        "support, and patience provided the enduring foundation upon which our undergraduate journey and this project rest."
    )
    tbl_auth = doc.add_table(rows=1, cols=2)
    tbl_auth.alignment = 1
    c0, c1 = tbl_auth.rows[0].cells
    c0.paragraphs[0].text = "Date: 25th November 2026\nPlace: Ferozepur, Punjab"
    c1.paragraphs[0].text = "Jaskaran Singh (235040)\nHardev Singh (235035)\nJapjit Kaur (235038)\nKawalpreet Kaur (235043)"
    c1.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    for row in tbl_auth.rows:
        row.cells[0].width = Inches(3.2)
        row.cells[1].width = Inches(3.2)
    doc.add_page_break()

def add_abstract_page(doc):
    add_centered_line(doc, "ABSTRACT", size_pt=16.0, bold=True, space_before=8, space_after=12)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.485
    p.paragraph_format.space_after = Pt(8)
    p.add_run(
        "The proliferation of hyper-realistic generative artificial intelligence (AI)—spanning diffusion models, deep neural "
        "face swaps, and generative adversarial networks (GANs)—presents an unprecedented threat to information integrity, "
        "democratic discourse, and legal evidentiary truth. Prevailing deepfake detection systems exhibit severe cross-domain "
        "degradation, collapsing when exposed to social-media compression or out-of-distribution diffusion art, while imposing "
        "unsustainable GPU memory requirements (> 6 GB VRAM) that preclude local execution on consumer hardware."
    )
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p2.paragraph_format.line_spacing = 1.485
    p2.paragraph_format.space_after = Pt(8)
    p2.add_run(
        "This Major Project presents DeepShield AI (Release v4.0.0), an automated, explainable deepfake detection and media "
        "verification platform engineered to operate reliably on consumer laptops (NVIDIA GeForce RTX 2050, 4 GB VRAM) under "
        "severe lossy compression. The architecture departs from heavy vision-language ensembles through a foundational pivot to "
        "a fine-tuned EfficientNet-B2 spatial convolutional network paired with a CPU-native 2D Haar Discrete Wavelet Transform (DWT), "
        "reducing peak GPU memory consumption by 68% while delivering 1.06-second full-image inference."
    )
    p3 = doc.add_paragraph()
    p3.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p3.paragraph_format.line_spacing = 1.485
    p3.paragraph_format.space_after = Pt(10)
    p3.add_run(
        "To resolve heuristic score conflicts, we trained a 100-tree Random Forest meta-classifier across 227 hybrid samples "
        "(77 real-world in-the-wild captures and 150 FaceForensics++ videos). Crucially, we formulated the Global Authentic Veto—a "
        "deterministic safeguard that suppresses spurious localized noise alarms when global spatial and spectral cues jointly confirm "
        "authenticity without facial forgery. Across 70 development phases, DeepShield AI progressed from a 25.0% baseline accuracy "
        "to a certified 75.0% real-world accuracy (82.1% on FaceForensics++ benchmark data), while maintaining a 0.0% false positive "
        "rate on authentic broadcast media. An interactive React 18 dashboard synchronizes top-level verdicts with Grad-CAM saliency, "
        "TruFor pixel localization, and Section 4.5 object-level findings, backed by 46 automated regression tests."
    )
    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_kw.paragraph_format.space_before = Pt(6)
    p_kw.paragraph_format.space_after = Pt(0)
    r_kwh = p_kw.add_run("Keywords: ")
    r_kwh.font.name, r_kwh.font.size, r_kwh.font.bold = FONT_NAME, Pt(10.5), True
    r_kwh.font.color.rgb = COLOR_SECONDARY
    r_kwt = p_kw.add_run(
        "Deepfake Detection, EfficientNet-B2, Discrete Wavelet Transform, Global Authentic Veto, "
        "Random Forest Meta-Classifier, Explainable AI, Consumer Hardware Optimization, TruFor Forensics."
    )
    r_kwt.font.name, r_kwt.font.size, r_kwt.font.italic = FONT_NAME, Pt(10.5), True
    doc.add_page_break()

def add_toc_page(doc):
    add_centered_line(doc, "TABLE OF CONTENTS", size_pt=16.0, bold=True, space_before=4, space_after=4)
    add_centered_line(
        doc,
        "[Instruction: Open in MS Word, press Ctrl+A then F9 to automatically update all page numbers]",
        size_pt=9.0, italic=True, space_before=0, space_after=4, color=COLOR_MUTED,
    )
    add_toc_field(doc)

    p_lof = doc.add_paragraph()
    p_lof.paragraph_format.space_before = Pt(4)
    p_lof.paragraph_format.space_after = Pt(2)
    p_lof.paragraph_format.keep_with_next = True
    rl = p_lof.add_run("List of Figures and Project Screenshots")
    rl.font.name, rl.font.size, rl.font.bold = FONT_NAME, Pt(10.5), True
    rl.font.color.rgb = COLOR_SECONDARY

    add_table(
        doc,
        ["Figure No.", "Diagram / Screenshot Title", "Chapter"],
        [
            ["Figure 1", "3-Tier High-Level System Architecture (React 18 + FastAPI + ML Core)", "Chapter 4"],
            ["Figure 2", "End-to-End Multi-Modal ML Pipeline Data Flow", "Chapter 4"],
            ["Figure 3", "Global Authentic Veto and Forensic Arbitration Flowchart", "Chapter 4"],
            ["Figure 4", "Detection Accuracy Progression (Phase 41 to Phase 70 / v4.0.0)", "Chapter 6"],
            ["Figure 5", "Screenshot: DeepShield AI Interactive Media Ingestion Workbench", "Chapter 5"],
            ["Figure 6", "Screenshot: Deepfake Analysis with Dual Heatmap Overlays", "Chapter 5"],
            ["Figure 7", "Screenshot: Section 4.5 Object Tampering Badges on AI Elephant", "Chapter 6"],
            ["Figure 8", "Screenshot: Global Authentic Veto Enforcement on Real Webcam", "Chapter 6"],
        ],
        "",
        col_widths=[1.1, 4.1, 1.05],
        font_size=7.8,
    )

    p_lot = doc.add_paragraph()
    p_lot.paragraph_format.space_before = Pt(4)
    p_lot.paragraph_format.space_after = Pt(2)
    p_lot.paragraph_format.keep_with_next = True
    rt = p_lot.add_run("List of Key Tables")
    rt.font.name, rt.font.size, rt.font.bold = FONT_NAME, Pt(10.5), True
    rt.font.color.rgb = COLOR_SECONDARY

    add_table(
        doc,
        ["Table No.", "Table Title", "Chapter"],
        [
            ["Table 1.1", "Taxonomy of Modern Synthetic Media Threat Vectors & Impact", "Chapter 1"],
            ["Table 2.1", "Evaluation and Calibration Datasets Analyzed in System Study", "Chapter 2"],
            ["Table 2.2", "Comparative Taxonomy of State-of-the-Art Detection Paradigms", "Chapter 2"],
            ["Table 2.3", "Hardware and Software Requirements Specification", "Chapter 2"],
            ["Table 3.1", "Four-Member Engineering Team Structure & Ownership", "Chapter 3"],
            ["Table 3.2", "DeepShield AI RACI Responsibility Assignment Matrix", "Chapter 3"],
            ["Table 3.3", "Five-Month Iterative Development Milestones (Phases 1–70)", "Chapter 3"],
            ["Table 4.1", "Structured Data Dictionary for DFD Level 1 Pipeline Flows", "Chapter 4"],
            ["Table 4.2", "Tensor Flow and Dimension Evolution Across Pipeline Stages", "Chapter 4"],
            ["Table 5.1", "Architecture & Hyperparameters of the Six Core Forensic Models", "Chapter 5"],
            ["Table 5.2", "11-Dimensional Feature Vector Schema for Meta-Classification", "Chapter 5"],
            ["Table 6.1", "Automated 46-Test Regression Verification Suite", "Chapter 6"],
            ["Table 6.3", "Signature Edge Case Functional Verification & UI Sync", "Chapter 6"],
            ["Table 6.5", "Stage-Wise Latency & Peak VRAM Profile (RTX 2050)", "Chapter 6"],
            ["Table 6.6", "Final Quantitative Benchmark Evaluation Across Corpora", "Chapter 6"],
            ["Table 7.1", "Developer Onboarding and Verification Execution Protocol", "Chapter 7"],
        ],
        "",
        col_widths=[1.1, 4.1, 1.05],
        font_size=7.6,
    )
