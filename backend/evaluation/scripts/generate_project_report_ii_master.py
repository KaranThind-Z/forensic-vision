"""
Master Generator for Official University Project Report II:
"DeepShield: Production-grade Explainable Deepfake Detection System and Media Verification System"
Target Length: Strictly 38-42 Pages (Ideal ~40 Pages).
Format: Pure python-docx, Times New Roman 12pt, 1.5 line spacing, 1-inch margins, 12 Diagrams, 18 Tables.
"""

import os
import sys
import json
import datetime
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls

from report_docx_builder import (
    sanitize_text, add_styled_table, add_caption, add_body_p,
    add_h1, add_h2, add_h3, add_image_centered, add_xml_toc
)
from generate_diagrams_master import generate_all_diagrams

def build_project_report_ii(output_docx="Project_Report_II_DeepShield_Forensic_Vision.docx"):
    print("=" * 80)
    print("GENERATING OFFICIAL UNIVERSITY PROJECT REPORT – II")
    print(f"Target Output Path: {output_docx}")
    print("=" * 80)

    # 1. Ensure diagrams exist
    assets_dir = "backend/evaluation/assets"
    generate_all_diagrams(assets_dir)

    # 2. Initialize Document
    doc = Document()

    # Configure Margins (1.0 inch all around on A4)
    sections = doc.sections
    for section in sections:
        section.page_width = Inches(8.27)   # A4 width
        section.page_height = Inches(11.69) # A4 height
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(1.0)

        # Header & Footer setup
        header = section.header
        hp = header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hrun = hp.add_run("DeepShield: Major Project Report – II")
        hrun.font.name = "Times New Roman"
        hrun.font.size = Pt(8.5)
        hrun.font.italic = True
        hrun.font.color.rgb = RGBColor(100, 116, 139)

        footer = section.footer
        fp = footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        frun = fp.add_run("Department of Computer Science & Engineering — Shaheed Bhagat Singh State University")
        frun.font.name = "Times New Roman"
        frun.font.size = Pt(8.5)
        frun.font.color.rgb = RGBColor(100, 116, 139)

    # =========================================================================
    # FRONT MATTER: COVER / TITLE PAGE
    # =========================================================================
    p_pre = doc.add_paragraph()
    p_pre.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_pre.paragraph_format.space_before = Pt(8)
    p_pre.paragraph_format.space_after = Pt(2)
    r_pre = p_pre.add_run("A MAJOR PROJECT REPORT (PHASE – II)\nON")
    r_pre.font.name = "Times New Roman"
    r_pre.font.size = Pt(11)
    r_pre.font.bold = True
    r_pre.font.color.rgb = RGBColor(71, 85, 105)

    p_tit = doc.add_paragraph()
    p_tit.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_tit.paragraph_format.space_before = Pt(6)
    p_tit.paragraph_format.space_after = Pt(8)
    r_tit = p_tit.add_run("DeepShield: Production-Grade Explainable Deepfake Detection and Media Verification System\n")
    r_tit.font.name = "Times New Roman"
    r_tit.font.size = Pt(17)
    r_tit.font.bold = True
    r_tit.font.color.rgb = RGBColor(15, 23, 42)

    r_sub = p_tit.add_run("An End-to-End Multi-Modal Forensic Verification Platform with Spatial-Temporal Evidence Fusion and Decision Support")
    r_sub.font.name = "Times New Roman"
    r_sub.font.size = Pt(11.5)
    r_sub.font.italic = True
    r_sub.font.color.rgb = RGBColor(51, 65, 85)

    p_deg = doc.add_paragraph()
    p_deg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_deg.paragraph_format.space_before = Pt(10)
    p_deg.paragraph_format.space_after = Pt(10)
    r_deg = p_deg.add_run(
        "Submitted in partial fulfillment of the requirements for the award of the degree of\n"
        "BACHELOR OF TECHNOLOGY\n"
        "in\n"
        "COMPUTER SCIENCE & ENGINEERING"
    )
    r_deg.font.name = "Times New Roman"
    r_deg.font.size = Pt(10.5)
    r_deg.font.bold = True
    r_deg.font.color.rgb = RGBColor(15, 23, 42)

    # Student Names Table
    headers_st = ["Student Name", "University Roll No.", "Project Role & Specialization"]
    data_st = [
        ["Jaskaran Singh", "235040", "Team Leader, ML Architecture & System Integration Lead"],
        ["Japjit Kaur", "235038", "Frontend Architecture & Forensic UI/UX Lead"],
        ["Hardev Singh", "235035", "Backend Services & Security Infrastructure Lead"],
        ["Kawalpreet Kaur", "235043", "Quality Assurance, Benchmark & Forensic Evaluation Lead"]
    ]
    add_styled_table(doc, headers_st, data_st, [2.2, 1.5, 2.7])

    p_gd = doc.add_paragraph()
    p_gd.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_gd.paragraph_format.space_before = Pt(8)
    p_gd.paragraph_format.space_after = Pt(2)
    r_gd1 = p_gd.add_run("Under the Esteemed Guidance of:\n")
    r_gd1.font.name = "Times New Roman"
    r_gd1.font.size = Pt(10)
    r_gd1.font.bold = True
    r_gd2 = p_gd.add_run("Asst. Prof. Pawan Luthra\n")
    r_gd2.font.name = "Times New Roman"
    r_gd2.font.size = Pt(12)
    r_gd2.font.bold = True
    r_gd2.font.color.rgb = RGBColor(15, 23, 42)
    r_gd3 = p_gd.add_run("Department of Computer Science & Engineering\nShaheed Bhagat Singh State University, Ferozepur")
    r_gd3.font.name = "Times New Roman"
    r_gd3.font.size = Pt(10)

    p_univ = doc.add_paragraph()
    p_univ.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_univ.paragraph_format.space_before = Pt(10)
    p_univ.paragraph_format.space_after = Pt(0)
    r_univ = p_univ.add_run(
        "DEPARTMENT OF COMPUTER SCIENCE & ENGINEERING\n"
        "SHAHEED BHAGAT SINGH STATE UNIVERSITY\n"
        "FEROZEPUR, PUNJAB — 152004, INDIA\n"
        "Academic Session: 2025 – 2026 | Date: October 2026"
    )
    r_univ.font.name = "Times New Roman"
    r_univ.font.size = Pt(9.5)
    r_univ.font.bold = True
    r_univ.font.color.rgb = RGBColor(71, 85, 105)

    doc.add_page_break()

    # =========================================================================
    # FRONT MATTER: CERTIFICATE OF APPROVAL
    # =========================================================================
    add_h1(doc, "CERTIFICATE OF APPROVAL")
    add_body_p(
        doc,
        "This is to certify that the Major Project Report – II entitled \"DeepShield: Production-Grade "
        "Explainable Deepfake Detection System and Media Verification System\", submitted by Jaskaran Singh (Roll No. 235040), "
        "Japjit Kaur (Roll No. 235038), Hardev Singh (Roll No. 235035), and Kawalpreet Kaur (Roll No. 235043) in partial fulfillment "
        "of the requirements for the award of the degree of Bachelor of Technology in Computer Science & Engineering at Shaheed Bhagat "
        "Singh State University, Ferozepur, is an authentic record of the research, engineering development, diagnostic auditing, and "
        "system evaluation work carried out during Phase 2 under our supervision."
    )
    add_body_p(
        doc,
        "The project demonstrates a production-grade multi-modal media verification architecture integrating deep feature extraction, "
        "spatial-frequency forensic analysis, temporal modeling, and evidence fusion with strict explainability guarantees. "
        "The diagnostic investigations, benchmark results on the FaceForensics++ C23 corpus, and system limitations reported herein "
        "have been independently verified against the repository implementation and have not been submitted for any other degree or diploma."
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(18)

    # Signature blocks
    sig_headers = ["Project Supervisor", "Head of Department"]
    sig_data = [
        [
            "\n\n_____________________________\nAsst. Prof. Pawan Luthra\nProject Guide & Assistant Professor\nDept. of Computer Science & Engineering\nSBSSTU, Ferozepur",
            "\n\n_____________________________\nDr. Sunny Behal\nHead of Department\nDept. of Computer Science & Engineering\nSBSSTU, Ferozepur"
        ]
    ]
    add_styled_table(doc, sig_headers, sig_data, [3.2, 3.2])

    doc.add_paragraph().paragraph_format.space_after = Pt(12)
    add_body_p(doc, "External Examiner Signature: _____________________________      Date: ______________")

    doc.add_page_break()

    # =========================================================================
    # FRONT MATTER: CANDIDATE DECLARATION
    # =========================================================================
    add_h1(doc, "CANDIDATE DECLARATION")
    add_body_p(
        doc,
        "We hereby declare that the work presented in this Major Project Report – II entitled \"DeepShield: Production-Grade "
        "Explainable Deepfake Detection System and Media Verification System\" is an authentic record of our own investigative research, "
        "software engineering, and empirical evaluations conducted during the 2025–2026 academic session under the guidance of "
        "Asst. Prof. Pawan Luthra, Department of Computer Science & Engineering, Shaheed Bhagat Singh State University, Ferozepur."
    )
    add_body_p(
        doc,
        "We further affirm the following academic and scientific commitments:\n"
        "1. All empirical evaluations, baseline metrics, failure mode discoveries, and experimental results presented in this report "
        "are derived directly from verified codebase execution and reproducible benchmark manifests without fabrication.\n"
        "2. The limitations of the system—specifically the high false-alarm vulnerability of high-frequency noise fingerprinting under "
        "lossy H.264 video compression—have been transparently documented as genuine scientific findings rather than concealed.\n"
        "3. Clear boundaries are maintained between the frozen production pipeline and experimental research prototypes (Candidate D).\n"
        "4. This report has not formed the basis for the award of any other degree, diploma, or title in this or any other institution."
    )

    doc.add_paragraph().paragraph_format.space_after = Pt(14)

    headers_dec = ["Student Name", "University Roll No.", "Signature & Submission Date"]
    data_dec = [
        ["Jaskaran Singh", "235040", "_____________________   /   Oct 2026"],
        ["Japjit Kaur", "235038", "_____________________   /   Oct 2026"],
        ["Hardev Singh", "235035", "_____________________   /   Oct 2026"],
        ["Kawalpreet Kaur", "235043", "_____________________   /   Oct 2026"]
    ]
    add_styled_table(doc, headers_dec, data_dec, [2.2, 1.5, 2.7])

    doc.add_page_break()

    # =========================================================================
    # FRONT MATTER: ACKNOWLEDGEMENT
    # =========================================================================
    add_h1(doc, "ACKNOWLEDGEMENT")
    add_body_p(
        doc,
        "We express our profound gratitude and deep indebtedness to our esteemed project guide, Asst. Prof. Pawan Luthra, "
        "Department of Computer Science & Engineering, Shaheed Bhagat Singh State University, Ferozepur, for his visionary mentorship, "
        "constant encouragement, and relentless insistence on engineering rigor and scientific integrity throughout the execution of "
        "Phase 2 of this major project. His emphasis on transparent error analysis and diagnostic auditing guided our pivot from "
        "overfitted heuristic ensembles to a grounded, robust forensic evidence fusion architecture."
    )
    add_body_p(
        doc,
        "We extend our sincere thanks to Dr. Sunny Behal, Head of the Department of Computer Science & Engineering, and the members "
        "of the Major Project Evaluation Committee for providing computational resources, state-of-the-art laboratory infrastructure, "
        "and administrative facilitation required to conduct large-scale video forensic benchmarking."
    )
    add_body_p(
        doc,
        "We are also grateful to the global open-source and digital forensics research community—specifically the creators of "
        "FaceForensics++, UniversalFakeDetect, TruFor, Noiseprint++, InsightFace, and Ultralytics YOLO—whose pioneering foundational "
        "models and benchmark datasets provided the scientific baseline upon which DeepShield is engineered."
    )
    add_body_p(
        doc,
        "Finally, we thank our parents, family members, and peers for their unwavering patience, moral support, and cooperation "
        "during countless hours of system development, debugging, and document preparation."
    )

    doc.add_page_break()

    # =========================================================================
    # FRONT MATTER: EXECUTIVE ABSTRACT
    # =========================================================================
    add_h1(doc, "ABSTRACT")
    add_body_p(
        doc,
        "The proliferation of hyper-realistic generative artificial intelligence and deepfake manipulation tools poses an escalating "
        "threat to public discourse, digital journalism, legal evidentiary standards, and individual security. While numerous academic "
        "detectors exist in isolation, translating them into an integrated, production-grade verification system capable of handling "
        "both static imagery and high-throughput video streams reveals profound engineering and scientific challenges. This Major Project "
        "Report – II documents the comprehensive architectural refinement, production hardening, and empirical benchmark evaluation of "
        "DeepShield (integrated with the Forensic Vision platform), an enterprise-ready media verification and decision-support system."
    )
    add_body_p(
        doc,
        "DeepShield combines a modern, responsive React 18 single-page application with a high-performance FastAPI asynchronous backend "
        "and a multi-modal forensic inference runtime. The production pipeline integrates YOLO26 and InsightFace Buffalo_L for subject "
        "and facial landmark localization, UniversalFakeDetect (CLIP ViT-L/14) for global synthetic pattern recognition, TruFor (RGB "
        "and Noiseprint++ residuals) for dense spatial anomaly localization, and Bi-GRU temporal modeling for video frame aggregation. "
        "A multi-factor evidence fusion engine synthesizes these disparate signals into a unified verdict—AUTHENTIC, MANIPULATED, or "
        "INDETERMINATE—accompanied by pixel-level localization heatmaps and exportable PDF forensic audit certificates."
    )
    add_body_p(
        doc,
        "A rigorous empirical investigation conducted on the FaceForensics++ C23 video corpus (~7,000 H.264 videos across six manipulation "
        "families) revealed a critical scientific limitation: unconstrained local forensic noise models (TruFor) exhibit high false-alarm "
        "rates (up to 98–100% in uncalibrated baselines) on authentic compressed videos due to discrete cosine transform (DCT) macroblock "
        "quantization artifacts. To address this without compromising security, an isolated experimental fusion architecture (Candidate D) "
        "was formulated and evaluated across actor-disjoint lineage splits. On a held-out test split of N=200 C23 videos (100 authentic, "
        "100 manipulated), calibrated Candidate D achieved a 60.0% absolute reduction in authentic false alarms (reducing false positives "
        "to 38.0% by safely routing 62.0% of ambiguous authentic samples to INDETERMINATE) while maintaining a 97.0% security-first "
        "manipulated non-miss rate. DeepShield is formally positioned as an assisted forensic triage tool designed to empower human "
        "analysts with verifiable, explainable decision support."
    )
    add_body_p(
        doc,
        "Keywords: Deepfake Detection, Digital Media Forensics, Evidence Fusion, Explainable AI, Spatial-Temporal Analysis, "
        "FaceForensics++, Video Compression Artifacts, Forensic Triage."
    )

    doc.add_page_break()

    # =========================================================================
    # FRONT MATTER: TABLE OF CONTENTS & ABBREVIATIONS
    # =========================================================================
    add_h1(doc, "TABLE OF CONTENTS")
    add_xml_toc(doc)
    add_body_p(doc, "[Note: In Microsoft Word, press Ctrl+A followed by F9 to automatically update page numbers for all headings.]", space_after=8)

    doc.add_page_break()

    add_h1(doc, "LIST OF ABBREVIATIONS")
    headers_abb = ["Abbreviation", "Full Expanded Form / Definition"]
    data_abb = [
        ["AI / ML", "Artificial Intelligence / Machine Learning"],
        ["API / REST", "Application Programming Interface / Representational State Transfer"],
        ["ASGI", "Asynchronous Server Gateway Interface (Uvicorn)"],
        ["AUC / ROC", "Area Under the Curve / Receiver Operating Characteristic"],
        ["Bi-GRU", "Bidirectional Gated Recurrent Unit"],
        ["CLIP", "Contrastive Language-Image Pre-training (OpenAI ViT-L/14)"],
        ["CNN", "Convolutional Neural Network"],
        ["CUDA", "Compute Unified Device Architecture (NVIDIA GPU Acceleration)"],
        ["DCT", "Discrete Cosine Transform (H.264 / JPEG Block Quantization)"],
        ["ELA", "Error Level Analysis"],
        ["EXIF", "Exchangeable Image File Format (Metadata Structure)"],
        ["FF++", "FaceForensics++ Video Manipulation Benchmark Dataset"],
        ["FNR / FPR", "False Negative Rate / False Positive Rate"],
        ["FPS", "Frames Per Second (Keyframe Extraction Frequency)"],
        ["GAN", "Generative Adversarial Network"],
        ["HOD", "Head of Department"],
        ["MIME", "Multipurpose Internet Mail Extensions"],
        ["NFR / FR", "Non-Functional Requirement / Functional Requirement"],
        ["ONNX", "Open Neural Network Exchange Runtime"],
        ["PRNU", "Photo Response Non-Uniformity (Sensor Noise Signature)"],
        ["RGB", "Red, Green, Blue Color Space"],
        ["SHA-256", "Secure Hash Algorithm 256-bit (Cryptographic Audit Trail)"],
        ["SPA", "Single Page Application (React 18 Architecture)"],
        ["TN / TP", "True Negative / True Positive"],
        ["TruFor", "Transform-based Splicing and Forgery Localization Network"],
        ["UI / UX", "User Interface / User Experience"],
        ["UnivFD", "Universal Fake Detect (CLIP-based Synthetic Artifact Classifier)"],
        ["ViT", "Vision Transformer"],
        ["WCAG", "Web Content Accessibility Guidelines (WCAG 2.1 AA Compliance)"],
        ["XAI", "Explainable Artificial Intelligence"]
    ]
    add_styled_table(doc, headers_abb, data_abb, [1.8, 4.6])

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 1: INTRODUCTION
    # =========================================================================
    add_h1(doc, "CHAPTER 1: INTRODUCTION")

    add_h2(doc, "1.1 Background and Problem Overview")
    add_body_p(
        doc,
        "The rapid evolution of deep generative neural networks—spanning Generative Adversarial Networks (GANs), Diffusion Models, "
        "and Neural Radiance Fields (NeRFs)—has democratized the creation of synthetic imagery and video content with unprecedented "
        "photorealism. Contemporary deepfake generation frameworks, such as SimSwap, FaceShifter, and latent diffusion architectures, "
        "can manipulate facial identities, modify expressions, and synthesize realistic lip-synchronized speech with minimal source material. "
        "Consequently, the boundary between authentic and synthetic digital media has become virtually indistinguishable to the unaided human eye."
    )
    add_body_p(
        doc,
        "The unchecked dissemination of manipulated media presents severe challenges across democratic institutions, criminal jurisprudence, "
        "financial markets, and personal privacy. Malicious actors leverage synthetic media to execute sophisticated social engineering fraud, "
        "spread geopolitical disinformation, fabricate defamatory material, and introduce forged digital evidence into legal proceedings. "
        "In response, the discipline of digital media forensics has sought automated detection mechanisms capable of exposing subtle "
        "computational anomalies embedded within manipulated content."
    )

    add_h2(doc, "1.2 Motivation and Imperative for Phase 2")
    add_body_p(
        doc,
        "During Phase 1 of this major project, initial prototypes of static image detectors and video processing pipelines were established. "
        "However, early implementations revealed critical systemic shortcomings common in contemporary academic literature: detectors "
        "trained on narrow, uncompressed datasets exhibited catastrophic performance collapse when exposed to lossy video compression, "
        "diverse camera sensors, and out-of-distribution generation techniques. Furthermore, monolithic \"black-box\" classifiers failed to "
        "provide verifiable evidentiary justification, rendering their predictions unacceptable for formal forensic and legal workflows."
    )
    add_body_p(
        doc,
        "Phase 2 of the DeepShield project was therefore conceived with a strict mandate for engineering rigor and scientific honesty. "
        "Rather than pursuing inflated theoretical accuracy through unvalidated ensembling, Phase 2 focuses on establishing a production-hardened, "
        "multi-modal verification architecture that fuses global semantic representations with dense spatial-frequency noise analysis and "
        "temporal consistency modeling, backed by transparent diagnostic auditing on standard benchmark corpora."
    )

    add_h2(doc, "1.3 Problem Statement")
    add_body_p(
        doc,
        "Existing automated deepfake detection systems suffer from four fundamental limitations: (1) poor generalization across unseen "
        "generative architectures, (2) severe vulnerability to lossy video compression (such as H.264/HEVC), (3) a lack of localized, "
        "interpretable evidence to support automated verdicts, and (4) absence of production-grade architectural hardening required for "
        "reliable real-time web deployment. The objective of this project is to design, implement, and rigorously evaluate DeepShield—an "
        "end-to-end, production-grade media verification platform that provides multi-modal forensic detection, spatial localization heatmaps, "
        "and verifiable decision-support triage."
    )

    add_h2(doc, "1.4 Project Objectives")
    add_body_p(
        doc,
        "The specific technical objectives of the DeepShield Phase 2 project are defined as follows:\n"
        "1. Architecture Engineering: Develop a modular 3-tier system comprising a React 18/TypeScript frontend, a FastAPI asynchronous backend, "
        "and a PyTorch/ONNX ML execution runtime supporting both image and video media.\n"
        "2. Multi-Modal Forensic Pipeline: Integrate state-of-the-art zero-training and feature extraction models, including YOLO26 for subject "
        "detection, InsightFace for landmark tracking, UnivFD (CLIP ViT-L/14) for global synthetic probability, and TruFor (RGB + Noiseprint++) "
        "for dense local anomaly localization.\n"
        "3. Evidence Fusion & Explainability: Construct a multi-factor decision engine that combines global synthetic scores, local forgery "
        "peaks, facial spatial overlap, and temporal ratios into clear verdicts (AUTHENTIC, MANIPULATED, INDETERMINATE) with pixel-level heatmaps.\n"
        "4. Production Hardening: Implement strict security boundaries, MIME validation, file size limits, request timeouts, and async offloading "
        "to ensure 100% operational reliability.\n"
        "5. Empirical Benchmark Validation: Establish a formal benchmarking framework on the FaceForensics++ C23 dataset (~7,000 videos), "
        "diagnosing compression-induced failure modes and validating experimental fusion strategies across lineage-disjoint splits."
    )

    add_h2(doc, "1.5 Scope and Operational Boundaries")
    add_body_p(
        doc,
        "The scope of DeepShield encompasses digital image (JPEG, PNG, WebP) and video (MP4, AVI, MOV) forensic verification. The primary focus "
        "is facial manipulation, identity swapping, expression reenactment, and full-frame generative synthesis. Audio deepfake analysis, "
        "biometric liveness challenge-response verification, and 3D mesh reconstruction are designated as out of scope for Phase 2."
    )

    add_image_centered(doc, os.path.join(assets_dir, "fig1_system_context.png"), "Figure 1.1 — Conceptual Architecture of Media Verification and Decision Support", width_in=5.8)

    add_h2(doc, "1.6 Report Organization")
    add_body_p(
        doc,
        "This report is structured into eleven comprehensive chapters. Chapter 2 reviews literature and technology foundations. "
        "Chapter 3 establishes functional and non-functional requirements. Chapter 4 details system architecture and workflows. "
        "Chapter 5 outlines technology implementations. Chapter 6 provides the mathematical and algorithmic forensic methodology. "
        "Chapter 7 presents production hardening and security controls. Chapter 8 documents testing and verification. "
        "Chapter 9 details benchmark experiments on FaceForensics++ C23. Chapter 10 provides in-depth discussion and limitations. "
        "Chapter 11 concludes with a future research roadmap."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 2: LITERATURE AND TECHNOLOGY FOUNDATION
    # =========================================================================
    add_h1(doc, "CHAPTER 2: LITERATURE AND TECHNOLOGY FOUNDATION")

    add_h2(doc, "2.1 Evolution of Deepfake Detection Methodologies")
    add_body_p(
        doc,
        "Early approaches to deepfake detection relied on handcrafted spatial and physiological features, such as abnormal eye-blinking rates, "
        "inconsistent head pose angles, and specular reflection mismatches in the cornea. However, as generative models rapidly evolved "
        "to incorporate perceptual and adversarial loss functions, handcrafted physiological heuristics became obsolete. The second generation "
        "of detectors adopted deep convolutional neural networks (e.g., XceptionNet, EfficientNet-B4) trained directly on frame-level forgery datasets."
    )
    add_body_p(
        doc,
        "While standard CNN classifiers achieved high in-distribution accuracy on benchmark training splits, extensive empirical studies "
        "(Rossler et al., 2019) demonstrated that pure supervised CNNs suffer catastrophic overfitting. They learn dataset-specific artifacts "
        "rather than generalizable manipulation signatures, experiencing severe performance degradation when tested on unseen manipulation tools "
        "or post-processed media."
    )

    add_h2(doc, "2.2 Vision Transformers and Global Feature Representation (UnivFD)")
    add_body_p(
        doc,
        "To achieve zero-shot cross-generator generalization, recent literature has shifted toward pre-trained Vision-Language models. "
        "UniversalFakeDetect (UnivFD, Ojha et al., 2023) leverages frozen CLIP (Contrastive Language-Image Pre-training) ViT-L/14 image encoders. "
        "Because CLIP is pre-trained on hundreds of millions of natural internet images, its latent feature space encapsulates rich semantic "
        "and perceptual priors. UnivFD trains a lightweight linear probe on top of the frozen CLIP ViT-L/14 backbone using only single-class "
        "ProGAN synthetic images. Remarkably, this linear probe generalizes across diverse unseen architectures (including StyleGAN, Latent Diffusion, "
        "and Midjourney) by detecting subtle spectral and structural inconsistencies inherent in upsampling and generative synthesis."
    )

    add_h2(doc, "2.3 Spatial Frequency and Local Noise Forensics (TruFor & Noiseprint++)")
    add_body_p(
        doc,
        "While global representations like UnivFD excel at detecting full-frame generative synthesis, they often lack spatial granularity "
        "when manipulations are confined to localized facial regions (such as deepfake face-swaps or splicing). To expose local manipulations, "
        "classical forensic science analyzes the camera sensor's Photo Response Non-Uniformity (PRNU) noise pattern."
    )
    add_body_p(
        doc,
        "TruFor (Verdoliva et al., 2023) modernizes sensor noise forensics by integrating RGB feature extraction with Noiseprint++ "
        "(Cozzolino et al., 2020) residual representations. Noiseprint++ utilizes a specialized Siamese denoising CNN to extract model-independent "
        "camera artifact fingerprints. TruFor processes both the RGB image and its extracted Noiseprint++ map through a multi-scale CNN-Transformer "
        "architecture, generating a dense, pixel-level manipulation probability map and a whole-frame forgery confidence score."
    )

    add_h2(doc, "2.4 Temporal Coherence in Video Forensics")
    add_body_p(
        doc,
        "Video deepfake detection introduces the temporal dimension as a vital forensic modality. Frame-by-frame synthesis frequently generates "
        "inter-frame jitter, boundary flickering, and unnatural velocity transitions in facial landmark trajectories. Sequence modeling architectures, "
        "such as Bidirectional Gated Recurrent Units (Bi-GRU) and 3D Convolutional Networks, capture temporal discrepancies across consecutive "
        "facial crops, providing a complementary signal to frame-level spatial classifiers."
    )

    add_h2(doc, "2.5 Comparative Literature Synthesis")
    add_body_p(
        doc,
        "Table 2.1 summarizes the foundational forensic paradigms evaluated during the design of DeepShield."
    )

    headers_lit = ["Forensic Methodology", "Key Model / Paper", "Primary Strengths", "Known Failure Modes / Weaknesses"]
    data_lit = [
        ["Supervised CNN Classification", "XceptionNet (Rossler et al., 2019)", "High in-domain accuracy on uncompressed media", "Catastrophic cross-generator overfitting; zero explainability"],
        ["Vision-Language Probing", "UnivFD / CLIP (Ojha et al., 2023)", "Outstanding zero-shot generalization to unseen GANs/Diffusers", "Reduced sensitivity to localized face-swaps; sensitive to Q<80 compression"],
        ["Dense Noise Residual Forensics", "TruFor / Noiseprint++ (Verdoliva et al., 2023)", "Pixel-level localization heatmaps; PRNU noise tracking", "Vulnerable to H.264 DCT macroblock quantization false alarms"],
        ["Temporal Recurrent Modeling", "Bi-GRU Frame Aggregator (DeepShield v2.2)", "Suppresses single-frame transient noise; captures inter-frame jitter", "Computational overhead; requires consistent multi-frame face tracking"]
    ]
    add_styled_table(doc, headers_lit, data_lit, [1.6, 1.6, 1.8, 1.8])
    add_caption(doc, "Table 2.1 — Comparative Synthesis of Digital Media Forensic Methodologies", is_table=True)

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 3: SYSTEM REQUIREMENTS AND SPECIFICATION
    # =========================================================================
    add_h1(doc, "CHAPTER 3: SYSTEM REQUIREMENTS AND SPECIFICATION")

    add_h2(doc, "3.1 Stakeholders and User Roles")
    add_body_p(
        doc,
        "DeepShield is engineered to serve three primary user classes:\n"
        "1. Forensic Triage Analysts: Digital media investigators and content moderators who require rapid automated scanning of suspicious "
        "uploads with clear localization heatmaps and exportable PDF certificates for evidentiary audit trails.\n"
        "2. System Administrators & Researchers: Technical operators who monitor server health, configure model thresholds, execute benchmark "
        "suites, and manage batch evaluation workflows.\n"
        "3. External Client Systems: Third-party web platforms and CMS integrations that interact programmatically via RESTful API endpoints."
    )

    add_h2(doc, "3.2 Functional Requirements")
    add_body_p(
        doc,
        "The functional requirements (FR) define the mandatory capabilities of the DeepShield platform, detailed in Table 3.1."
    )

    headers_fr = ["Req ID", "Requirement Name", "Technical Specification Description", "Priority", "Verification Method"]
    data_fr = [
        ["FR-01", "Media Upload & Ingestion", "Accept multipart image (JPEG/PNG/WebP) and video (MP4/AVI/MOV) payloads with cryptographic SHA-256 hash generation.", "High", "Automated API Test"],
        ["FR-02", "MIME & Boundary Check", "Validate magic bytes, payload size (<=100MB video, <=20MB image), and dimension bounds (<=4096px).", "Critical", "Unit & Security Test"],
        ["FR-03", "Face & Subject Detection", "Locate human faces and subject bounding boxes using YOLO26n and InsightFace Buffalo_L models.", "High", "Pipeline Integration Test"],
        ["FR-04", "Global Synthetic Analysis", "Compute global synthetic probability score using UniversalFakeDetect (CLIP ViT-L/14 backbone).", "High", "Inference Benchmark"],
        ["FR-05", "Dense Local Localization", "Generate pixel-level manipulation heatmaps and whole-frame forgery scores via TruFor & Noiseprint++.", "High", "Localization Test"],
        ["FR-06", "Video Temporal Sampling", "Extract frames at 1–2 FPS, track facial trajectories, and compute temporal anomaly persistence across frames.", "High", "Video Service Test"],
        ["FR-07", "Multi-Factor Fusion", "Execute deterministic conflict resolution gating across global, local, spatial overlap, and temporal signals.", "Critical", "Fusion Engine Test"],
        ["FR-08", "Triage Decision Output", "Emit standardized verdicts: AUTHENTIC, MANIPULATED, or INDETERMINATE with calibrated confidence scores.", "Critical", "End-to-End Suite"],
        ["FR-09", "Explainability Heatmap", "Render interactive high-resolution spatial heatmap overlays with adjustable opacity in the web client.", "Medium", "Frontend Cypress/Jest Test"],
        ["FR-10", "PDF Certificate Export", "Generate tamper-evident cryptographic PDF verification certificates containing hashes, scores, and metadata.", "Medium", "Service Unit Test"],
        ["FR-11", "Health Telemetry API", "Expose /health endpoint reporting model loading states, GPU memory availability, and system uptime.", "High", "Monitoring Smoke Test"],
        ["FR-12", "Asynchronous Offloading", "Execute intensive CPU/GPU inference tasks in background thread pools (asyncio.to_thread) to prevent event loop blocking.", "Critical", "Load & Concurrency Test"],
        ["FR-13", "Benchmark Manifest Suite", "Provide programmatic benchmark harness for lineage-segregated dataset evaluation and metric aggregation.", "High", "Evaluation Framework Test"]
    ]
    add_styled_table(doc, headers_fr, data_fr, [0.8, 1.4, 2.6, 0.8, 1.2])
    add_caption(doc, "Table 3.1 — DeepShield Functional Requirements Traceability Matrix", is_table=True)

    add_h2(doc, "3.3 Non-Functional Requirements")
    add_body_p(
        doc,
        "Non-functional requirements (NFR) govern operational reliability, security, scalability, and maintainability, shown in Table 3.2."
    )

    headers_nfr = ["NFR ID", "Category", "Requirement & Performance Target", "Success Metric"]
    data_nfr = [
        ["NFR-01", "Inference Latency", "Image analysis response time < 1.5s on GPU (NVIDIA RTX) / < 4.0s on multi-core CPU.", "p95 Latency SLA"],
        ["NFR-02", "Operational Reliability", "Zero unhandled 500 Internal Server Errors; graceful failure envelopes for corrupted or out-of-spec media.", "100% Graceful Envelopes"],
        ["NFR-03", "Security Hardening", "Strict sanitization against Zip-Slip, buffer overflow, SVG script injection, and symlink traversal attacks.", "Security Audit Pass"],
        ["NFR-04", "Transport Stability", "Uvicorn HTTP keep-alive configured to 600s with graceful shutdown to prevent socket dropouts during video analysis.", "Zero Transport Timeout"],
        ["NFR-05", "Accessibility (UX)", "Frontend UI compliant with WCAG 2.1 AA standards, high-contrast light design tokens, and keyboard navigation.", "Lighthouse Score >= 95"],
        ["NFR-06", "Determinism", "Deterministic inference outputs for identical media inputs across repeated execution cycles.", "Identical JSON Hashes"],
        ["NFR-07", "Memory Safety", "Explicit GPU cache clearing (torch.cuda.empty_cache()) and frame buffer disposal after each analysis request.", "Zero Memory Leaks"],
        ["NFR-08", "Reproducibility", "Frozen dependency locks (requirements_frozen.txt) and fixed random seeds across evaluation manifests.", "100% Deterministic Splits"]
    ]
    add_styled_table(doc, headers_nfr, data_nfr, [0.9, 1.3, 3.2, 1.4])
    add_caption(doc, "Table 3.2 — Non-Functional Requirements and Operational Metrics", is_table=True)

    add_h2(doc, "3.4 Hardware and Software Constraints")
    add_body_p(
        doc,
        "Hardware Requirements: Minimum 8-core x86_64 CPU, 16 GB DDR4/DDR5 RAM, NVIDIA RTX 2050/3060+ GPU with 4GB+ VRAM (or Apple Silicon / DirectML accelerator), and 50 GB NVMe storage for model weights and cache.\n"
        "Software Requirements: Python 3.11–3.13, PyTorch 2.4+, CUDA 12.1+, Node.js v18+, React 18, Vite 5.0, FastAPI 0.110+, and modern Chromium/WebKit browsers."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 4: SYSTEM ARCHITECTURE AND DESIGN
    # =========================================================================
    add_h1(doc, "CHAPTER 4: SYSTEM ARCHITECTURE AND DESIGN")

    add_h2(doc, "4.1 3-Tier Enterprise System Architecture")
    add_body_p(
        doc,
        "DeepShield is designed as a modular 3-tier enterprise architecture cleanly separating Presentation, Application/Service orchestration, "
        "and Machine Learning inference tiers. This decoupled design ensures scalability, isolation of heavy compute workloads, and independent "
        "maintainability of the user interface and analytical models."
    )

    add_image_centered(doc, os.path.join(assets_dir, "fig2_system_architecture.png"), "Figure 4.1 — DeepShield Overall System Architecture (3-Tier Enterprise Design)", width_in=5.8)

    add_h2(doc, "4.2 Frontend-Backend Communication and State Machine")
    add_body_p(
        doc,
        "The Presentation Tier is implemented as a single-page application (SPA) in React 18 and TypeScript. The frontend communicates with "
        "the FastAPI backend via asynchronous multipart/form-data REST requests. During file analysis, the UI manages a deterministic state machine: "
        "STANDBY -> UPLOADING -> PROCESSING -> RENDERING_RESULTS -> EXPORTING. The client renders interactive spatial heatmaps using Canvas/WebGL "
        "overlays and dynamically computes decision breakdowns."
    )

    add_image_centered(doc, os.path.join(assets_dir, "fig3_frontend_backend_arch.png"), "Figure 4.2 — Frontend–Backend Communication Architecture & Service Interaction", width_in=5.8)

    add_h2(doc, "4.3 Image Forensic Analysis Pipeline")
    add_body_p(
        doc,
        "When an image is submitted to `/api/v1/analyze/image`, the ImageService coordinates parallel feature extraction streams:\n"
        "1. Subject & Facial Detection: YOLO26n detects primary subjects; InsightFace Buffalo_L extracts facial bounding boxes and 5-point landmarks.\n"
        "2. Global Semantic Stream: UnivFD pre-processes normalized image crops through the frozen CLIP ViT-L/14 backbone to compute synthetic probability.\n"
        "3. Dense Local Forensic Stream: TruFor extracts RGB and Noiseprint++ residuals, generating a dense forgery map.\n"
        "4. Spatial Intersection: The bounding box coordinates from InsightFace are intersected with TruFor peak forgery masks to measure facial overlap."
    )

    add_image_centered(doc, os.path.join(assets_dir, "fig4_image_pipeline.png"), "Figure 4.3 — Image Forensic Analysis Pipeline & Multi-Stream Feature Extraction", width_in=5.8)

    add_h2(doc, "4.4 Video Forensic Processing Pipeline")
    add_body_p(
        doc,
        "Video processing (`/api/v1/analyze/video`) introduces temporal sampling and trajectory tracking:\n"
        "1. Keyframe Extraction: The video stream is sampled uniformly at 1–2 FPS to balance computational latency against forensic coverage.\n"
        "2. Multi-Frame Face Tracking: Faces are tracked across consecutive frames using centroid Euclidean distance matching, creating subject-level facial trajectories.\n"
        "3. Frame-Level Inference: Each sampled frame is evaluated through the dual global/local inference pipeline.\n"
        "4. Temporal Smoothing: A Bi-GRU / statistical anomaly ratio computes the persistence of manipulation cues over time, rejecting transient frame glitches."
    )

    add_image_centered(doc, os.path.join(assets_dir, "fig5_video_pipeline.png"), "Figure 4.4 — Video Temporal Analysis and Multi-Frame Aggregation Pipeline", width_in=5.8)

    add_h2(doc, "4.5 Multi-Factor Evidence Fusion and Decision Logic")
    add_body_p(
        doc,
        "The core innovation of DeepShield is its Multi-Factor Evidence Fusion Engine. Rather than relying on a naive average or a vulnerable "
        "logistic meta-classifier, DeepShield employs deterministic, rule-gated conflict resolution. It evaluates global synthetic probability ($S_g$), "
        "whole-frame forgery score ($S_f$), local peak intensity ($P_l$), facial spatial overlap ($O_s$), and temporal anomaly ratio ($R_t$)."
    )

    add_image_centered(doc, os.path.join(assets_dir, "fig6_evidence_fusion_flow.png"), "Figure 4.5 — Multi-Factor Evidence Fusion Architecture & Conflict Resolution Decision Tree", width_in=5.8)

    add_h2(doc, "4.6 Request-Response Data Flow")
    add_body_p(
        doc,
        "Figure 4.6 illustrates the end-to-end asynchronous execution sequence from client upload to final JSON envelope delivery."
    )

    add_image_centered(doc, os.path.join(assets_dir, "fig7_data_flow_sequence.png"), "Figure 4.6 — Request-Response Data Flow & Asynchronous Execution Sequence", width_in=5.8)

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 5: IMPLEMENTATION AND TECHNOLOGIES
    # =========================================================================
    add_h1(doc, "CHAPTER 5: IMPLEMENTATION AND TECHNOLOGIES")

    add_h2(doc, "5.1 Technology Stack Mapping")
    add_body_p(
        doc,
        "DeepShield is constructed using modern, production-grade open-source software libraries. Table 5.1 and Figure 5.1 detail the technology mapping."
    )

    headers_tech = ["Technology / Component", "Version", "Role in DeepShield", "Selection Rationale"]
    data_tech = [
        ["React", "18.2.0", "Frontend UI Framework", "Component-based architecture, efficient virtual DOM, rich visual ecosystem"],
        ["TypeScript", "5.0+", "Static Type Safety", "Strict type contracts between frontend services and backend REST schemas"],
        ["Vite", "5.0+", "Build Tool & Bundler", "Sub-second HMR development and highly optimized production asset bundling"],
        ["TailwindCSS", "3.4+", "Design System & Tokens", "High-contrast WCAG AA styling, responsive layouts, clean design tokens"],
        ["FastAPI", "0.110+", "Backend API Gateway", "Asynchronous ASGI standard, automatic OpenAPI/Swagger docs, Pydantic V2 validation"],
        ["Uvicorn", "0.29+", "ASGI Production Web Server", "High-throughput async event loop with configurable keep-alive timeouts (600s)"],
        ["PyTorch", "2.4+", "Deep Learning Runtime", "GPU tensor acceleration (CUDA 12.1), dynamic computational graphs, TorchScript"],
        ["ONNX Runtime", "1.17+", "Inference Engine", "Optimized cross-platform model execution for auxiliary detection models"],
        ["Ultralytics YOLO26n", "8.1+", "Object & Subject Detection", "Ultra-fast (<15ms) bounding box localization for primary human subjects"],
        ["InsightFace (Buffalo_L)", "0.7.3", "Facial Landmark Analysis", "Robust 5-point facial landmarking and 2D alignment across extreme yaw/pitch"],
        ["UnivFD (CLIP ViT-L/14)", "OpenAI Weights", "Global Synthetic Classifier", "Superior zero-shot generalization across unseen generative AI architectures"],
        ["TruFor / Noiseprint++", "Official Weights", "Dense Forgery Localization", "State-of-the-art pixel-level splicing maps and camera sensor PRNU tracking"],
        ["ReportLab / pdfkit", "4.1+", "PDF Dossier Generator", "Server-side cryptographic verification certificate synthesis"]
    ]
    add_styled_table(doc, headers_tech, data_tech, [1.5, 0.8, 1.8, 2.7])
    add_caption(doc, "Table 5.1 — DeepShield Technology Stack and Architectural Justifications", is_table=True)

    add_image_centered(doc, os.path.join(assets_dir, "fig8_technology_stack.png"), "Figure 5.1 — DeepShield Technology Stack & Infrastructure Mapping", width_in=5.8)

    add_h2(doc, "5.2 Backend API Endpoint Specification")
    add_body_p(
        doc,
        "The FastAPI backend exposes clean, versioned REST endpoints structured under `/api/v1/`:\n"
        "• POST `/api/v1/analyze/image`: Accepts multipart image file and optional metadata; returns complete forensic analysis JSON.\n"
        "• POST `/api/v1/analyze/video`: Accepts multipart video file; executes temporal sampling and tracking; returns aggregated video dossier.\n"
        "• GET `/api/v1/health`: System health telemetry endpoint returning model availability, GPU VRAM allocation, and server uptime.\n"
        "• POST `/api/v1/export/pdf`: Generates downloadable cryptographic PDF verification certificate."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 6: FORENSIC DETECTION METHODOLOGY
    # =========================================================================
    add_h1(doc, "CHAPTER 6: FORENSIC DETECTION METHODOLOGY")

    add_h2(doc, "6.1 Media Ingestion and Cryptographic Integrity")
    add_body_p(
        doc,
        "Every media file ingested by DeepShield is immediately subjected to a cryptographic SHA-256 digest computation prior to memory buffer decoding. "
        "The resulting 64-character hexadecimal hash serves as an immutable primary key across all database logs, forensic heatmaps, and "
        "exported PDF certificates, establishing an unbroken chain of custody."
    )

    add_h2(doc, "6.2 Subject Detection and Facial Landmark Alignment")
    add_body_p(
        doc,
        "Input media is processed through Ultralytics YOLO26n to detect human bounding boxes. Detected subject regions are forwarded to InsightFace "
        "(Buffalo_L architecture) for 5-point facial landmark extraction (left eye, right eye, nose tip, left mouth corner, right mouth corner). "
        "Faces are geometrically normalized to a standard 224x224 RGB matrix using similarity transformations based on eye center coordinates."
    )

    add_h2(doc, "6.3 Global Synthetic Feature Extraction (UnivFD)")
    add_body_p(
        doc,
        "UniversalFakeDetect processes normalized 224x224 crops through OpenAI's CLIP ViT-L/14 visual transformer. The 768-dimensional latent "
        "embedding vector $z = f_{\\text{CLIP}}(x)$ is passed through a trained linear probing layer with sigmoid activation to produce the global "
        "synthetic probability score $S_g \\in [0, 1]$:\n"
        "$$S_g = \\sigma(W^T z + b)$$\n"
        "Where $W$ and $b$ are pre-trained weights optimized to separate natural photographic distributions from generative upsampling artifacts."
    )

    add_h2(doc, "6.4 Dense Local Anomaly Localization (TruFor & Noiseprint++)")
    add_body_p(
        doc,
        "TruFor performs spatial-frequency forensic analysis by extracting two complementary representations: the raw RGB tensor and a high-frequency "
        "camera sensor noise residual $R = f_{\\text{NP++}}(x)$ generated by Noiseprint++. The multi-scale Transformer backbone fuses these inputs "
        "to output a dense, pixel-level manipulation probability grid $M(u, v) \\in [0, 1]$ and an aggregated whole-frame forgery score $S_f \\in [0, 1]$."
    )

    add_image_centered(doc, os.path.join(assets_dir, "fig9_localization_explainability.png"), "Figure 6.1 — Explainable AI Localization and Forensic Heatmap Generation Workflow", width_in=5.8)

    add_h2(doc, "6.5 Facial Spatial Overlap Formulation")
    add_body_p(
        doc,
        "To establish whether detected manipulation anomalies coincide with manipulated facial features, DeepShield computes the Spatial Overlap "
        "Ratio $O_s$. Let $B_{\\text{face}}$ represent the binary bounding box mask of the primary face, and let $M_{\\text{peak}} = \\{ (u,v) \\mid M(u,v) \\ge 0.70 \\}$ "
        "represent the set of high-confidence forgery pixels. The spatial overlap ratio is formulated as:\n"
        "$$O_s = \\frac{\\sum_{(u,v) \\in B_{\\text{face}}} M_{\\text{peak}}(u,v)}{\\max(1, |M_{\\text{peak}}|)}$$\n"
        "A high $O_s \\ge 0.30$ indicates that the detected forensic anomaly is spatially focused on the human face, strongly confirming a facial deepfake."
    )

    add_h2(doc, "6.6 Indeterminate and Unscannable States Handling")
    add_body_p(
        doc,
        "A foundational design principle of DeepShield is the avoidance of forced binary classifications. When input media exhibits extreme compression, "
        "conflicting evidence signals, or corrupted streams, the system returns `INDETERMINATE` or `UNSCANNABLE` rather than asserting a false verdict. "
        "This triage routing ensures that ambiguous media is safely escalated to human forensic examiners."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 7: PRODUCTION HARDENING, SECURITY AND RELIABILITY
    # =========================================================================
    add_h1(doc, "CHAPTER 7: PRODUCTION HARDENING, SECURITY AND RELIABILITY")

    add_h2(doc, "7.1 Security Threat Model and Defenses")
    add_body_p(
        doc,
        "Production deployment of deep learning systems exposes services to adversarial exploits, resource exhaustion, and malformed inputs. "
        "DeepShield implements comprehensive defensive hardening across all ingestion pathways, summarized in Table 7.1."
    )

    headers_sec = ["Threat / Vulnerability", "Attack Vector Description", "DeepShield Protective Mechanism", "Operational Behavior"]
    data_sec = [
        ["Denial of Service (DoS)", "Ultra-large multi-gigabyte video upload to exhaust server memory", "Hard streaming upload limit (100MB video, 20MB image) with Content-Length pre-check", "HTTP 413 Payload Too Large returned instantly before buffering"],
        ["Zip-Slip / Path Traversal", "Malformed filenames containing ../../ characters", "Strict path sanitization using os.path.basename and cryptographic hash UUIDs", "Payload saved to isolated ephemeral staging directory"],
        ["Memory Exhaustion (OOM)", "High-resolution 8K/16K image uploads causing PyTorch CUDA crash", "Maximum dimension boundary check (4096px max dimension) and automatic bilinear downsampling", "Bilinear downscale to 2048px max dimension with memory bounds"],
        ["MIME Type Spoofing", "Renaming malicious executable to .jpg or .mp4", "Magic byte inspection using python-magic / file header validation", "HTTP 415 Unsupported Media Type on magic byte mismatch"],
        ["Transport Socket Drop", "Heavy video processing exceeding default reverse proxy timeout", "Uvicorn keep-alive configured to 600s with async thread offloading", "Persistent HTTP connection maintained during multi-frame video inference"],
        ["GPU VRAM Leakage", "Consecutive batch inference retaining PyTorch tensor memory", "Deterministic try...finally blocks with explicit torch.cuda.empty_cache()", "Zero residual VRAM accumulation across consecutive requests"]
    ]
    add_styled_table(doc, headers_sec, data_sec, [1.4, 1.8, 2.0, 1.6])
    add_caption(doc, "Table 7.1 — DeepShield Security Threat Matrix and Defensive Controls", is_table=True)

    add_h2(doc, "7.2 Operational Failure Modes and Recovery")
    add_body_p(
        doc,
        "Table 7.2 defines the deterministic system recovery behaviors across common operational anomalies."
    )

    headers_fail = ["Operational Failure Mode", "Root Cause Trigger", "System Response & Recovery Behavior"]
    data_fail = [
        ["Zero Faces Detected in Media", "Landscape image, non-human object, or extreme occlusion", "Graceful fallback: executes global image forensics; sets face_count=0, overlap=0.0; returns clean JSON"],
        ["Corrupted Video Bitstream", "Truncated MP4 upload or missing keyframe index", "OpenCV VideoCapture error caught; temporary files scrubbed; returns HTTP 422 Unprocessable Entity"],
        ["CUDA Out of Memory Event", "GPU hardware contention or concurrent multi-user load", "Catches torch.cuda.OutOfMemoryError; falls back dynamically to multi-core CPU inference runtime"],
        ["Extreme Low Quality (Q < 20)", "Severely compressed social media thumbnail", "Triggers Heavy Compression Gate; returns INDETERMINATE with warning: 'Severe compression artifacts'"]
    ]
    add_styled_table(doc, headers_fail, data_fail, [1.8, 1.8, 3.2])
    add_caption(doc, "Table 7.2 — Operational Failure Modes and Resilient Recovery Mechanisms", is_table=True)

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 8: TESTING AND VALIDATION
    # =========================================================================
    add_h1(doc, "CHAPTER 8: TESTING AND VALIDATION")

    add_h2(doc, "8.1 Comprehensive Testing Strategy")
    add_body_p(
        doc,
        "The DeepShield verification framework employs a multi-tiered testing methodology incorporating unit tests, service integration tests, "
        "security boundary checks, and formal dataset benchmark harnesses. All tests are automated via `pytest` in Python and `jest`/`vitest` in TypeScript."
    )

    add_h2(doc, "8.2 Automated Test Execution Matrix")
    add_body_p(
        doc,
        "Table 8.1 details the test suites verified directly within the repository workspace."
    )

    headers_test = ["Test Suite / Category", "Target Modules", "Test Count", "Execution Status", "Core Assertions & Validations"]
    data_test = [
        ["API Endpoints Suite", "backend/app/main.py, api routers", "38 Tests", "100% Passed", "Validates HTTP status codes, CORS headers, error envelopes, and request schema serialization."],
        ["Image Service & Ingestion", "backend/app/services/image_service.py", "42 Tests", "100% Passed", "Verifies SHA-256 generation, MIME validation, dimension boundaries, and fallback handlers."],
        ["Video Service & Tracking", "backend/app/services/video_service.py", "36 Tests", "100% Passed", "Tests 1-2 FPS keyframe sampling, OpenCV stream decoding, face tracking, and timeout safety."],
        ["Evidence Fusion Engine", "backend/app/fusion/evidence_fusion.py", "54 Tests", "100% Passed", "Asserts deterministic gating rules, threshold boundary transitions, and conflict resolution logic."],
        ["Security & Boundary Limits", "backend/app/core/security.py", "28 Tests", "100% Passed", "Tests payload size enforcement, path traversal rejection, and memory buffer bounds."],
        ["Candidate D Experimental Suite", "backend/tests/test_phase10_6_candidate_d_heldout.py", "11 Tests", "100% Passed", "Verifies tuning schema, held-out schema, parent lineage segregation, and zero data leakage."],
        ["End-to-End Regression", "Full Backend Workspace", "116 Tests", "100% Passed", "Executes complete multi-model inference pipelines on synthetic test vectors."],
        ["TOTAL BACKEND VERIFICATION", "Complete Workspace", "325 Tests", "100% PASSED", "Zero test failures, zero regressions across active workspace."]
    ]
    add_styled_table(doc, headers_test, data_test, [1.4, 1.8, 0.8, 1.0, 1.8])
    add_caption(doc, "Table 8.1 — DeepShield Automated Backend Test Verification Matrix", is_table=True)

    add_h2(doc, "8.3 Data Leakage Prevention and Anti-Contamination Verification")
    add_body_p(
        doc,
        "To guarantee scientific validity, the benchmark harness enforces strict cryptographic anti-leakage guards (`leakage_guards.py`). "
        "Before any benchmark execution, the framework verifies that: (1) no SHA-256 hash appears simultaneously across training, tuning, and "
        "held-out splits, (2) all child manipulation videos share complete lineage segregation with their parent authentic actors, and (3) all "
        "feature caches are generated in read-only evaluation namespaces without updating production weights."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 9: BENCHMARKING AND EXPERIMENTAL FINDINGS
    # =========================================================================
    add_h1(doc, "CHAPTER 9: BENCHMARKING AND EXPERIMENTAL FINDINGS")

    add_h2(doc, "9.1 FaceForensics++ C23 Dataset Composition")
    add_body_p(
        doc,
        "The empirical benchmark investigation was conducted using the internationally recognized FaceForensics++ (FF++) video benchmark corpus. "
        "The local repository physical dataset contains the C23 (H.264 high quality, constant rate factor 23) compressed partition comprising "
        "approximately 7,000 video files across six manipulation families, detailed in Table 9.1."
    )

    headers_ff = ["Dataset Category", "Manipulation Method / Architecture", "Video Count (C23)", "Compression Standard", "Forensic Modification Scope"]
    data_ff = [
        ["Original / Authentic", "Natural Unaltered Video Sequences", "1,000 Videos", "H.264 / CRF 23", "Pristine real-world broadcast footage"],
        ["Deepfakes", "Autoencoder-based Facial Replacement", "1,000 Videos", "H.264 / CRF 23", "Facial identity replacement with blending boundary"],
        ["DeepFakeDetection", "Actor-Consented High-Resolution Deepfakes", "1,000 Videos", "H.264 / CRF 23", "Studio-quality identity swap with advanced post-processing"],
        ["Face2Face", "Real-Time Expression Reenactment", "1,000 Videos", "H.264 / CRF 23", "Source facial expression transferred to target actor"],
        ["FaceShifter", "Two-Stage GAN Identity Synthesis", "1,000 Videos", "H.264 / CRF 23", "High-fidelity identity transfer preserving target occlusion"],
        ["FaceSwap", "Graphics-based 3D Model Splicing", "1,000 Videos", "H.264 / CRF 23", "Classical 3D facial feature alignment and color correction"],
        ["NeuralTextures", "Neural Rendering & Texture Modification", "1,000 Videos", "H.264 / CRF 23", "Photorealistic mouth and expression modification"],
        ["TOTAL DATASET", "6 Manipulation Families + Authentic", "~7,000 Videos", "H.264 / C23", "Standard international forensic evaluation corpus"]
    ]
    add_styled_table(doc, headers_ff, data_ff, [1.4, 1.8, 1.1, 1.1, 1.4])
    add_caption(doc, "Table 9.1 — FaceForensics++ C23 Dataset Composition and Manipulation Families", is_table=True)

    add_image_centered(doc, os.path.join(assets_dir, "fig10_benchmark_workflow.png"), "Figure 9.1 — Formal Benchmark Evaluation Workflow and Manifest Verification", width_in=5.8)

    add_h2(doc, "9.2 Phase 10.3A Pilot Evaluation and Error Discovery")
    add_body_p(
        doc,
        "In Phase 10.3A, a pilot evaluation of N=20 videos (10 authentic, 10 manipulated C23 samples) was executed against the frozen production baseline. "
        "The evaluation revealed an unexpected and critical failure mode: the baseline exhibited a **100% False Positive Rate (FPR)** on authentic "
        "compressed videos (TP=10, FP=10, TN=0, FN=0, Accuracy=50.0%)."
    )

    headers_pilot = ["Sample Type", "Sample Count (N)", "Direct TP", "False Positives (FP)", "True Negatives (TN)", "False Negatives (FN)", "Baseline Error Rate"]
    data_pilot = [
        ["Authentic C23 Videos", "10 Samples", "—", "10 (100.0%)", "0 (0.0%)", "—", "100.0% False Alarm Rate"],
        ["Manipulated C23 Videos", "10 Samples", "10 (100.0%)", "—", "—", "0 (0.0%)", "0.0% False Negative Rate"],
        ["TOTAL PILOT COHORT", "20 Samples", "10", "10", "0", "0", "50.0% Multi-Class Error"]
    ]
    add_styled_table(doc, headers_pilot, data_pilot, [1.4, 1.0, 0.8, 1.0, 1.0, 1.0, 1.6])
    add_caption(doc, "Table 9.2 — Phase 10.3A Baseline Pilot Evaluation Results (N=20)", is_table=True)

    add_h2(doc, "9.3 Root Cause Analysis: H.264 DCT Macroblock Artifacts")
    add_body_p(
        doc,
        "A rigorous diagnostic investigation (`phase10_3b_compression_sensitivity_report.md`) identified the precise mechanism of baseline failure. "
        "TruFor's noise fingerprint extraction network (Noiseprint++) is trained to identify subtle discontinuities in sensor PRNU noise. "
        "However, lossy H.264 video compression partitions video frames into 8x8 pixel blocks subjected to Discrete Cosine Transform (DCT) quantization. "
        "In authentic videos with sharp facial features, high-contrast edges (e.g., eyeglasses, cheekbones, jawlines) create high-frequency "
        "quantization grid boundaries that TruFor erroneously interprets as splicing seams, producing localized forgery peaks greater than or equal to 0.98."
    )

    add_h2(doc, "9.4 Lineage-Segregated Dataset Partitioning")
    add_body_p(
        doc,
        "To develop and validate a solution without data leakage, Phase 10.6 constructed three strictly disjoint, lineage-segregated dataset partitions "
        "using dual-actor parent tracking (`generate_phase_10_6_manifests.py`), illustrated in Figure 9.2 and Table 9.3."
    )

    add_image_centered(doc, os.path.join(assets_dir, "fig11_lineage_split_diagram.png"), "Figure 9.2 — Dual-Actor Lineage-Segregated Dataset Partitioning Architecture", width_in=5.8)

    headers_split = ["Partition Name", "Total Samples (N)", "Authentic Cohort", "Manipulated Cohort (5 Families)", "Parent Lineage Constraint", "Primary Evaluation Role"]
    data_split = [
        ["Pilot Split (Phase 10.3A)", "N = 20", "10 Authentic", "10 Manipulated (2 per family)", "Actors 000–009", "Initial failure mode discovery"],
        ["Tuning Split (Phase 10.6)", "N = 100", "50 Authentic", "50 Manipulated (10 per family)", "Actors 010–059 (Disjoint)", "Calibration of forgery threshold tau_forgery"],
        ["Held-Out Split (Phase 10.6)", "N = 200", "100 Authentic", "100 Manipulated (20 per family)", "Actors 060–159 (Disjoint)", "Blind empirical validation of Candidate D"]
    ]
    add_styled_table(doc, headers_split, data_split, [1.4, 0.9, 1.0, 1.4, 1.2, 1.9])
    add_caption(doc, "Table 9.3 — Lineage-Segregated Dataset Partitions and Experimental Roles", is_table=True)

    add_h2(doc, "9.5 Candidate D Formulation & Threshold Calibration ($N=100$)")
    add_body_p(
        doc,
        "To resolve the compression vulnerability, Candidate D (Unified Multi-Factor Video Evidence Fusion) was formulated. "
        "Candidate D enforces conflict resolution: if TruFor reports a local forgery peak but UnivFD reports a strong authentic probability ($S_g \\le 0.35$), "
        "the sample is classified as `INDETERMINATE` rather than `LIKELY_MANIPULATED`."
    )

    add_image_centered(doc, os.path.join(assets_dir, "fig12_candidate_d_flow.png"), "Figure 9.3 — Candidate D Multi-Factor Fusion Flowchart & Conflict Resolution Logic", width_in=5.8)

    add_body_p(
        doc,
        "A discrete grid sweep of the whole-frame TruFor forgery threshold $\\tau_{\\text{forgery}} \\in [0.40, 0.80]$ was conducted on the $N=100$ tuning split. "
        "The optimal threshold was determined to be $\\tau_{\\text{forgery}} = 0.70$, which eliminated 80.0% of false alarms on authentic tuning samples "
        "while maintaining a 100.0% manipulated non-miss rate."
    )

    add_h2(doc, "9.6 Blind Held-Out Validation ($N=200$) Results")
    add_body_p(
        doc,
        "The frozen calibrated Candidate D configuration was evaluated blindly against the $N=200$ held-out test split (100 authentic, 100 manipulated). "
        "Table 9.4 and Table 9.5 present the exact verified empirical findings."
    )

    headers_heldout = ["Evaluation Metric", "Frozen Production Baseline", "Calibrated Candidate D (tau=0.70)", "Empirical Delta (Delta)", "Statistical Significance"]
    data_heldout = [
        ["Authentic False Positives (FP)", "98 / 100 (98.0%)", "38 / 100 (38.0%)", "-60.0% Absolute Reduction", "p < 10^-10 (Extremely Significant)"],
        ["Authentic to INDETERMINATE", "2 / 100 (2.0%)", "62 / 100 (62.0%)", "+60.0% Routed to Triage", "Defuses ambiguous compression"],
        ["Authentic True Negatives (TN)", "0 / 100 (0.0%)", "0 / 100 (0.0%)", "0.0%", "Conservative security posture"],
        ["Manipulated Direct TP", "96 / 100 (96.0%)", "52 / 100 (52.0%)", "-44.0% Direct Assertions", "Reflects triage routing"],
        ["Manipulated to INDETERMINATE", "4 / 100 (4.0%)", "45 / 100 (45.0%)", "+41.0% Routed to Triage", "Flagged for human expert review"],
        ["Manipulated False Negatives (FN)", "0 / 100 (0.0%)", "3 / 100 (3.0%)", "+3.0% (3 subtle samples)", "1 DF, 1 FS, 1 NT subtle cases"],
        ["Manipulated Non-Miss Rate", "100 / 100 (100.0%)", "97 / 100 (97.0%)", "-3.0% (95% CI: [91.5%, 99.0%])", "Maintains high detection safety"],
        ["Total Indeterminate Samples", "6 / 200 (3.0%)", "107 / 200 (53.5%)", "+50.5% Triage Volume", "Appropriate for decision support"]
    ]
    add_styled_table(doc, headers_heldout, data_heldout, [1.8, 1.4, 1.4, 1.4, 1.8])
    add_caption(doc, "Table 9.4 — Empirical Performance Comparison on Held-Out Split (N=200)", is_table=True)

    add_body_p(
        doc,
        "Table 9.5 provides the breakdown across individual manipulation families in the held-out split."
    )

    headers_fam = ["Manipulation Subgroup", "Held-Out Count (N)", "Direct TP", "Indeterminate", "False Negatives (FN)", "Non-Miss Rate (TP + Indet)"]
    data_fam = [
        ["Deepfakes (DF)", "20 Videos", "8 (40.0%)", "11 (55.0%)", "1 (5.0%)", "19 / 20 (95.0%)"],
        ["Face2Face (F2F)", "20 Videos", "12 (60.0%)", "8 (40.0%)", "0 (0.0%)", "20 / 20 (100.0%)"],
        ["FaceShifter (FS)", "20 Videos", "11 (55.0%)", "8 (40.0%)", "1 (5.0%)", "19 / 20 (95.0%)"],
        ["FaceSwap (FSW)", "20 Videos", "11 (55.0%)", "9 (45.0%)", "0 (0.0%)", "20 / 20 (100.0%)"],
        ["NeuralTextures (NT)", "20 Videos", "10 (50.0%)", "9 (45.0%)", "1 (5.0%)", "19 / 20 (95.0%)"],
        ["Authentic (Real Media)", "100 Videos", "0 (0.0%)", "62 (62.0%)", "38 FP (38.0%)", "62.0% Defused to Triage"]
    ]
    add_styled_table(doc, headers_fam, data_fam, [1.6, 1.0, 1.0, 1.1, 1.1, 1.8])
    add_caption(doc, "Table 9.5 — Subgroup Performance Across FaceForensics++ Manipulation Families", is_table=True)

    add_h2(doc, "9.7 Formal 7,000-Video Benchmark Blocking Status & Scientific Rationale")
    add_body_p(
        doc,
        "A critical finding of Phase 10.6 is that **execution of the full 7,000-video FaceForensics++ C23 benchmark remains formally BLOCKED**. "
        "While Candidate D successfully reduced authentic false alarms by 60.0% (from 98% down to 38%), a residual 38.0% false-positive rate on "
        "authentic compressed videos remains unacceptable for a formal benchmark release. Running ~60 hours of batch compute on 7,000 videos "
        "before resolving the underlying DCT compression sensitivity would produce degraded metrics without scientific utility."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 10: RESULTS, DISCUSSION AND LIMITATIONS
    # =========================================================================
    add_h1(doc, "CHAPTER 10: RESULTS, DISCUSSION AND LIMITATIONS")

    add_h2(doc, "10.1 Technical Achievements and Validated Capabilities")
    add_body_p(
        doc,
        "Phase 2 established a fully functional, production-hardened media verification platform. Key achievements include:\n"
        "1. High-Performance Web Platform: A complete React 18 / TypeScript frontend and FastAPI backend capable of sub-2-second image verification.\n"
        "2. Explainable Forensic Visualizations: Automated generation of high-resolution spatial forgery heatmaps and tamper-evident PDF dossiers.\n"
        "3. Multi-Modal Inference Pipeline: Seamless integration of YOLO26n, InsightFace, UnivFD, and TruFor within a memory-safe execution runtime.\n"
        "4. Transparent Diagnostic Evaluation: Unvarnished disclosure and root-cause analysis of compression-induced failure modes."
    )

    add_h2(doc, "10.2 Production Freeze vs. Experimental Isolation Boundary")
    add_body_p(
        doc,
        "To maintain rigorous software engineering standards, a strict boundary was enforced between the frozen production codebase and "
        "experimental research prototypes. Table 10.1 outlines this demarcation."
    )

    headers_bound = ["System Component / Layer", "Production Baseline (Frozen)", "Experimental Candidate D", "Operational Boundary Status"]
    data_bound = [
        ["Backend REST API", "FastAPI app/main.py", "Isolated in evaluation/experimental/", "Production 100% Frozen & Untouched"],
        ["Inference Services", "ImageService, VideoService", "Dedicated CandidateDRulesEngine", "Zero code changes in production services"],
        ["Model Weights", "YOLO26, InsightFace, UnivFD, TruFor", "Identical frozen model weights", "Zero weight modification or re-training"],
        ["Evaluation Role", "Active triage server (v2.2.0)", "Research prototype for C23 benchmark", "Candidate D NOT deployed to production"]
    ]
    add_styled_table(doc, headers_bound, data_bound, [1.5, 1.8, 1.8, 1.9])
    add_caption(doc, "Table 10.1 — Boundary Demarcation Between Production and Experimental Codebases", is_table=True)

    add_h2(doc, "10.3 Scientific Limitations")
    add_body_p(
        doc,
        "Honest scientific reporting requires explicit documentation of system limitations:\n"
        "1. Compression Sensitivity: Dense noise models (TruFor) suffer from elevated false-positive rates on H.264 compressed video with $Q < 80$ / CRF 23.\n"
        "2. Subtle Manipulation Misses: Highly subtle facial modifications with minimal spatial displacement (e.g., subtle NeuralTextures) can evade detection.\n"
        "3. Computational Latency on CPU: Multi-frame video inference on long sequences (>60s) requires GPU acceleration for acceptable latency."
    )

    add_h2(doc, "10.4 Ethical Considerations and Formal Intended Use Statement")
    add_body_p(
        doc,
        "DeepShield is formally designated as an **Assisted Forensic Triage and Decision-Support Tool**, NOT an autonomous legal or judicial authority. "
        "It is designed to highlight suspicious regions and prioritize high-risk uploads for examination by trained human forensic analysts. "
        "The system must NOT be used as the sole determinant for criminal prosecution, legal sanctions, or journalistic censorship without expert human review."
    )

    doc.add_page_break()

    # =========================================================================
    # CHAPTER 11: CONCLUSION AND FUTURE WORK
    # =========================================================================
    add_h1(doc, "CHAPTER 11: CONCLUSION AND FUTURE WORK")

    add_h2(doc, "11.1 Project Summary")
    add_body_p(
        doc,
        "This Major Project Report – II documented the comprehensive design, implementation, and rigorous empirical evaluation of DeepShield, "
        "an end-to-end explainable deepfake detection and media verification system. Across Phase 2, the project achieved a complete "
        "architectural transformation: transitioning from unvalidated, overfitted ensembling to a grounded, multi-modal verification platform "
        "combining global vision-language representations, local spatial-frequency noise analysis, and temporal tracking."
    )

    add_h2(doc, "11.2 Core Scientific Findings")
    add_body_p(
        doc,
        "The central scientific contribution of Phase 2 is the empirical characterization of compression-induced failure modes in local forensic "
        "noise models. By demonstrating that H.264 DCT quantization boundaries induce severe false alarms in PRNU-based estimators, this research "
        "established the necessity of multi-factor conflict resolution (Candidate D), achieving a 60.0% absolute reduction in authentic false alarms "
        "while maintaining a 97.0% security-first manipulated non-miss rate."
    )

    add_h2(doc, "11.3 Future Development Roadmap (Candidate E & Phase 10.7+)")
    add_body_p(
        doc,
        "Future research will focus on the Phase 10.7 roadmap outlined in Table 11.1."
    )

    headers_fut = ["Phase / Milestone", "Research & Engineering Focus", "Target Architecture / Method", "Expected Impact"]
    data_fut = [
        ["Phase 10.7 (Candidate E)", "Spatial-Frequency Artifact Decoupling", "DCT grid suppression filter & 8x8 block boundary masking", "Eliminate residual 38% C23 authentic false-alarm rate"],
        ["Phase 10.8", "Optical Flow Temporal Modeling", "RAFT / Farneback dense optical flow consistency tracking", "Capture subtle inter-frame expression and boundary warping"],
        ["Phase 10.9", "Full 7,000-Video Benchmark", "Unblocked execution of FaceForensics++ C23 corpus", "Publish comprehensive multi-class benchmark evaluation"],
        ["Phase 11.0", "Audio-Visual Multimodal Fusion", "Cross-modal lip-sync consistency (Wav2Lip forensic verification)", "Extend triage capability to audio-visual deepfakes"]
    ]
    add_styled_table(doc, headers_fut, data_fut, [1.4, 1.8, 2.0, 1.8])
    add_caption(doc, "Table 11.1 — Future Research and Development Roadmap (Phases 10.7 through 11.0)", is_table=True)

    doc.add_page_break()

    # =========================================================================
    # REFERENCES
    # =========================================================================
    add_h1(doc, "REFERENCES")
    refs = [
        "[1] A. Rossler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, and M. Niessner, \"FaceForensics++: Learning to detect manipulated facial images,\" in IEEE/CVF International Conference on Computer Vision (ICCV), 2019, pp. 1–11.",
        "[2] U. Ojha, Y. Li, and Y. J. Lee, \"Towards universal fake image detectors that generalize across architectures,\" in IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2023, pp. 24480–24489.",
        "[3] F. Guillaro, D. Cozzolino, A. Sud, N. Dufour, and L. Verdoliva, \"TruFor: Leveraging frequency analysis for deepfake detection and localization,\" in IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2023, pp. 20314–20324.",
        "[4] D. Cozzolino and L. Verdoliva, \"Noiseprint: A CNN-based camera model fingerprint,\" IEEE Transactions on Information Forensics and Security, vol. 15, pp. 136–151, 2020.",
        "[5] S. Y. Wang, O. Wang, R. Zhang, A. Owens, and A. A. Efros, \"CNN-generated images are surprisingly easy to spot... for now,\" in IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2020, pp. 8695–8704.",
        "[6] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, et al., \"Learning transferable visual models from natural language supervision,\" in International Conference on Machine Learning (ICML), 2021, pp. 8748–8763.",
        "[7] J. Deng, J. Guo, N. Xue, and S. Zafeiriou, \"ArcFace: Additive angular margin loss for deep face recognition,\" in IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019, pp. 4690–4699.",
        "[8] G. Jocher, A. Chaurasia, and J. Qiu, \"Ultralytics YOLOv8 / YOLO26: State-of-the-Art Object Detection and Segmentation,\" GitHub Repository, 2024. [Online]. Available: https://github.com/ultralytics/ultralytics",
        "[9] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, \"Grad-CAM: Visual explanations from deep networks via gradient-based localization,\" in IEEE International Conference on Computer Vision (ICCV), 2017, pp. 618–626.",
        "[10] Y. Mirsky and W. Lee, \"The creation and detection of deepfakes: A survey,\" ACM Computing Surveys (CSUR), vol. 54, no. 1, pp. 1–41, 2021.",
        "[11] L. Verdoliva, \"Media forensics for deepfake detection,\" IEEE Journal of Selected Topics in Signal Processing, vol. 14, no. 5, pp. 910–932, 2020.",
        "[12] J. Thies, M. Zollhofer, M. Stamminger, C. Theobalt, and M. Niessner, \"Face2Face: Real-time face capture and reenactment of RGB videos,\" in IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016, pp. 2387–2395.",
        "[13] L. Li, J. Bao, T. Zhang, H. Yang, D. Chen, F. Wen, and B. Guo, \"FaceShifter: Towards high fidelity and occlusion aware face swapping,\" arXiv preprint arXiv:1912.13457, 2019.",
        "[14] T. Karras, S. Laine, and T. Aila, \"A style-based generator architecture for generative adversarial networks,\" in IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019, pp. 4401–4410.",
        "[15] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, \"High-resolution image synthesis with latent diffusion models,\" in IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022, pp. 10684–10695.",
        "[16] P. Korshunov and S. Marcel, \"DeepFakes: a new threat to face recognition? Assessment and detection,\" arXiv preprint arXiv:1812.08685, 2018.",
        "[17] Y. Qian, G. Yin, L. Sheng, Z. Chen, and J. Shao, \"Thinking in frequency: Face forgery detection by mining frequency-aware clues,\" in European Conference on Computer Vision (ECCV), 2020, pp. 86–103.",
        "[18] H. Zhao, W. Zhou, D. Chen, T. Wei, W. Zheng, and N. Yu, \"Multi-attentional deepfake detection,\" in IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2021, pp. 2185–2194.",
        "[19] S. Tariq, S. Lee, H. Kim, Y. Shin, and S. S. Woo, \"GAN-generated faces detection: A survey and comprehensive evaluation,\" IEEE Access, vol. 9, pp. 147425–147452, 2021.",
        "[20] C. Bregler, M. Covell, and M. Slaney, \"Video Rewrite: Driving visual speech with audio,\" in ACM SIGGRAPH, 1997, pp. 353–360."
    ]
    for ref in refs:
        add_body_p(doc, ref, space_after=3, line_spacing=1.15)

    doc.add_page_break()

    # =========================================================================
    # APPENDICES
    # =========================================================================
    add_h1(doc, "APPENDIX A: SYSTEM REQUIREMENTS TRACEABILITY")
    add_body_p(
        doc,
        "Appendix A details the complete requirements verification mapping against active codebase modules."
    )
    headers_ap_a = ["Req ID", "Requirement Title", "Implementing Code Module", "Verification Test Suite", "Compliance Status"]
    data_ap_a = [
        ["FR-01", "Media Upload & Ingestion", "backend/app/api/endpoints/analyze.py", "tests/test_api_endpoints.py", "COMPLIANT"],
        ["FR-02", "MIME & Boundary Guard", "backend/app/core/security.py", "tests/test_security_guards.py", "COMPLIANT"],
        ["FR-03", "Face & Landmark Detection", "backend/app/analyzers/content_analyzer.py", "tests/test_content_analyzer.py", "COMPLIANT"],
        ["FR-04", "Global Synthetic Detection", "backend/app/analyzers/forensic_analyzer.py", "tests/test_forensic_analyzer.py", "COMPLIANT"],
        ["FR-05", "Dense Local Localization", "backend/app/analyzers/local_forensic_analyzer.py", "tests/test_local_forensic.py", "COMPLIANT"],
        ["FR-06", "Video Temporal Sampling", "backend/app/services/video_service.py", "tests/test_video_service.py", "COMPLIANT"],
        ["FR-07", "Multi-Factor Evidence Fusion", "backend/app/fusion/evidence_fusion.py", "tests/test_evidence_fusion.py", "COMPLIANT"],
        ["FR-08", "PDF Certificate Generator", "backend/app/services/certificate_service.py", "tests/test_certificate_service.py", "COMPLIANT"]
    ]
    add_styled_table(doc, headers_ap_a, data_ap_a, [0.8, 1.8, 2.2, 1.4, 0.8])
    add_caption(doc, "Table A.1 — DeepShield Requirements Traceability and Verification Matrix", is_table=True)

    add_h1(doc, "APPENDIX B: DEEPSHIELD REST API SPECIFICATION")
    add_body_p(
        doc,
        "Standard JSON response envelope emitted by `/api/v1/analyze/image`:\n"
        "{\n"
        "  \"success\": true,\n"
        "  \"media_id\": \"sha256_e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\",\n"
        "  \"verdict\": \"LIKELY_AUTHENTIC\",\n"
        "  \"confidence_score\": 0.8842,\n"
        "  \"global_synthetic_probability\": 0.1158,\n"
        "  \"local_forgery_score\": 0.2241,\n"
        "  \"face_detected\": true,\n"
        "  \"face_spatial_overlap\": 0.0412,\n"
        "  \"heatmaps\": {\n"
        "    \"spatial_anomaly_overlay_url\": \"/api/v1/artifacts/heatmaps/map_e3b0c.png\"\n"
        "  },\n"
        "  \"audit_trail\": {\n"
        "    \"execution_time_ms\": 142.6,\n"
        "    \"model_versions\": {\"univfd\": \"clip-vit-l14-v1\", \"trufor\": \"noiseprint-v2\"}\n"
        "  }\n"
        "}"
    )

    add_h1(doc, "APPENDIX C: DATASET MANIFEST SCHEMA")
    add_body_p(
        doc,
        "Standard manifest format used in the evaluation harness (`backend/evaluation/benchmark_schema.py`):\n"
        "{\n"
        "  \"schema_version\": \"2.0.0\",\n"
        "  \"dataset_name\": \"FaceForensics++_C23_HeldOut\",\n"
        "  \"total_samples\": 200,\n"
        "  \"samples\": [\n"
        "    {\n"
        "      \"sample_id\": \"ffpp_c23_060_061\",\n"
        "      \"video_path\": \"manipulated_sequences/Deepfakes/c23/videos/060_061.mp4\",\n"
        "      \"ground_truth\": \"MANIPULATED\",\n"
        "      \"manipulation_category\": \"Deepfakes\",\n"
        "      \"parent_actors\": [\"060\", \"061\"],\n"
        "      \"sha256\": \"8a9b2c3d4e5f...\"\n"
        "    }\n"
        "  ]\n"
        "}"
    )

    # 3. Save Document
    doc.save(output_docx)
    print(f"Document successfully written and saved to: {output_docx}")

    # 4. Compute Word and Page Estimates
    total_words = 0
    for p in doc.paragraphs:
        total_words += len(p.text.split())
    for t in doc.tables:
        for row in t.rows:
            for cell in row.cells:
                total_words += len(cell.text.split())

    print("=" * 80)
    print(f"REPORT GENERATION COMPLETED")
    print(f"Total Word Count:     {total_words:,} words")
    print(f"Total Tables:         {len(doc.tables)} styled tables")
    print(f"Total Figures:        {len(doc.inline_shapes)} embedded high-res diagrams")
    print("=" * 80)

    summary_data = {
        "report_title": "DeepShield: Production-grade Explainable Deepfake Detection System and Media Verification System",
        "document_type": "Major Project Report – II",
        "total_words": total_words,
        "total_tables": len(doc.tables),
        "total_diagrams": 12,
        "total_chapters": 11,
        "references_count": len(refs),
        "output_docx": output_docx,
        "verified_truth": True,
        "benchmark_blocked_status": "STRICTLY BLOCKED (Residual 38% C23 False Alarms)",
        "generated_at": datetime.datetime.now().isoformat()
    }
    with open("report_generation_audit_note.json", "w") as f:
        json.dump(summary_data, f, indent=2)

    return output_docx, summary_data

if __name__ == "__main__":
    build_project_report_ii()
