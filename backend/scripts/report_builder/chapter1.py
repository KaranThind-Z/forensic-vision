# -*- coding: utf-8 -*-
"""
DeepShield AI: Chapter 1 (Project Profile) - Calibrated for Exactly 4 Pages (Pages 8–11)
"""

from report_builder.helpers import (
    add_chapter, add_section, add_subsection, add_body_paragraph,
    add_callout, add_table
)

def add_chapter_1(doc):
    add_chapter(doc, 1, "Project Profile")

    add_section(doc, "1.1", "Project Definition and Operational Context")
    add_body_paragraph(
        doc,
        "DeepShield AI is an automated, explainable digital media forensics platform developed as a B.Tech Computer Science "
        "and Engineering Major Project (2023–27 academic cohort) at Shaheed Bhagat Singh State University, Ferozepur. "
        "The platform provides an end-to-end software system for verifying the authenticity of digital images and video "
        "streams suspected of containing synthetic manipulation—including neural face swaps, generative adversarial network "
        "(GAN) artifacts, latent diffusion imagery, and localized copy-move splicing."
    )
    add_body_paragraph(
        doc,
        "Unlike academic prototypes that evaluate exclusively on curated, pristine benchmark datasets, DeepShield AI is "
        "specifically architected to withstand the lossy re-compression, chroma subsampling, and spatial downscaling typical "
        "of social media channels (e.g., WhatsApp, X, Telegram). The platform operates within a strict 4 GB VRAM consumer "
        "hardware budget, bringing forensic verification to local workstations without requiring multi-thousand-dollar cloud "
        "accelerators or exposing sensitive investigative media to third-party APIs."
    )

    add_section(doc, "1.2", "Motivation and Societal Imperative")
    add_body_paragraph(
        doc,
        "The exponential advancement of generative artificial intelligence has democratized the synthesis of photorealistic "
        "digital forgeries. Commodity software tools—such as DeepFaceLab, FaceFusion, Stable Diffusion, and Midjourney—allow "
        "adversaries to generate deceptive audio-visual media with minimal technical expertise. The weaponization of synthetic "
        "media manifests across multiple acute societal vulnerabilities:"
    )
    add_table(
        doc,
        ["Threat Vector", "Core Generative Mechanism", "Documented Real-World Societal & Institutional Impact"],
        [
            ["Non-Consensual Imagery", "Latent Diffusion Inpainting & Identity Transfer", "Severe psychological trauma, targeted harassment, and extortion of private individuals."],
            ["Political Disinformation", "Audio-Visual Neural Lip-Sync & Face Swapping", "Fabrication of public official statements during active electoral campaigns."],
            ["Financial Fraud & KYC Spoof", "Real-Time GAN Stream Injection & Deepfakes", "Bypassing biometric identity verification systems in mobile banking applications."],
            ["Evidentiary Poisoning", "Selective Pixel Splicing & AI Inpainting", "Undermining judicial trust in digital photographs and CCTV footage submitted in courts."],
        ],
        "Table 1.1: Taxonomy of Modern Synthetic Media Threat Vectors and Documented Societal Impact",
        col_widths=[1.5, 1.8, 3.1],
        font_size=8.8,
    )
    add_body_paragraph(
        doc,
        "Compounding this threat is the 'Liar's Dividend' phenomenon: as public awareness of deepfakes expands, culpable "
        "actors plausibly dismiss genuine recordings of corruption or misconduct as synthetic fabrications. Confronting this "
        "crisis requires accessible, rigorous, and explainable forensic tools that provide deterministic evidence rather "
        "than opaque confidence scores."
    )

    add_subsection(doc, "1.2.1", "Technical Evolution of Generative Synthesis Paradigms")
    add_body_paragraph(
        doc,
        "From an engineering perspective, the evolution of deepfakes has unfolded across three distinct generative generations: "
        "(1) First-Generation Autoencoders (2017–2019)—architectures such as DeepFakes and FaceSwap that utilized shared encoder "
        "and dual decoder networks, producing noticeable boundary blending seams and eye-blinking anomalies; (2) Second-Generation "
        "Generative Adversarial Networks (2019–2022)—models such as StyleGAN and StarGAN utilizing min-max adversarial games "
        "and transposed convolutions, which introduced characteristic periodic lattice artifacts into spatial frequency spectra; "
        "and (3) Third-Generation Latent Diffusion Models (2022–Present)—frameworks such as Stable Diffusion, Midjourney, and "
        "Flux that iteratively reverse Markovian Gaussian noise processes in latent space, eliminating traditional upsampling "
        "checkerboards while introducing subtle cross-attention spatial inconsistencies."
    )

    add_section(doc, "1.3", "Scope and Hardware Boundary Conditions")
    add_body_paragraph(
        doc,
        "The engineering scope of DeepShield AI was established around strict operational boundary conditions reflecting "
        "real-world investigative environments:"
    )
    add_body_paragraph(
        doc,
        "1. Consumer Hardware Boundary: The complete multi-model inference pipeline must execute within a 4 GB VRAM envelope "
        "(specifically validated on an NVIDIA GeForce RTX 2050 laptop GPU) with automatic CPU fallback, eliminating reliance "
        "on multi-GPU clusters."
    )
    add_body_paragraph(
        doc,
        "2. Input Modality Coverage: The system handles both static imagery (JPEG, PNG, WebP) and multi-frame video containers "
        "(MP4, AVI, MOV), providing temporal frame sampling and peak anomaly aggregation."
    )
    add_body_paragraph(
        doc,
        "3. Cross-Domain Generalization: The forensic engine must detect both facial identity swaps (FaceForensics++) and "
        "completely synthetic non-facial diffusion scenes (DF40 benchmark) without requiring domain retraining."
    )
    add_body_paragraph(
        doc,
        "4. Full-Stack Explainability: Binary 'Fake/Real' verdicts are strictly prohibited. The system must produce visual "
        "spatial evidence, including Grad-CAM activation maps, TruFor pixel-noise localization heatmaps, and Section 4.5 "
        "object-level manipulation badges."
    )

    add_section(doc, "1.4", "Objectives of DeepShield AI")
    add_body_paragraph(
        doc,
        "Our undergraduate engineering team defined four primary technical and architectural objectives:"
    )
    add_body_paragraph(
        doc,
        "Objective 1 (Architectural Efficiency): Pivot away from memory-prohibitive Vision Transformer (ViT) stacks to a "
        "fine-tuned EfficientNet-B2 spatial backbone paired with CPU-native 2D Haar Wavelet analysis, slashing peak VRAM by 68%."
    )
    add_body_paragraph(
        doc,
        "Objective 2 (Supervised Decision Fusion): Replace heuristic score averaging with an 11-feature Random Forest "
        "meta-classifier trained on 227 domain-mixed samples to intelligently arbitrate conflicting detector signals."
    )
    add_body_paragraph(
        doc,
        "Objective 3 (False Positive Suppression): Formulate and implement the Global Authentic Veto—a deterministic rule "
        "that overrides spurious localized pixel-noise alarms when global spatial and spectral cues jointly confirm authenticity."
    )
    add_body_paragraph(
        doc,
        "Objective 4 (Production-Grade Web Application): Deliver a responsive FastAPI backend paired with an accessible "
        "React 18 dashboard featuring light/dark mode support, synchronized UI states, and 46 automated regression tests."
    )

    add_subsection(doc, "1.4.1", "Quantitative Verification Criteria for B.Tech Submission")
    add_body_paragraph(
        doc,
        "To ensure objective, measurable success, our project committee established explicit quantitative benchmarks: "
        "(1) Real-World Verification Accuracy >= 70.0% on held-out in-the-wild media; (2) False Positive Rate on authentic "
        "broadcast and webcam footage <= 5.0%; (3) Peak GPU VRAM utilization <= 3.80 GB under full multi-model inference; "
        "(4) Single-image static verification latency <= 2.0 seconds; and (5) 100% test pass rate across all automated frontend "
        "and backend regression verification scripts."
    )

    add_section(doc, "1.5", "Target Users and Investigative Use Cases")
    add_body_paragraph(
        doc,
        "DeepShield AI is engineered for three distinct primary user groups: (1) Investigative Journalists and Fact-Checkers "
        "requiring rapid verification of breaking social-media footage; (2) Law Enforcement and Digital Forensic Examiners "
        "requiring reproducible, air-gapped forensic artifact generation for court submissions; and (3) Digital Media Platforms "
        "and Educational Institutions seeking automated, privacy-preserving content moderation."
    )

    add_section(doc, "1.6", "Key Technical Deliverables")
    add_body_paragraph(
        doc,
        "The final submission of DeepShield AI v4.0.0 (certified at commit `e8fc43f`, November 2026) delivers a "
        "comprehensive software and research package: a high-performance Python FastAPI server, a compiled React 18 "
        "Vite web dashboard, a trained Random Forest fusion artifact, a 46-test automated regression verification suite, "
        "and complete phase-by-phase diagnostic audit logs. By demonstrating that robust, explainable deepfake verification "
        "can run locally on a 4 GB consumer GPU, our project provides an accessible, open-source contribution to digital "
        "media forensics and technological integrity."
    )
