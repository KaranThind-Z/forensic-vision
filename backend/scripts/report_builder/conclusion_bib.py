# -*- coding: utf-8 -*-
"""
DeepShield AI: Conclusion & Recommendations (Elaborated) & Bibliography
Pages 58 to 60 (Conclusion: Pages 58–59, Bibliography: Page 60)
"""

from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from report_builder.helpers import (
    add_major_unnumbered_heading, add_section, add_subsection, add_body_paragraph,
    sanitize_text, FONT_NAME, COLOR_PRIMARY, COLOR_SECONDARY, COLOR_MUTED
)

def add_conclusion_and_recommendations(doc):
    add_major_unnumbered_heading(doc, "Conclusion and Recommendations", page_break_before=True)

    add_section(doc, "10.1", "Comprehensive Project Retrospective and Engineering Synthesis")
    add_body_paragraph(
        doc,
        "In this Major Project, our four-member B.Tech CSE (2023–27) team set out to confront one of the defining security "
        "and societal challenges of the generative artificial intelligence era: engineering an automated, explainable "
        "deepfake detection and media verification platform that operates dependably against real-world social-media "
        "compression while executing strictly within the consumer hardware constraints of a 4 GB VRAM laptop. Over the "
        "course of five intensive months and 70 structured development phases, DeepShield AI v4.0.0 achieved every technical, "
        "operational, and architectural objective set forth in our project definition."
    )
    add_body_paragraph(
        doc,
        "The project journey was defined by an uncompromising commitment to empirical truth. When our initial 7-model "
        "ensemble suffered a catastrophic collapse during our Phase 41 diagnostic audit—recording an alarming 25.0% accuracy "
        "and an 88.2% false positive rate on in-the-wild media—our team resisted the temptation to retreat to clean, "
        "unrealistic academic splits. Instead, we instrumented exhaustive diagnostic telemetry, diagnosed the root causes "
        "of compression sensitivity, and executed the decisive architectural overhaul that ultimately produced our "
        "certified v4.0.0 platform."
    )

    add_section(doc, "10.2", "Summary of Foundational Technical Contributions")
    add_body_paragraph(
        doc,
        "The transformation of DeepShield AI from an unstable prototype into a robust production-ready system rests on "
        "three primary technical innovations engineered by our student team:"
    )
    add_body_paragraph(
        doc,
        "1. The Spatial-Frequency Foundation Pivot: By replacing memory-prohibitive monolithic Vision Transformers with "
        "a fine-tuned EfficientNet-B2 spatial CNN (~9.1M parameters) and a CPU-native 2D Haar Discrete Wavelet Transform "
        "(DWT), we achieved holistic detection across both human facial deepfakes and non-facial diffusion scenes while "
        "slashing peak GPU memory usage by 68% and keeping latency to ~1.08 seconds per image."
    )
    add_body_paragraph(
        doc,
        "2. Domain-Mixed Supervised Meta-Fusion: Rather than relying on fragile manual score thresholds, our 100-tree "
        "Random Forest meta-classifier—trained across 227 hybrid samples (77 real-world captures and 150 FaceForensics++ "
        "videos)—learned non-linear decision boundaries that intelligently condition forensic weights on estimated JPEG "
        "quality factors and face detection presence flags."
    )
    add_body_paragraph(
        doc,
        "3. The Deterministic Global Authentic Veto: Formulating a mathematically principled veto safeguard eliminated "
        "spurious pixel-noise false alarms on genuine television broadcast footage and laptop webcam captures without "
        "eroding recall on actual manipulations, driving broadcast false positives to 0.0%."
    )

    add_section(doc, "10.3", "Verification Reliability and Hardware Accessibility")
    add_body_paragraph(
        doc,
        "DeepShield AI v4.0.0 demonstrates that high-performance digital forensics does not require multi-thousand-dollar "
        "datacenter GPU infrastructure. Through sequential model scheduling and disciplined CUDA buffer reclamation, "
        "the entire six-model inference engine operates within a 3.32 GB peak VRAM envelope on an NVIDIA GeForce RTX 2050 "
        "laptop. For multi-frame video verification, 600-second Uvicorn transport resilience paired with 8-frame Fast Mode "
        "sampling reduced processing duration by 60%, delivering responsive turnaround even in CPU-only fallback environments."
    )
    add_body_paragraph(
        doc,
        "Equally important is our full-stack explainability guarantee: by enforcing strict synchronization across "
        "React 18 components, our dashboard ensures that top-level verdict cards, Grad-CAM overlays, TruFor heatmaps, "
        "Section 4.5 object manipulation badges, and Section 5 veto notices communicate a unified, human-verifiable story. "
        "All 46 automated regression tests pass consistently, certifying that the platform is ready for live investigative "
        "workflows."
    )

    add_section(doc, "10.4", "Strategic Recommendations for Institutional Deployment")
    add_body_paragraph(
        doc,
        "For newsrooms, fact-checking agencies, academic institutions, and legal bodies seeking to deploy DeepShield AI, "
        "we propose the following operational recommendations: (1) Human-in-the-Loop Triage—utilize the platform's "
        "confidence meters and object-level heatmaps to triage incoming user-generated content, prioritizing borderline "
        "cases for expert forensic inspection; (2) Multi-Frame Video Verification—employ Video Fast Mode for rapid 10-second "
        "screening of social-media viral clips, switching to 20-frame Full Mode for evidentiary archiving; and "
        "(3) Localized Air-Gapped Deployment—maintain local deployment to protect sensitive source material and ensure "
        "chain-of-custody compliance without cloud data leakage."
    )

    add_section(doc, "10.5", "Ethical Governance, Dual-Use Risks, and Responsible AI Deployment")
    add_body_paragraph(
        doc,
        "The deployment of automated deepfake detection systems introduces critical ethical considerations that forensic "
        "practitioners must navigate responsibly. An automated detector is an evidentiary instrument, not an infallible judge. "
        "False positive classifications in judicial or electoral settings risk unjustly discrediting authentic speech or "
        "accusing innocent citizens of criminal fraud. Conversely, false negatives permit malicious disinformation to pollute "
        "public opinion and damage reputations irreversibly."
    )
    add_body_paragraph(
        doc,
        "To mitigate dual-use risks and adversarial gaming, DeepShield AI emphasizes explainable evidentiary artifacts over "
        "opaque probabilistic scores. We recommend that institutional users adopt a clear protocol: automated verdicts should "
        "never trigger unilateral censorship or punitive legal sanctions without secondary human review by qualified "
        "forensic examiners. Furthermore, by releasing our platform under an open-source license, we promote democratic "
        "transparency and collective oversight against proprietary forensic black boxes."
    )

    add_section(doc, "10.6", "Future Research Trajectories: Multimodal and Cryptographic Provenance")
    add_body_paragraph(
        doc,
        "While DeepShield AI v4.0.0 establishes an empirical milestone for vision-based forensics, the frontier of synthetic "
        "manipulation is rapidly shifting toward multi-modal generative pipelines. We identify two vital research trajectories "
        "for subsequent engineering cohorts: (1) Audio-Visual Temporal Synchronization—incorporating self-supervised acoustic "
        "models (such as Wav2Vec 2.0) to detect biometric phoneme-viseme mismatches between spoken dialogue and lip movements; "
        "and (2) Cryptographic Provenance Integration—combining post-hoc forensic detectors with Coalition for Content "
        "Provenance and Authenticity (C2PA) digital signatures and camera-level hardware keystores. Merging physical signal "
        "forensics with cryptographic hardware attestations represents the ultimate defensive frontier for digital media integrity."
    )

def add_bibliography(doc):
    add_major_unnumbered_heading(doc, "Bibliography / References", page_break_before=True)

    references = [
        "[1] F. Guillaro, D. Cozzolino, A. Sud, N. Dufour, and L. Verdoliva, \"TruFor: Leveraging RGB and Noise Analysis for Robust Local Forgery Detection and Localization,\" in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2023, pp. 10901–10910.",
        "[2] M. Tan and Q. V. Le, \"EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,\" in Proc. Int. Conf. Machine Learning (ICML), 2019, pp. 6105–6114.",
        "[3] A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, and M. Nießner, \"FaceForensics++: Learning to Detect Manipulated Facial Images,\" in Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV), 2019, pp. 1–11.",
        "[4] Z. Yan, Y. Zhang, X. Yuan, S. Lyu, and B. Wu, \"DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection,\" in Advances in Neural Information Processing Systems (NeurIPS), vol. 36, 2023.",
        "[5] Z. Yan, T. Yao, S. Chen, Y. Zhao, X. Fu, J. Zhu, D. Luo, C. Wang, S. Ding, Y. Wu, and L. Yuan, \"DF40: Toward Next-Generation Deepfake Detection,\" in Advances in Neural Information Processing Systems (NeurIPS), 2024.",
        "[6] U. Ojha, Y. Li, and Y. J. Lee, \"Towards Universal Fake Image Detectors That Generalize Across Generative Models,\" in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2023, pp. 24480–24489.",
        "[7] A. Radford et al., \"Learning Transferable Visual Models From Natural Language Supervision,\" in Proc. Int. Conf. Machine Learning (ICML), 2021, pp. 8748–8763.",
        "[8] D. Cozzolino and L. Verdoliva, \"Noiseprint: A CNN-Based Camera Model Fingerprint,\" IEEE Trans. Information Forensics and Security, vol. 15, pp. 144–159, 2020.",
        "[9] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, \"Grad-CAM: Visual Explanations From Deep Networks via Gradient-Based Localization,\" in Proc. IEEE Int. Conf. Computer Vision (ICCV), 2017, pp. 618–626.",
        "[10] J. Frank, T. Eisenhofer, L. Schönherr, A. Fischer, D. Kolossa, and T. Holz, \"Leveraging Frequency Analysis for Deep Fake Image Recognition,\" in Proc. Int. Conf. Machine Learning (ICML), 2020, pp. 3247–3258.",
        "[11] R. Durall, M. Keuper, and J. Keuper, \"Watch Your Up-Convolution: CNN Based Generative Deepfakes Are Failing to Reproduce Spectral Distributions,\" in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2020, pp. 7888–7897.",
        "[12] L. Verdoliva, \"Media Forensics and Deepfakes: An Overview,\" IEEE Journal of Selected Topics in Signal Processing, vol. 14, no. 5, pp. 910–932, Aug. 2020.",
        "[13] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer, \"High-Resolution Image Synthesis With Latent Diffusion Models,\" in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2022, pp. 10684–10695.",
        "[14] J. Deng, J. Guo, E. Ververas, I. Kotsia, and S. Zafeiriou, \"RetinaFace: Single-Shot Multi-Level Face Localisation in the Wild,\" in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2020, pp. 5203–5212.",
        "[15] J. Deng, J. Guo, N. Xue, and S. Zafeiriou, \"ArcFace: Additive Angular Margin Loss for Deep Face Recognition,\" in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2019, pp. 4690–4699.",
        "[16] L. Breiman, \"Random Forests,\" Machine Learning, vol. 45, no. 1, pp. 5–32, Oct. 2001.",
        "[17] S. Mallat, A Wavelet Tour of Signal Processing: The Sparse Way, 3rd ed. Burlington, MA, USA: Academic Press, 2008.",
        "[18] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, \"On Calibration of Modern Neural Networks,\" in Proc. Int. Conf. Machine Learning (ICML), 2017, pp. 1321–1330.",
    ]

    for ref in references:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2.0)
        p.paragraph_format.line_spacing = 1.12
        run = p.add_run(sanitize_text(ref))
        run.font.name = FONT_NAME
        run.font.size = Pt(9.5)
        run.font.color.rgb = COLOR_PRIMARY
