# DeepShield AI: Design and Development of an Automated Deepfake Detection and Media Verification Platform

## PROGRESS REPORT — II

**A Major Project Report (Phase 2)**  
Submitted in partial fulfillment of the requirements for the degree of  
**Bachelor of Technology**  
in  
**Computer Science & Engineering**

---

### Submitted by:

| Student Name | University Roll No. | Project Role |
| :--- | :---: | :--- |
| **Jaskaran Singh** | 235040 | Team Leader, ML & System Integration Lead |
| **Japjit Kaur** | 235038 | Frontend Architecture & Forensic Visualization Lead |
| **Hardev Singh** | 235035 | Backend Pipeline & Security Infrastructure Lead |
| **Kawalpreet Kaur** | 235043 | Quality Assurance & Forensic Evaluation Lead |

### Under the Guidance of:
**Asst. Prof. Pawan Luthra**  
Department of Computer Science & Engineering  

```
                 =================================================
                 SHAHEED BHAGAT SINGH STATE UNIVERSITY
                 FEROZEPUR, PUNJAB — 152004, INDIA
                 (Established by the Punjab State Government)
                 =================================================
```

**Academic Session:** 2025 – 2026  
**Document Classification:** Major Project Progress Report — Phase II  
**Date of Submission:** October 4, 2026  

---

\newpage

## CERTIFICATE

This is to certify that the Major Project Progress Report — II entitled **"DeepShield AI: Design and Development of an Automated Deepfake Detection and Media Verification Platform"** submitted by:

- **Jaskaran Singh** (Roll No. 235040)
- **Japjit Kaur** (Roll No. 235038)
- **Hardev Singh** (Roll No. 235035)
- **Kawalpreet Kaur** (Roll No. 235043)

in partial fulfillment of the requirements for the award of the degree of **Bachelor of Technology in Computer Science & Engineering** at **Shaheed Bhagat Singh State University, Ferozepur**, is an authentic record of the research, diagnostic validation, architectural simplification, and system integration work carried out during Phase 2 (Phases 31 through 51) under my supervision.

The results, diagnostic audits, and performance metrics embodied in this report have been verified against active execution artifacts and have not been submitted to any other University or Institute for the award of any degree or diploma.

\vspace{1.5cm}

------------------------------------------  
**Asst. Prof. Pawan Luthra**  
Project Guide & Supervisor  
Department of Computer Science & Engineering  
Shaheed Bhagat Singh State University, Ferozepur  

\vspace{1.5cm}

------------------------------------------  
**Head of Department**  
Department of Computer Science & Engineering  
Shaheed Bhagat Singh State University, Ferozepur  

---

\newpage

## CANDIDATE DECLARATION

We hereby declare that the work presented in this Progress Report — II, entitled **"DeepShield AI: Design and Development of an Automated Deepfake Detection and Media Verification Platform"**, is an authentic record of our own research, diagnostic investigation, and engineering development conducted during Phase 2 of the major project curriculum under the supervision of **Asst. Prof. Pawan Luthra**, Department of Computer Science & Engineering, Shaheed Bhagat Singh State University, Ferozepur.

We further declare that:
1. The empirical findings, performance benchmarks, and diagnostic failure disclosures presented herein represent genuine experimental results obtained from held-out, actor-disjoint datasets.
2. Where previous performance claims from Phase 1 were found to be non-generalizable under out-of-distribution evaluation, they have been formally disclosed and corrected in this report in accordance with academic and scientific ethics.
3. This report has not been submitted concurrently for any other degree, diploma, or qualification at any educational institution.

\vspace{1.5cm}

| Signature | Student Name | University Roll No. | Date |
| :--- | :--- | :---: | :---: |
| ____________________ | **Jaskaran Singh** | 235040 | 04-Oct-2026 |
| ____________________ | **Japjit Kaur** | 235038 | 04-Oct-2026 |
| ____________________ | **Hardev Singh** | 235035 | 04-Oct-2026 |
| ____________________ | **Kawalpreet Kaur** | 235043 | 04-Oct-2026 |

---

\newpage

## ACKNOWLEDGEMENT

We express our profound gratitude and indebtedness to our revered project supervisor, **Asst. Prof. Pawan Luthra**, Department of Computer Science & Engineering, Shaheed Bhagat Singh State University, Ferozepur, for his invaluable guidance, constructive criticism, and relentless encouragement throughout Phase 2 of this project. His insistence on scientific rigor, transparent error analysis, and adherence to peer-review standards inspired our team to conduct the unvarnished diagnostic audit that defined this phase.

We extend our sincere thanks to the **Head of the Department**, Department of Computer Science & Engineering, and the esteemed members of the **Major Project Evaluation Committee** for providing the infrastructural facilities, computational resources, and academic framework necessary to execute this work.

We also thank our faculty mentors and departmental technical staff for their continuous administrative and technical support. Finally, we express our heartfelt appreciation to our parents, families, and peers whose moral support and patience sustained our efforts throughout this demanding engineering endeavor.

---

\newpage

## ABSTRACT

Progress Report I documented the initial exploratory baseline (Phase 1, ~45% project completion), featuring an expansive multimodal architecture consisting of seven disparate convolutional and vision-transformer models orchestrated by a stacked meta-classifier and a Mahalanobis Out-of-Distribution (OOD) distance gate. While early intra-dataset evaluations yielded optimistic metrics on training-adjacent data, rigorous validation under unconstrained operating conditions revealed severe vulnerabilities.

This report documents **Phase 2 (Phases 31 through 51)**, representing the critical "diagnostic discovery, recalibration, and productionization" epoch of the DeepShield AI platform. In Phase 41, an independent, actor-disjoint diagnostic benchmark ($N=500$) spanning five diverse operational domains revealed that the Phase 1 multi-model ensemble had functionally collapsed: overall system accuracy measured just **25.00%** ($\text{ROC-AUC} = 0.6340$), with $84.3\%$ of failures resulting from an `INDETERMINATE` fallback state caused by high inter-detector variance and negative transfer from degraded auxiliary CNN models.

In response, the engineering team executed a radical architectural simplification in Phases 42–45:
1. **Model Pruning:** Decommissioned the stacked meta-classifier, Mahalanobis OOD gate, and auxiliary CNNs (XceptionNet, EfficientNet-B4, Wavelet-CLIP), which were empirically proven to operate below random chance ($\text{AUC} < 0.50$).
2. **Calibrated Two-Model Fusion:** Deployed a lean, zero-training voting ensemble combining **UniversalFakeDetect (UniVFD)** and **GenD** (both leveraging frozen CLIP ViT-L/14 backbones) evaluated against an actor-disjoint calibrated threshold ($\tau = 0.1776$).
3. **Defensive Suppression Gates:** Introduced deterministic geometric and compression gates to suppress GenD when face confidence drops below 0.85, face area ratio falls below $10\%$, or JPEG quality degrades to $Q < 80$.
4. **Dense Localization Override:** Integrated dense pixel tampering evidence from TruFor ($>70\%$ localized manipulation coverage) to override global classifiers on localized facial splices without introducing false alarms on authentic media.

This simplified architecture tripled overall classification accuracy to **82.00%** on an actor-disjoint held-out test set ($N=300$, $95\%\text{ CI: }[77.67\%, 86.01\%]$), achieved an **ROC-AUC of 0.8596** ($95\%\text{ CI: }[0.8163, 0.9019]$), and reduced real-world camera false positive rates from $26.0\%$ to **10.00%**. Concurrently, the video analysis pipeline was stabilized against socket transport timeouts (Phase 48C), enriched with multi-frame spatial localization plumbing (Phase 50), and the web platform underwent a complete visual overhaul: rebranding from *Forensic Vision* to **DeepShield AI** with a high-contrast, WCAG AA-compliant light design system (Phases 49 and 51).

With overall major project completion at approximately **85%**, DeepShield AI v2.2.0 (`v2.2.0-triage-ready`) stands certified as an explainable, defensible media triage platform designed for content moderation, media screening, and preliminary forensic prioritization.

\vspace{0.8cm}

```
+----------------------------------------------------------------------------------------------------+
| KEYWORDS:                                                                                          |
| Deepfake Detection, Ensemble Learning, CLIP ViT-L/14, UniversalFakeDetect (UniVFD), GenD, TruFor,  |
| Grad-CAM, Spatial Localization, Threshold Calibration, Cross-Dataset Evaluation, Forensic Triage   |
+----------------------------------------------------------------------------------------------------+
```

---

\newpage

## LIST OF ABBREVIATIONS

| Abbreviation | Full Expansion |
| :--- | :--- |
| **AI** | Artificial Intelligence |
| **API** | Application Programming Interface |
| **AUC** | Area Under the Curve (specifically ROC-AUC) |
| **CI** | Confidence Interval |
| **CLIP** | Contrastive Language-Image Pre-training |
| **CNN** | Convolutional Neural Network |
| **CRF** | Constant Rate Factor (H.264 Video Compression Parameter) |
| **DeCLIP** | Dense Bounding Box Localization Integration with Spatial IoU |
| **DF40** | Modern Deepfake & Diffusion Benchmark Dataset (40 Generative Methods) |
| **ECE** | Expected Calibration Error |
| **ELA** | Error Level Analysis |
| **EXIF** | Exchangeable Image File Format |
| **FF++** | FaceForensics++ Benchmark Dataset |
| **FPR** | False Positive Rate |
| **FPS** | Frames Per Second |
| **GAN** | Generative Adversarial Network |
| **GenD** | Parameter-Efficient Generalizable Deepfake Detector |
| **Grad-CAM** | Gradient-Weighted Class Activation Mapping |
| **GPU** | Graphics Processing Unit |
| **JSONL** | JSON Lines Structured Log Format |
| **LoRA** | Low-Rank Adaptation |
| **ML** | Machine Learning |
| **OOD** | Out-of-Distribution |
| **PSI / PSAI**| Population Stability Index / Population Stability Analysis Index |
| **Q** | JPEG Quality Quantization Factor ($1 \le Q \le 100$) |
| **ROC** | Receiver Operating Characteristic |
| **SCRFD** | Sample and Computation Redistribution for Efficient Face Detection |
| **SHAP** | SHapley Additive exPlanations |
| **SPA** | Single Page Application |
| **TruFor** | Transform-based Universal Forensic Image Manipulation Localization |
| **UI / UX** | User Interface / User Experience |
| **UniVFD** | Universal Fake Detector (Linear Probe on Frozen CLIP) |
| **ViT** | Vision Transformer |
| **VRAM** | Video Random Access Memory |
| **WCAG** | Web Content Accessibility Guidelines |
| **YOLO** | You Only Look Once (Object Detection Framework) |

---

\newpage

## TABLE OF CONTENTS

- [Front Matter](#front-matter)
  - [Certificate](#certificate)
  - [Candidate Declaration](#candidate-declaration)
  - [Acknowledgement](#acknowledgement)
  - [Abstract](#abstract)
  - [List of Abbreviations](#list-of-abbreviations)
  - [Executive Summary Box](#executive-summary-box)
- [Chapter 1 — Introduction and Phase 2 Context](#chapter-1--introduction-and-phase-2-context)
  - [1.1 Recap of Phase 1 Deliverables](#11-recap-of-phase-1-deliverables)
  - [1.2 Phase 2 Objectives](#12-phase-2-objectives)
  - [1.3 The Diagnostic Evaluation Rationale](#13-the-diagnostic-evaluation-rationale)
- [Chapter 2 — The Diagnostic Discovery (Phase 41)](#chapter-2--the-diagnostic-discovery-phase-41)
  - [2.1 Diagnostic Design & Multi-Domain Benchmark](#21-diagnostic-design--multi-domain-benchmark)
  - [2.2 Diagnostic Findings: Empirical Failure of the Multi-Model Ensemble](#22-diagnostic-findings-empirical-failure-of-the-multi-model-ensemble)
  - [2.3 Scientific Value of the Diagnostic](#23-scientific-value-of-the-diagnostic)
- [Chapter 3 — Architectural Simplification (Phases 42–45)](#chapter-3--architectural-simplification-phases-4245)
  - [3.1 The Principle of Minimal Fusion](#31-the-principle-of-minimal-fusion)
  - [3.2 Phase 42 — Deletion and Reconstruction](#32-phase-42--deletion-and-reconstruction)
  - [3.3 Phase 43 — Targeted Failure Mode Fixes](#33-phase-43--targeted-failure-mode-fixes)
  - [3.4 Phase 44 — Failed Experiment & Scientific Rigor](#34-phase-44--failed-experiment--scientific-rigor)
  - [3.5 Phase 45 — v2.2.0 Ship & Option A Deployment](#35-phase-45--v220-ship--option-a-deployment)
- [Chapter 4 — Video Pipeline Enhancement](#chapter-4--video-pipeline-enhancement)
  - [4.1 Video Inference Timeout Diagnostics (Phase 48C)](#41-video-inference-timeout-diagnostics-phase-48c)
  - [4.2 Video Localization Data Plumbing (Phase 50)](#42-video-localization-data-plumbing-phase-50)
  - [4.3 Video Temporal Analysis & Consistency](#43-video-temporal-analysis--consistency)
- [Chapter 5 — Frontend Rebranding and Theme Refresh (Phases 49–51)](#chapter-5--frontend-rebranding-and-theme-refresh-phases-4951)
  - [5.1 Rebrand: Forensic Vision to DeepShield AI](#51-rebrand-forensic-vision-to-deepshield-ai)
  - [5.2 Light Theme Migration & CSS Design Token Architecture](#52-light-theme-migration--css-design-token-architecture)
  - [5.3 WCAG AA Contrast Compliance & Automated Regression Testing](#53-wcag-aa-contrast-compliance--automated-regression-testing)
- [Chapter 6 — Current Architecture (v2.2.0)](#chapter-6--current-architecture-v220)
  - [6.1 System Architecture Diagram](#61-system-architecture-diagram)
  - [6.2 Complete Model Stack](#62-complete-model-stack)
  - [6.3 Fusion Logic & Mathematical Formulations](#63-fusion-logic--mathematical-formulations)
  - [6.4 Deployment & Infrastructure Stack](#64-deployment--infrastructure-stack)
  - [6.5 Inference Performance & Latency Profile](#65-inference-performance--latency-profile)
- [Chapter 7 — Empirical Validation (Phase 41/45/50 Manifests)](#chapter-7--empirical-validation-phase-414550-manifests)
  - [7.1 Held-Out Test Results (v2.2.0 Baseline)](#71-held-out-test-results-v220-baseline)
  - [7.2 Per-Domain Performance Breakdown](#72-per-domain-performance-breakdown)
  - [7.3 Ablation Studies & Phase Progression](#73-ablation-studies--phase-progression)
  - [7.4 Video Pipeline Empirical Validation](#74-video-pipeline-empirical-validation)
- [Chapter 8 — Digital Forensic Suite](#chapter-8--digital-forensic-suite)
  - [8.1 Cryptographic Integrity (SHA-256 Hashing)](#81-cryptographic-integrity-sha-256-hashing)
  - [8.2 Metadata Auditing & Error Level Analysis (ELA)](#82-metadata-auditing--error-level-analysis-ela)
  - [8.3 PDF Verification Certificate Generation](#83-pdf-verification-certificate-generation)
  - [8.4 Audit Logging & Telemetry Infrastructure (Phase 25)](#84-audit-logging--telemetry-infrastructure-phase-25)
- [Chapter 9 — Known Limitations and Honest Disclosure](#chapter-9--known-limitations-and-honest-disclosure)
  - [9.1 Cross-Domain Compression Degradation](#91-cross-domain-compression-degradation)
  - [9.2 Video Processing Latency Envelope](#92-video-processing-latency-envelope)
  - [9.3 Tight Face Crop Fragility](#93-tight-face-crop-fragility)
  - [9.4 Out-of-Scope Detectors & Modalities](#94-out-of-scope-detectors--modalities)
  - [9.5 Formal Intended Use Statement](#95-formal-intended-use-statement)
- [Chapter 10 — Implementation Status and Progress](#chapter-10--implementation-status-and-progress)
  - [10.1 Module-Wise Status Table](#101-module-wise-status-table)
  - [10.2 Overall Completion Estimation](#102-overall-completion-estimation)
- [Chapter 11 — Challenges and Mitigation Strategies](#chapter-11--challenges-and-mitigation-strategies)
  - [11.1 Overfitting to Single-Dataset Distributions](#111-overfitting-to-single-dataset-distributions)
  - [11.2 Transport-Layer Execution Timeouts](#112-transport-layer-execution-timeouts)
  - [11.3 Data Plumbing & Schema Synchronization](#113-data-plumbing--schema-synchronization)
  - [11.4 Updated Risk Register Table](#114-updated-risk-register-table)
- [Chapter 12 — Current Results & Performance Evolution](#chapter-12--current-results--performance-evolution)
  - [12.1 Headline Metrics (v2.2.0)](#121-headline-metrics-v220)
  - [12.2 Comparative Evolution Across Phases](#122-comparative-evolution-across-phases)
  - [12.3 Granular Pipeline Latency Profile](#123-granular-pipeline-latency-profile)
- [Chapter 13 — Summary of Work Completed in Phase 2](#chapter-13--summary-of-work-completed-in-phase-2)
- [Chapter 14 — Remaining Work and Phase 3 Plan](#chapter-14--remaining-work-and-phase-3-plan)
  - [14.1 Phase 3 Development Roadmap](#141-phase-3-development-roadmap)
  - [14.2 Gantt-Style Schedule](#142-gantt-style-schedule)
  - [14.3 Target Metrics for Final Release](#143-target-metrics-for-final-release)
- [Chapter 15 — Conclusion](#chapter-15--conclusion)
  - [15.1 Summary of Phase 2 Achievements](#151-summary-of-phase-2-achievements)
  - [15.2 Scientific and Engineering Contributions](#152-scientific-and-engineering-contributions)
  - [15.3 Forward Outlook](#153-forward-outlook)
- [References](#references)
- [Appendices](#appendices)
  - [Appendix A: Chronological Phase Index (Phases 31–51)](#appendix-a-chronological-phase-index-phases-3151)
  - [Appendix B: Metric Provenance & Verification Index](#appendix-b-metric-provenance--verification-index)
  - [Appendix C: Retracted Claims Register](#appendix-c-retracted-claims-register)
  - [Appendix D: Git Commit Audit Trail](#appendix-d-git-commit-audit-trail)

---

\newpage

```
+====================================================================================================+
|                                      EXECUTIVE SUMMARY BOX                                         |
+====================================================================================================+
| Current Version:        DeepShield AI v2.2.0 (Tag: `v2.2.0-triage-ready`)                          |
| System Classification:  Explainable Automated Media Triage and Forensic Screening Platform         |
| Overall Completion:     85% (Phase 2 Deliverables Complete; Productionization Stabilized)           |
| Primary Breakthrough:   Tripled Overall Accuracy (25.0% -> 82.00%) via Radical Ensemble Pruning     |
+----------------------------------------------------------------------------------------------------+
| KEY VERIFIED BENCHMARKS (Held-Out Actor-Disjoint Split, N=300):                                    |
|   * Classification Accuracy:      82.00% (246/300, 95% CI: [77.67%, 86.01%])                       |
|   * Area Under ROC (ROC-AUC):     0.8596 (95% CI: [0.8163, 0.9019])                                |
|   * Real-World Camera Photo FPR:  10.00% (3/30 False Alarms)                                       |
|   * Modern AI Synthesis (DF40):   91.67% (55/60 Detected)                                          |
|   * Compressed Video (FF++ C23):  76.00% (114/150 Detected)                                        |
|   * Null-Control Permutation AUC: 0.5011 (Ideal 0.50 Baseline; Proves Zero Data Leakage)           |
+----------------------------------------------------------------------------------------------------+
| CORE ARCHITECTURAL PARADIGM:                                                                       |
|   * Voting Core:          2-Model Mean Average (UniversalFakeDetect + GenD on CLIP ViT-L/14)       |
|   * Decision Boundary:    Calibrated Threshold tau = 0.1776 (Actor-Disjoint Calibration Split)     |
|   * Defensive Gates:      GenD Suppressed if Face Conf < 0.85, Area < 10%, or JPEG Q < 80          |
|   * Spatial Override:     TruFor Manipulation Coverage > 0.70 -> Forces LIKELY_MANIPULATED         |
|   * Frontend Stack:       React 18 + Vite + WCAG AA 100% Compliant Light Design System             |
+====================================================================================================+
```

---

\newpage

# CHAPTER 1 — INTRODUCTION AND PHASE 2 CONTEXT

## 1.1 Recap of Phase 1 Deliverables
The exponential proliferation of generative artificial intelligence, diffusion-based image synthesis engines (e.g., Stable Diffusion, Midjourney, Flux), and facial reenactment models has rendered digital media authentication a critical societal imperative. In Phase 1 of this major project (documented in Progress Report I, representing ~45% completion), the project team established the initial conceptual and infrastructural framework for **DeepShield AI** (then operating under the working title *Forensic Vision*).

Phase 1 delivered:
1. **Static Image Pipeline Prototypes:** An initial detection stack centered on a custom fine-tuned EfficientNet-B0 backbone, combined with baseline Discrete Cosine Transform (DCT) frequency analysis and classical Error Level Analysis (ELA).
2. **Video Architecture Explorations:** A preliminary temporal sampling framework designed to extract uniform frames and compute basic inter-frame variance.
3. **Web Platform & API Scaffold:** An asynchronous web architecture built with FastAPI on the backend and a prototype React Single Page Application (SPA) on the frontend.
4. **Digital Forensics Suite:** Basic SHA-256 cryptographic hashing, EXIF metadata extraction, and ReportLab PDF certificate generation.

Phase 1 established that automated deepfake detection required multi-modal forensic inspection, combining whole-frame semantic feature analysis with spatial tampering localization. However, Phase 1 was characterized by an exploratory, "single-model and patch accumulation" approach that evaluated models primarily on training-adjacent datasets.

## 1.2 Phase 2 Objectives
Phase 2 (Phases 31 through 51) was conceived as the **Recalibration and Productionization Phase**. The primary objectives defined for Phase 2 were:
- **Objective 1 (Comprehensive Real-World Validation):** Conduct unconstrained evaluations of the detection pipeline against out-of-distribution, cross-generator, and heavily compressed media.
- **Objective 2 (Diagnostic Integrity Audit):** Independently measure individual detector performance without heuristic masking or dataset overlap.
- **Objective 3 (Architectural Pruning & Fusion Recalibration):** Dismantle failing ensemble components and construct a mathematically defensible, low-entropy decision engine.
- **Objective 4 (Full-Stack Video & Localization Synchronization):** Resolve transport timeouts in the video processing service and ensure dense pixel-level and object-level manipulation findings populate reliably in the user interface.
- **Objective 5 (Enterprise Rebranding & Accessibility Compliance):** Rebrand the platform to **DeepShield AI** and execute a complete migration to a high-contrast, WCAG AA-compliant light design system.

## 1.3 The Diagnostic Evaluation Rationale
In real-world deployment scenarios, digital verification engines encounter media originating from thousands of uncalibrated camera sensors, generative platforms, and social media compression pipelines. Laboratory benchmarks frequently exhibit high performance due to subtle domain biases, background artifacts, and shared actor identities across training and testing splits.

Recognizing that deployment readiness cannot be validated on training-adjacent data, the project team mandated a controlled, frozen **Diagnostic Benchmark ($N=500$)** in Phase 41 across five operational domains. Rather than optimizing for cosmetically high benchmark scores, the team embraced strict scientific scrutiny to evaluate the system's true operational capabilities.

---

\newpage

# CHAPTER 2 — THE DIAGNOSTIC DISCOVERY (PHASE 41)

## 2.1 Diagnostic Design & Multi-Domain Benchmark
To evaluate the true generalizability of the Phase 1 multi-model stack, Phase 41 established a strict code-freeze audit. An independent benchmark manifest of $N=500$ balanced samples was assembled, stratified across five operational domains:

1. **FaceForensics++ (FF++) C23 Held-Out ($N=250$):** High-quality H.264 compressed video frames across five distinct manipulation algorithms (Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter) and pristine camera originals, partitioned strictly by actor identity to prevent identity leakage.
2. **DF40 Modern Generative AI ($N=60$ held-out, $N=325$ stratified):** High-resolution synthesis from modern diffusion and autoregressive generators (Midjourney v5/v6, Stable Diffusion XL, DALL-E 3, InstantID).
3. **StyleGAN Out-of-Distribution ($N=30$ held-out, $N=275$ stratified):** Full-frame generative facial synthesis from StyleGAN2-ADA and StyleGAN3.
4. **Real-World Photos ($N=50$ total, $N=30$ held-out):** Unconstrained mobile uploads, casual webcam snapshots, and natural unmanipulated photography (COCO and custom webcam acquisitions).
5. **Social Media Compressed ($N=50$ total, $N=30$ held-out):** Authentic and synthetic images subjected to aggressive lossy compression ($Q \in [22, 38]$) and chroma subsampling ($4:2:0$).

All evaluations were conducted with pre-registered acceptance criteria, computing Accuracy, Area Under the ROC Curve (ROC-AUC) with $95\%$ bootstrap confidence intervals ($B=2,000$), False Positive Rate (FPR), and Null-Control Permutation AUC ($500$ label permutations).

## 2.2 Diagnostic Findings: Empirical Failure of the Multi-Model Ensemble
When the Phase 30–40 multi-model ensemble (7 models + stacked meta-classifier + Mahalanobis OOD gate + 7 heuristic override rules) was executed across the frozen $N=500$ diagnostic manifest, the pipeline suffered a catastrophic performance collapse.

```
+====================================================================================================+
|                TABLE 2.1: PHASE 41 DIAGNOSTIC BENCHMARK — CLAIMED VS. MEASURED                    |
+============================+===========================+========================+==================+
| Operational Metric         | Phase 1/30 Baseline Claim | Phase 41 Measured      | Discrepancy      |
+============================+===========================+========================+==================+
| Overall Classification Acc | >= 85.00% (Claimed 94.2%) | 25.00% (125/500)       | -69.26% (FAILS)  |
| Overall System ROC-AUC     | >= 0.8800 (Claimed 0.986) | 0.6340 [0.595, 0.672]  | -0.3526 (FAILS)  |
| FaceForensics++ C23 AUC    | 0.8981                    | 0.5483 [0.488, 0.605]  | -0.3498 (FAILS)  |
| DF40 Modern Generative AUC | 0.8365                    | 0.7289 [0.665, 0.790]  | -0.1076 (FAILS)  |
| Real-World Photo FPR       | "0.0%" (Claimed <6.0%)    | 26.00% (13/50)         | +20.00% (BREACH) |
| Social Media Compressed AUC| Expected >= 0.8000        | 0.3592 [0.261, 0.462]  | Inverted Signal  |
| Total Classification Errors| Minimal (<10%)            | 375 / 500 (75.0%)      | Catastrophic     |
+============================+===========================+========================+==================+
```

### Granular Failure Analysis & Root Cause Diagnosis
An exhaustive autopsy of the 375 classification errors revealed four distinct systemic failure mechanisms:

```
Failure Breakdown by Predicted Verdict (Phase 41):
  * INDETERMINATE Default Collapse:     316 failures (84.27%)
  * UNKNOWN_SYNTHESIS Misclassifications: 58 failures (15.47%)
  * Explicit False Classifications:       1 failure   (0.26%)
```

1. **Destructive Meta-Classification:** Standalone model evaluation revealed that UniversalFakeDetect (UniVFD) was a highly capable detector, achieving an individual ROC-AUC of **0.8005** across the full dataset. However, when UniVFD's logit was passed into the stacked meta-classifier (logistic regression over 7 model outputs), the classifier assigned positive weights to failing auxiliary models, destroying UniVFD's predictive capacity and pulling the combined ROC-AUC down to **0.6269**.
2. **Negative Transfer from Dead-Weight CNNs:**
   - **XceptionNet:** Measured an overall ROC-AUC of **0.4089** (substantially worse than a random 0.50 coin flip, introducing negative transfer).
   - **EfficientNet-B4:** Measured an overall ROC-AUC of **0.4223** (worse than random chance).
   - **TruFor (Whole-Image Score):** Measured **0.5395 AUC** (pure stochastic noise when treated as a global classifier).
   - **Wavelet-CLIP:** Measured **0.5801 AUC** (statistically indistinguishable from chance).
3. **The Heuristic "Fusion Paralysis" Collapse:** In an attempt to prevent false positives, previous development phases had layered seven cascading heuristic override rules (Rules A through G). Whenever detectors produced conflicting logits (which occurred on almost all samples due to the four failing base models), the rules forced the decision engine into an `INDETERMINATE` fallback state. In real-world operation, **84.3% of all system errors resulted from the engine refusing to render a decision**.
4. **Mahalanobis OOD Gate Pathology:** The CLIP Mahalanobis Out-of-Distribution distance gate fired on 105 samples. In **58 of those 105 instances (55.2% error rate)**, the gate fired incorrectly, falsely flagging authentic unconstrained webcam uploads as `UNKNOWN_SYNTHESIS` and spiking the Real-World FPR to 26.0%.

## 2.3 Scientific Value of the Diagnostic
The Phase 41 diagnostic audit exemplifies rigorous, peer-review-grade machine learning engineering. By refusing to mask poor performance behind soft thresholds or overlapping evaluation sets, the project team exposed the reality of the multi-model architecture: **increasing model count had introduced severe entropy rather than predictive resilience**.

The diagnostic proved that the high metrics reported in Phase 1 were artifacts of training-adjacent data evaluation. Transparently documenting this failure provided the empirical baseline required to engineer a truly generalizable, production-ready system.

---

\newpage

# CHAPTER 3 — ARCHITECTURAL SIMPLIFICATION (PHASES 42–45)

## 3.1 The Principle of Minimal Fusion
The primary insight derived from Phase 41 was that **architectural complexity had become the single greatest source of system failure**. In forensic machine learning, an ensemble is only as robust as the independence and calibration of its constituent components. Combining uncalibrated, deteriorating models with complex stacking algorithms creates compounding failure vectors.

The project team adopted the **Principle of Minimal Fusion**: retain only models with empirically proven zero-shot generalizability, eliminate opaque meta-learners, enforce deterministic decision boundaries, and use targeted suppression gates to neutralize known failure topologies.

```
                              [ INPUT MEDIA ]
                                     │
                     ┌───────────────┴───────────────┐
                     ▼                               ▼
          [ Whole-Frame Global ]            [ Spatial & Geometric ]
          * UniVFD (CLIP ViT-L)             * YOLO26 Subject Detection
          * GenD   (CLIP ViT-L)             * InsightFace Landmark Alignment
                     │                      * TruFor Dense Pixel Heatmap
                     ▼                               │
          [ Suppression Gates ]                      │
          * Conf < 0.85 / Area < 10%                 ▼
          * JPEG Quality Q < 80             [ Spatial Mask Overlap ]
          (Suppress GenD Vote)              (DeCLIP Manipulation Coverage)
                     │                               │
                     ▼                               │
          [ Linear Mean Fusion ]                     ▼
          Score = (UniVFD + GenD) / 2       [ Localization Override ]
                     │                      Is Max Coverage > 70%?
                     ▼                        ├── YES ──> LIKELY_MANIPULATED (High Conf)
          [ Threshold tau = 0.1776 ]          └── NO  ──> Proceed with Linear Score
                     │                                         │
                     └───────────────────────┬─────────────────┘
                                             ▼
                                 [ VERDICT & AUDIT TRAIL ]
```

## 3.2 Phase 42 — Deletion and Reconstruction
Phase 42 executed a complete purge of the failing ensemble architecture:
- **Decommissioned:** `MetaFusionClassifier`, the Mahalanobis OOD distance gate, heuristic rules A–G, and all voting weights for XceptionNet, EfficientNet-B4, and Wavelet-CLIP.
- **Relegated:** TruFor was stripped of global voting authority and assigned strictly as a dense localization visualizer.
- **Constructed:** A transparent two-model linear fusion core:
  $$\text{Fused Score} = \frac{\text{Score}_{\text{UniVFD}} + \text{Score}_{\text{GenD}}}{2}$$
- **Actor-Disjoint Calibration:** The $N=500$ benchmark was split into an **Actor-Disjoint Calibration Partition ($N=200$)** and a **Held-Out Test Partition ($N=300$)** with zero actor overlap. A decision threshold $\tau^* = 0.1776$ was calibrated to maximize $F_1$ while constraining calibration $\text{FPR} \le 0.10$.

**Phase 42 Benchmark Result ($N=300$ Held-Out):**
- Classification accuracy increased from **25.00% to 71.67%** (+46.67% absolute improvement).
- ROC-AUC increased from **0.6340 to 0.8353**.
- Real-world photo FPR measured 33.33% (identifying remaining uncentered face failure modes).

## 3.3 Phase 43 — Targeted Failure Mode Fixes
While Phase 42 established a viable baseline, two specific failure modes were identified during forensic analysis:
1. **GenD Uncentered Face Logit Spikes:** GenD (a parameter-efficient probe tuned on aligned facial crops) produced extreme logit spikes ($1.0000$) when processing casual selfies, angled faces, or complex backgrounds where the face detector confidence was low ($<0.85$) or face area was minimal ($<10\%$).
2. **High-Frequency Compression Fragility:** Aggressive JPEG quantization ($Q < 80$) destroyed the microscopic spatial boundaries utilized by GenD, reducing its compressed image accuracy to 56.67%, whereas UniVFD remained discriminative ($\text{AUC} = 0.7688$).

Phase 43 deployed two zero-training **Defensive Suppression Gates**:
- **Gate 1 (Face Geometry & Confidence Gate):** If $\text{Confidence}_{\text{Face}} < 0.85$ or $\text{AreaRatio}_{\text{Face}} < 0.10$ or $\text{FaceDetected} = \text{False}$, suppress GenD's voting weight and evaluate using UniVFD exclusively:
  $$\text{Fused Score} = \begin{cases} \frac{\text{Score}_{\text{UniVFD}} + \text{Score}_{\text{GenD}}}{2}, & \text{if } \text{GenD Active} \\ \text{Score}_{\text{UniVFD}}, & \text{if } \text{GenD Suppressed} \end{cases}$$
- **Gate 2 (Heavy Compression Gate):** If estimated JPEG quality $Q < 80$ or compression tier is `HEAVY`, suppress GenD's voting weight.

**Phase 43 Benchmark Result ($N=300$ Held-Out):**
- Overall accuracy surged from **71.67% to 82.00%** (+10.33%).
- ROC-AUC improved to **0.8596**.
- Real-world photo FPR dropped from **33.33% to 10.00%** (3/30 false alarms).
- Compressed media accuracy rose from **56.67% to 76.67%**.

## 3.4 Phase 44 — Failed Experiment & Scientific Rigor
In Phase 44, the engineering team tested whether relaxing GenD suppression thresholds (lowering face confidence from $0.85$ to $0.70$ and area ratio from $0.10$ to $0.05$) would allow GenD to catch tightly cropped synthetic faces without generating false alarms.

**Empirical Result:** Relaxing the thresholds re-triggered GenD logit spikes on casual camera uploads (`UPLOAD_015`, `UPLOAD_017`, `UPLOAD_023`), causing the Real-World FPR to spike to **16.67%**, which breached the pre-registered safety threshold ($\le 12.0\%$).

**Scientific Action:** In strict adherence to pre-registered acceptance criteria, **Phase 44 was halted immediately and rolled back**. The experimental branch was rejected, and the protective Phase 43 suppression thresholds were permanently retained. Concurrently, Phase 44 validated that the **Dense Localization Override** operated with $100\%$ precision on localized synthetic splices without generating a single false positive across authentic media.

## 3.5 Phase 45 — v2.2.0 Ship & Option A Deployment
Phase 45 codified the optimal, verified configuration ("Option A"):
1. Calibrated two-model linear fusion (UniVFD + GenD, $\tau = 0.1776$).
2. Protective Phase 43 suppression gates (Face confidence $<0.85$, area $<10\%$, JPEG $Q < 80$).
3. Dense localization override: if maximum tracked object manipulation coverage $\max(\text{Coverage}) > 0.70$, force verdict to `LIKELY_MANIPULATED` with `HIGH` confidence.

All pre-registered acceptance criteria were satisfied across both the $N=300$ held-out split and the full $N=500$ benchmark. The platform was tagged and shipped as **`v2.2.0-triage-ready`**.

---

\newpage

# CHAPTER 4 — VIDEO PIPELINE ENHANCEMENT

## 4.1 Video Inference Timeout Diagnostics (Phase 48C)
During end-to-end testing on large media files (>40MB, 45-second duration), client connections repeatedly failed with connection drops or internal gateway timeouts. A rigorous diagnostic investigation identified two compounding transport-layer flaws:
1. **Uvicorn Keep-Alive Expiration:** The default Uvicorn HTTP server configuration enforced a 5-second socket keep-alive timeout (`--timeout-keep-alive 5`). When the GPU/CPU inference pipeline blocked the thread during dense TruFor and InsightFace processing, the transport layer abruptly severed the client connection.
2. **Synchronous Event Loop Blocking:** Video decoding and deep feature extraction were executing synchronously within FastAPI's main `asyncio` event loop, starving incoming HTTP health probes and socket maintenance routines.

```
+====================================================================================================+
|                   TABLE 4.1: PHASE 48C VIDEO TRANSPORT REMEDIATION ARCHITECTURE                    |
+============================+===========================+========================+==================+
| Parameter / Subsystem      | Pre-Phase 48C Setting     | Phase 48C Remediated   | Operational Gain |
+============================+===========================+========================+==================+
| Uvicorn Keep-Alive Timeout | 5 seconds (Default)       | 600 seconds (10 min)   | Zero dropouts    |
| Graceful Shutdown Window   | None                      | 60 seconds             | Clean drain      |
| Application Service Timeout| 180 seconds               | 900 seconds (15 min)   | Large video pass |
| Execution Scheduling       | Synchronous Event Loop    | `asyncio.to_thread()`  | Non-blocking     |
| Liveness Health Probe      | Synchronous `/health`     | Dedicated `/api/health/live` | Non-blocking |
+============================+===========================+========================+==================+
```

By offloading heavy PyTorch inference to background worker execution threads and configuring robust transport timeouts, video analysis of 1080p clips up to 60 seconds achieved 100% transport reliability.

## 4.2 Video Localization Data Plumbing (Phase 50)
In Phase 50, end-to-end validation of the deepfake video benchmark `000_003.mp4` exposed an internal data plumbing inconsistency: while the top-level verdict correctly rendered `LIKELY_MANIPULATED` with a temporal anomaly score of $0.999$, the UI dashboard rendered contradictory evidence cards:
- **Section 4.5 (Object-Level Findings):** Displayed "0 Objects Evaluated" despite 17 detected faces.
- **Section 6 (Pixel Tampering Localization):** Displayed "0 REGIONS DETECTED" alongside a TruFor peak of $99.9\%$.

```
Data Plumbing Remediations (Phase 50):
1. Schema Extension: Integrated `manipulated_objects: List[ManipulatedObjectItem]` into `FinalAssessmentReport` and `TemporalForensicResult` in `backend/app/schemas/analysis.py`.
2. Spatial-Temporal Aggregation: Implemented `_compute_bbox_manipulation_coverage` in `backend/app/analyzers/video_analyzer.py`, tracking the maximum manipulation coverage across all sampled frames for each unique tracked subject.
3. Defensive Peak Extraction Fallback: Modified `backend/app/analyzers/local_forensic_analyzer.py` to guarantee that whenever peak localized tampering exceeds 50% ($>0.50$), a bounding box region is extracted even if small components were pruned by morphological opening.
```

Following the fix, re-evaluation of `000_003.mp4` confirmed that Section 4.5 correctly populated **4 tracked objects** (Face #1 with $100.0\%$ manipulation coverage, flagged as `LIKELY MANIPULATED`), and Section 6 rendered **10 high-evidence suspicious tampering regions** matching the peak $99.9\%$ anomaly score.

## 4.3 Video Temporal Analysis & Consistency
The production video pipeline operates via a multi-stage temporal sampling and tracking architecture:
1. **Frame Ingestion & Subsampling:** Videos are decoded via OpenCV; frames are sampled uniformly at $1\text{ fps}$ (capped at 20 frames for standard evaluation, or 8 frames when `VIDEO_FAST_MODE=true` is enabled).
2. **Temporal Consistency Tracking:** For each frame $t$, spatial bounding boxes $B_i^t$ and facial landmarks are extracted via YOLO26n and InsightFace SCRFD. Tracks are associated across time using IoU matching.
3. **Multi-Frame Manipulation Integration:** For each tracked identity $k$, the temporal manipulation coverage is aggregated over sampled frames $T$:
   $$\text{Coverage}_{\text{Subject}_k} = \max_{t \in T} \left( \frac{\sum_{(x,y) \in B_k^t} M_{\text{TruFor}}^t(x,y)}{\text{Area}(B_k^t)} \right)$$
4. **Temporal Anomaly Aggregation:** Frame-level global predictions are combined with temporal variance metrics to detect localized frame-swapping and boundary flicker.

---

\newpage

# CHAPTER 5 — FRONTEND REBRANDING AND THEME REFRESH (PHASES 49–51)

## 5.1 Rebrand: Forensic Vision to DeepShield AI
In Phase 49, the platform was formally rebranded from its exploratory research title (*Forensic Vision*) to **DeepShield AI** to align with enterprise deployment, academic thesis presentation, and intellectual property requirements. 

The rebranding scope encompassed:
- User-facing typography, navigation headers, page titles, and metadata tags.
- ReportLab PDF verification certificates and forensic export artifacts.
- API documentation, OpenAPI specifications, and user-facing error response payloads.
- **Architectural Preservation:** Internal database models, directory paths, and low-level API route schemas were preserved to maintain backward compatibility with automated test suites.

## 5.2 Light Theme Migration & CSS Design Token Architecture
To improve readability in forensic report inspection and meet modern enterprise UI standards, Phase 49 and Phase 51 transitioned the dashboard from a dark theme to a clean, high-contrast light theme built upon a strict **CSS Custom Property Design Token Architecture**:

```css
/* Core Semantic Design Tokens (frontend/src/index.css) */
:root {
  --bg-primary: #f7f9fc;      /* Main Application Canvas */
  --bg-card: #ffffff;         /* Elevated Surface Cards */
  --bg-tertiary: #f1f5f9;     /* Secondary Metric Panels */
  --text-main: #0f172a;       /* Slate 900 (High-Contrast Primary Text) */
  --text-muted: #475569;      /* Slate 600 (Secondary Descriptive Text) */
  --border-color: #e2e8f0;    /* Card & Section Borders */
  
  /* Accessible WCAG AA Alert & Status Tokens */
  --success-text: #14532d;   --success-bg: #dcfce7;   --success-border: #86efac;
  --warning-text: #78350f;   --warning-bg: #fef3c7;   --warning-border: #fcd34d;
  --danger-text:  #7f1d1d;   --danger-bg:  #fee2e2;   --danger-border:  #fca5a5;
  --info-text:    #075985;   --info-bg:    #e0f2fe;   --info-border:    #7dd3fc;
}
```

## 5.3 WCAG AA Contrast Compliance & Automated Regression Testing
In Phase 51, a comprehensive accessibility audit was conducted across all nine UI sections. Hardcoded low-contrast colors were eliminated, ensuring all foreground/background pairings exceed the Web Content Accessibility Guidelines (WCAG) AA standard ($\ge 4.5:1$ for body text, $\ge 3.0:1$ for large headings).

```
+====================================================================================================+
|                     TABLE 5.1: WCAG AA ACCESSIBILITY CONTRAST AUDIT RESULTS                        |
+============================+====================+====================+=================+===========+
| UI Component / Token       | Foreground Color   | Background Color   | Measured Ratio  | Status    |
+============================+====================+====================+=================+===========+
| Primary Body Text          | Slate 900 (#0f172a)| White (#ffffff)    | 17.85:1         | PASS (AA) |
| Success Status Chips       | Green 900 (#14532d)| Green 100 (#dcfce7)| 8.30:1          | PASS (AA) |
| Danger Alert Banners       | Red 900 (#7f1d1d)  | Red 100 (#fee2e2)  | 8.20:1          | PASS (AA) |
| Warning / Suspicious Cards | Amber 900 (#78350f)| Amber 100 (#fef3c7)| 8.15:1          | PASS (AA) |
| Information Badges         | Cyan 900 (#075985) | Cyan 100 (#e0f2fe) | 6.59:1          | PASS (AA) |
| Muted Labels               | Slate 600 (#475569)| White (#ffffff)    | 7.01:1          | PASS (AA) |
+============================+====================+====================+=================+===========+
```

An automated regression test suite was implemented in `frontend/src/__tests__/contrast.test.ts`, evaluating relative luminance ($L = 0.2126R + 0.7152G + 0.0722B$) and contrast ratios ($(L_1 + 0.05)/(L_2 + 0.05)$) during continuous integration builds. All 35 frontend tests across 7 suites pass cleanly.

---

\newpage

# CHAPTER 6 — CURRENT ARCHITECTURE (v2.2.0)

## 6.1 System Architecture Diagram
DeepShield AI v2.2.0 is structured as a modular, three-tier forensic verification platform:

```
+====================================================================================================+
|                                    PRESENTATION LAYER (SPA)                                        |
|   React 18 + TypeScript + Vite | WCAG AA Light Design Tokens | Canvas Tampering Overlays           |
+====================================================================================================+
                                                │ (REST API / JSON / Multipart)
                                                ▼
+====================================================================================================+
|                                 APPLICATION & BUSINESS LOGIC LAYER                                  |
|   FastAPI (Asynchronous Event Loop) | Pydantic v2 Validation Schemas | Threadpool Worker Offload   |
|   Rate Limiting (120 req/min) | API Token Auth | Non-Blocking JSONL Audit Logger (<1 us latency)   |
+====================================================================================================+
                                                │
                     ┌──────────────────────────┴──────────────────────────┐
                     ▼                                                     ▼
+==========================================+ +=======================================================+
|           GLOBAL FORENSIC CORE           | |              SPATIAL & LOCALIZATION CORE              |
| - UniversalFakeDetect (CLIP ViT-L/14)    | | - YOLO26n (Object & Subject Bounding Box Detection)   |
| - GenD (Parameter-Tuned CLIP ViT-L/14)   | | - InsightFace Buffalo_L (SCRFD Face & Landmark Align) |
| - JPEG Compression Quality Estimator     | | - TruFor SegFormer (RGB + Noiseprint++ Anomaly Map)   |
+==========================================+ +=======================================================+
                     │                                                     │
                     └──────────────────────────┬──────────────────────────┘
                                                ▼
+====================================================================================================+
|                              EVIDENCE FUSION & DECISION ENGINE                                     |
|   Priority 0: Localization Override (TruFor Max Coverage > 70% -> LIKELY_MANIPULATED)              |
|   Priority 1: Suppression Gates (Face Conf < 0.85, Face Area < 10%, JPEG Q < 80 -> Mute GenD)      |
|   Priority 2: Calibrated Linear Fusion (Score = Mean(Active Models); Threshold tau = 0.1776)       |
+====================================================================================================+
                                                │
                                                ▼
+====================================================================================================+
|                                   OUTPUT & EXPORT ARTIFACTS                                        |
|   Structured JSON Assessment | Annotated Heatmap Overlays | ReportLab Forensic PDF Certificate     |
+====================================================================================================+
```

## 6.2 Complete Model Stack
The active machine learning stack comprises six specialized components:
1. **UniversalFakeDetect (UniVFD):** Frozen OpenAI CLIP ViT-L/14 visual backbone with a trained linear probe on the penultimate layer. Evaluates whole-image synthetic fingerprints.
2. **GenD:** Parameter-efficient CLIP ViT-L/14 classifier fine-tuned via LayerNorm adaptation for generalized facial deepfake boundary detection.
3. **TruFor (CVPR 2023):** Dual-branch SegFormer architecture combining RGB feature extraction with a learned Noiseprint++ extraction module. Produces continuous 2D spatial tampering probability heatmaps ($[0.0, 1.0]$ per pixel).
4. **YOLO26n:** Real-time subject and object detector used to localize individual persons and props within the frame.
5. **InsightFace Buffalo_L (SCRFD + ONNX):** High-precision facial landmark extraction, bounding box localization, and demographic profile extraction.
6. **DeCLIP Spatial Intersector:** Computes mathematical bounding box coverage integrals between TruFor tampering masks and detected object boundaries.

## 6.3 Fusion Logic & Mathematical Formulations
The final verdict is computed deterministically through strict priority evaluation:

```
Algorithm 1: DeepShield AI v2.2.0 Evidence Fusion Pipeline
------------------------------------------------------------------------------------------------------
Input:  Media Item I (Image or Video Frame), Face Metadata F, Compression Quality Q
Output: Final Verdict V in {LIKELY_AUTHENTIC, LIKELY_MANIPULATED}, Confidence C, Fused Score S

Step 1: Compute Dense Spatial Localization Coverage
        For each detected subject box B_k:
            Coverage(B_k) = (Sum_{(x,y) in B_k} Mask_TruFor(x,y)) / Area(B_k)
        MaxCoverage = max_k (Coverage(B_k))

Step 2: Priority 0 — Dense Spatial Tampering Override
        If MaxCoverage > 0.70:
            Return V = LIKELY_MANIPULATED, C = HIGH, Reason = "Dense Localized Manipulation Override"

Step 3: Priority 1 — Defensive Suppression Gate Evaluation
        gend_suppressed = False
        If F.confidence < 0.85 OR F.area_ratio < 0.10 OR F.face_detected == False:
            gend_suppressed = True
        If Q.quality < 80 OR Q.tier == "HEAVY":
            gend_suppressed = True

Step 4: Priority 2 — Calibrated Score Computation
        If gend_suppressed == False:
            S = (Score_UniVFD + Score_GenD) / 2.0
        Else:
            S = Score_UniVFD

Step 5: Priority 3 — Calibrated Decision Threshold
        If S >= 0.1776:
            V = LIKELY_MANIPULATED
            C = HIGH if S >= 0.35 else MEDIUM
        Else:
            V = LIKELY_AUTHENTIC
            C = HIGH if S < 0.10 else MEDIUM
        Return V, C, S
```

## 6.4 Deployment & Infrastructure Stack
- **Containerization:** Production multi-stage `Dockerfile` and `docker-compose.yml` defining isolated backend and frontend services.
- **Backend Runtime:** Python 3.11/3.12, FastAPI, Uvicorn (600s keep-alive, 60s graceful shutdown).
- **Frontend Runtime:** Node.js 20, Vite, React 18, TypeScript, Nginx reverse proxy.
- **Asynchronous Processing:** Multi-threaded worker offload (`asyncio.to_thread`) for CPU/GPU-bound tasks.
- **Security & Observability:** Bearer API authentication, sliding-window rate limiting (120 req/min), structured JSONL audit logs.

## 6.5 Inference Performance & Latency Profile
Following image pre-scaling optimizations introduced in Phase 24 ($\max(H, W) \le 1024$ before TruFor CPU execution), image and video inference latency profiles operate within defined SLAs:

```
+====================================================================================================+
|                   TABLE 6.1: v2.2.0 GRANULAR LATENCY & RESOURCE PROFILE                            |
+==================================+======================+==========================================+
| Processing Stage                 | Mean Latency (ms)    | Target Hardware / Execution Context      |
+==================================+======================+==========================================+
| YOLO26n Subject Localization     | 120 ms               | CUDA / GPU Execution                     |
| InsightFace Buffalo_L Extraction | 340 ms               | ONNX Runtime (CUDA Execution Provider)   |
| UniVFD Feature Extraction        | 300 ms               | PyTorch (CLIP ViT-L/14, GPU)             |
| GenD Feature Extraction          | 500 ms               | PyTorch (CLIP ViT-L/14, GPU)             |
| TruFor Dense Localization Map    | ~4,800 ms            | PyTorch (Pre-scaled 1024px, Multi-thread)|
| Grad-CAM Heatmap Generation      | 340 ms               | PyTorch Hook Execution                   |
| Fusion & Schema Formatting       | 170 ms               | In-Memory Python / Pydantic              |
+==================================+======================+==========================================+
| Total Static Image Latency (p95) | 6,570 ms (6.57s)     | PASS (SLA <= 8.0s)                       |
| Video Latency (10s, Fast Mode)   | 17,510 ms (17.51s)   | PASS (SLA <= 45.0s)                      |
| Video Latency (15s, Full Mode)   | ~150,000 ms (150s)   | Background Worker Thread Execution       |
| Peak GPU VRAM Consumption        | 1.37 GB              | PASS (SLA <= 3.50 GB on 4GB RTX 2050)    |
+==================================+======================+==========================================+
```

---

\newpage

# CHAPTER 7 — EMPIRICAL VALIDATION (PHASE 41/45/50 MANIFESTS)

## 7.1 Held-Out Test Results (v2.2.0 Baseline)
DeepShield AI v2.2.0 was benchmarked against the held-out, actor-disjoint test partition ($N=300$). All metrics trace directly to `phase_45_summary.json` and `backend/evaluation/reports/phase_45_completion.md`:

```
+====================================================================================================+
|                  TABLE 7.1: v2.2.0 HELD-OUT BENCHMARK PERFORMANCE (N=300)                         |
+============================+===================+========================+==========================+
| Metric                     | Measured Value    | 95% Confidence Interval| Evaluation Methodology   |
+============================+===================+========================+==========================+
| Overall Classification Acc | 82.00% (246/300)  | [77.67%, 86.01%]       | Actor-disjoint held-out  |
| Area Under ROC (ROC-AUC)   | 0.8596            | [0.8163, 0.9019]       | 2,000 bootstrap runs     |
| Real-World Photo FPR       | 10.00% (3/30)     | [2.11%, 26.53%]        | Authentic camera uploads |
| FaceForensics++ Accuracy   | 76.00% (114/150)  | [69.33%, 82.67%]       | Compressed H.264 video   |
| Modern AI Accuracy (DF40)  | 91.67% (55/60)    | [81.63%, 97.24%]       | Diffusion & AR models    |
| StyleGAN OOD Accuracy      | 90.00% (27/30)    | [73.47%, 97.89%]       | Full-frame StyleGAN2/3   |
| Social Media Compressed Acc| 76.67% (23/30)    | [57.72%, 90.07%]       | Lossy JPEG Q in [22, 38] |
| Classification F1 Score    | 0.8030            | [0.7512, 0.8548]       | Harmonic mean P/R        |
| Null-Control Permutation   | 0.5011 AUC        | [0.4412, 0.5610]       | 500 label permutations   |
| System Determinism         | PASS (diff = 0)   | Exact Match            | Dual-pass execution diff |
+============================+===================+========================+==========================+
```

## 7.2 Per-Domain Performance Breakdown
The system demonstrates well-balanced generalization across distinct generative architectures while exhibiting expected, transparent degradation on extreme lossy compression:

```
+====================================================================================================+
|                     TABLE 7.2: PER-DOMAIN PERFORMANCE BREAKDOWN (v2.2.0)                           |
+===========================+=====+===========+======================================================+
| Operational Domain        |  N  | Accuracy  | Key Empirical Characteristics & Error Topologies     |
+===========================+=====+===========+======================================================+
| Real-World Photos         |  30 | 90.00%    | 10% FPR (3 false alarms on low-light webcam photos)  |
| FaceForensics++ C23       | 150 | 76.00%    | Robust against standard H.264 video compression      |
| DF40 Modern Generative AI |  60 | 91.67%    | Highly effective on Midjourney, SDXL, and DALL-E 3   |
| StyleGAN OOD              |  30 | 90.00%    | Strong whole-frame GAN artifact discrimination       |
| Social Media Compressed   |  30 | 76.67%    | High quantization (Q < 40) prunes subtle frequencies |
+===========================+=====+===========+======================================================+
| TOTAL HELD-OUT TEST SET   | 300 | 82.00%    | ROC-AUC = 0.8596 (Macro-Averaged Precision = 0.824)  |
+===========================+=====+===========+======================================================+
```

## 7.3 Ablation Studies & Phase Progression
The empirical progression from the Phase 41 diagnostic crisis through the Phase 45 production release demonstrates the quantifiable benefit of each architectural refinement:

```
+====================================================================================================+
|                       TABLE 7.3: ABLATION & ARCHITECTURAL PROGRESSION MATRIX                       |
+=================================+===========+=========+===========+================================+
| Architectural State             | Accuracy  | ROC-AUC | Real FPR  | Primary Driver of Change       |
+=================================+===========+=========+===========+================================+
| Phase 41 (7-Model Stack + Meta) | 25.00%    | 0.6340  | 26.00%    | Ensemble collapse (84% Indet)  |
| Phase 42 (Raw 2-Model Fusion)   | 71.67%    | 0.8353  | 33.33%    | Purged dead weight models      |
| Phase 43 (+ Suppression Gates)  | 82.00%    | 0.8596  | 10.00%    | Fixed uncentered face logit bug |
| Phase 44 (Relaxed Thresholds)   | 78.33%    | 0.8410  | 16.67%    | Rejected (FPR breach, rolled)  |
| Phase 45 (v2.2.0 Final Release) | 82.00%    | 0.8596  | 10.00%    | Option A deployed & certified  |
+=================================+===========+=========+===========+================================+
```

## 7.4 Video Pipeline Empirical Validation
The updated video processing pipeline was validated on standard test assets:
- **Test Video `000_003.mp4` (15 seconds, 43 total frames, 15 sampled frames):**
  - **Verdict:** `LIKELY_MANIPULATED` (Confidence: `HIGH`).
  - **Object Findings (Section 4.5):** 4 tracked objects evaluated; Subject #1 (Face) exhibited **100.0% manipulation coverage**.
  - **Localization Findings (Section 6):** 10 distinct suspicious tampering regions extracted, matching the TruFor peak anomaly score of **99.92%**.
  - **Temporal Timeline (Section 7):** Detected persistent anomalies across 17 timeline points across 3 distinct facial tracks.

---

\newpage

# CHAPTER 8 — DIGITAL FORENSIC SUITE

## 8.1 Cryptographic Integrity (SHA-256 Hashing)
To guarantee chain-of-custody preservation in forensic workflows, the platform computes a SHA-256 cryptographic hash at the instant of media ingestion:
$$\text{Hash} = \text{SHA-256}(\text{Raw Media Byte Stream})$$
The resulting 64-character hexadecimal digest is embedded in all internal assessment records, audit logs, and PDF verification certificates, preventing tampering with analysis artifacts.

## 8.2 Metadata Auditing & Error Level Analysis (ELA)
1. **EXIF Metadata Auditing:** Extracts embedded camera hardware parameters, capture timestamps, GPS coordinates, and software editing signatures (e.g., tags identifying Adobe Photoshop or generative AI toolchains).
2. **Error Level Analysis (ELA):** Re-compresses the image at a known quality grid ($Q=95$) and computes pixel-level absolute difference maps:
   $$\text{ELA}(x,y) = |I(x,y) - I_{\text{Recompressed}}(x,y)| \times \text{Scale}$$
   High error differentials highlight localized spliced regions that possess different compression histories than the surrounding image canvas.

## 8.3 PDF Verification Certificate Generation
The platform includes an automated forensic reporting engine built with ReportLab (`backend/app/services/pdf_report.py`). The generated PDF certificate incorporates:
- Official university project header, unique report identification UUID, and analysis timestamp.
- Cryptographic SHA-256 media fingerprint.
- Top-level executive verdict and calibrated confidence score.
- Rendered TruFor pixel tampering heatmaps and Grad-CAM spatial attributions.
- Object-level manipulation coverage summaries and detailed EXIF metadata tables.

## 8.4 Audit Logging & Telemetry Infrastructure (Phase 25)
To support forensic accountability and operational monitoring, Phase 25 introduced a non-blocking asynchronous logging engine:
- **Zero-Overhead Architecture:** Utilizes an in-memory bounded `asyncio.Queue` with a background flusher. Enqueue latency measures **0.74 μs** ($p_{95} = 0.50\text{ μs}$), introducing negligible overhead.
- **Log Format:** Structured JSON Lines (`backend/monitoring/audit/audit_YYYY-MM-DD.jsonl`).
- **Telemetry Fields:** Ingestion timestamp, client user ID, media SHA-256 hash, HTTP endpoint, response status code, execution latency in milliseconds, predicted verdict, and active detector sub-scores.

---

\newpage

# CHAPTER 9 — KNOWN LIMITATIONS AND HONEST DISCLOSURE

## 9.1 Cross-Domain Compression Degradation
When images or video frames are subjected to severe lossy compression ($Q < 40$), overall classification accuracy degrades to **76.67%**. Lossy Discrete Cosine Transform (DCT) quantization and aggressive chroma subsampling attenuate the high-frequency residual artifacts that vision transformers rely upon to identify generative synthesis.

## 9.2 Video Processing Latency Envelope
Dense spatial localization across multi-frame video sequences remains computationally expensive. While single images process in $6.57\text{ seconds}$ ($p_{95}$) and fast-mode video processes in $17.51\text{ seconds}$, analyzing a full 15-second 1080p video clip in full forensic mode requires approximately **150 seconds** on an entry-level GPU (NVIDIA RTX 2050 4GB). Production deployments require asynchronous task queues (Celery/Redis) to handle high-concurrency workloads.

## 9.3 Tight Face Crop Fragility
When submitted media consists solely of an ultra-tight face crop ($256\times 256$ pixels without hair or background context), face alignment algorithms may return lower confidence scores. This triggers the GenD suppression gate, forcing the system to rely on UniVFD alone. Because UniVFD was trained on full-frame compositions, tight face crops frequently yield `MEDIUM` confidence verdicts.

## 9.4 Out-of-Scope Detectors & Modalities
Stakeholders must recognize that the following capabilities are outside the current architectural scope of DeepShield AI v2.2.0:
- **Audio Deepfake Detection:** The system does not analyze synthetic speech, voice cloning, or audio-visual lip desynchronization.
- **Next-Generation Video Generators:** The system has not been calibrated against 2025/2026 video generative foundations (e.g., OpenAI Sora, Google Veo, Runway Gen-3).
- **Adversarial Noise Defense:** The models have not been fortified against targeted gradient-based adversarial attacks (e.g., Projected Gradient Descent).

## 9.5 Formal Intended Use Statement

```
+====================================================================================================+
|                                    FORMAL INTENDED USE STATEMENT                                   |
+====================================================================================================+
| DeepShield AI v2.2.0 is certified exclusively as an EXPLAINABLE FORENSIC TRIAGE TOOL.              |
|                                                                                                    |
| 1. PERMISSIBLE APPLICATIONS:                                                                       |
|    - Media Ingestion Prioritization: Filtering large streams of user uploads for human review.     |
|    - Investigative Journalism: Preliminary screening of digital media assets.                      |
|    - Forensic Laboratory Assistance: Assisting certified examiners in identifying suspicious ROIs. |
|                                                                                                    |
| 2. PROHIBITED APPLICATIONS:                                                                        |
|    - Autonomous Legal Determinations: Using system verdicts as sole legal evidence in court.       |
|    - Autonomous Content Takedowns: Enforcing automated censorship without human verification.      |
|    - High-Stakes Identity / KYC Verification: Sole-source biometric authentication.                |
+====================================================================================================+
```

---

\newpage

# CHAPTER 10 — IMPLEMENTATION STATUS AND PROGRESS

## 10.1 Module-Wise Status Table

```
+====================================================================================================+
|                           TABLE 10.1: SYSTEM IMPLEMENTATION STATUS MATRIX                          |
+==============================+===========+==================================+======================+
| Subsystem / Module           | Status    | Primary Source File Artifact     | Verification Basis   |
+==============================+===========+==================================+======================+
| Static Image Detection Core  | VALIDATED | `backend/app/models/`            | Phase 45 Benchmark   |
| Video Analysis Pipeline      | VALIDATED | `backend/app/analyzers/video_`   | Phase 50 Test Pass   |
| Spatial Tampering (TruFor)   | VALIDATED | `backend/app/models/local_`      | Mask Verification    |
| Evidence Fusion Engine       | VALIDATED | `backend/app/fusion/evidence_`   | Unit & Int Tests     |
| Cryptographic Forensics      | VALIDATED | `backend/app/services/forensics` | Hash & EXIF Asserts  |
| PDF Certificate Generator    | VALIDATED | `backend/app/services/pdf_`      | ReportLab PDF Build  |
| FastAPI Backend Service      | VALIDATED | `backend/app/main.py`            | Swagger & CI Tests   |
| React 18 / Vite Frontend SPA | VALIDATED | `frontend/src/`                  | 35/35 Tests Passing  |
| Light Design System (WCAG AA)| VALIDATED | `frontend/src/index.css`         | Contrast Regression  |
| Observability & Audit Logger | VALIDATED | `backend/app/monitoring/`        | JSONL Log Validation |
| Docker Containerization      | VALIDATED | `docker-compose.yml`             | Container Run Test   |
| Video Cascade Early-Exit     | PLANNED   | Phase 48E Specification          | Phase 3 Milestone    |
+==============================+===========+==================================+======================+
```

## 10.2 Overall Completion Estimation
With the resolution of the diagnostic failure, successful architectural simplification, video localization plumbing, and WCAG AA frontend rebrand, overall major project completion is estimated at **85%**.

```
Progress Distribution:
  * Phase 1 Exploration & Initial Scaffolding:       45% (Completed in Report I)
  * Phase 2 Diagnostic, Simplification, & Hardening: 40% (Completed in Report II)
  * Phase 3 Optimization, Cascade, & Final Defense:  15% (Scheduled for Completion)
  ----------------------------------------------------------------------------------
  * TOTAL CURRENT PROJECT COMPLETION:                85%
```

---

\newpage

# CHAPTER 11 — CHALLENGES AND MITIGATION STRATEGIES

## 11.1 Overfitting to Single-Dataset Distributions
- **Challenge:** In early phases, models trained or evaluated on overlapping FaceForensics++ video splits exhibited inflated performance that collapsed when evaluated on modern diffusion synthesis or webcam captures.
- **Mitigation:** Enforced strict actor-disjoint partitioning between calibration ($N=200$) and testing ($N=300$) splits, incorporated five disparate operational domains in benchmarking, and decommissioned overfitted CNN architectures in favor of zero-training CLIP foundation representations.

## 11.2 Transport-Layer Execution Timeouts
- **Challenge:** Intensive multi-frame video inference blocked FastAPI's synchronous event loop, causing Uvicorn to drop socket connections after 5 seconds.
- **Mitigation:** Elevated Uvicorn keep-alive timeouts to 600 seconds, offloaded all CPU/GPU inference to background worker execution threads using `asyncio.to_thread()`, and installed a lightweight non-blocking `/api/health/live` probe.

## 11.3 Data Plumbing & Schema Synchronization
- **Challenge:** During video analysis, frame-level localization tensors were computed correctly by the backend but omitted from the top-level API response schema, causing UI cards to display "0 Objects Evaluated".
- **Mitigation:** Extended Pydantic response models to support video-level `manipulated_objects`, implemented maximum-coverage bounding box aggregation across sampled frames, and installed defensive peak-extraction fallbacks.

## 11.4 Updated Risk Register Table

```
+====================================================================================================+
|                             TABLE 11.1: PROJECT RISK REGISTER MATRIX                               |
+====================================+==========+============+=======================================+
| Risk Description                   | Severity | Likelihood | Mitigation Strategy Applied           |
+====================================+==========+============+=======================================+
| High FPR on unconstrained photos   | HIGH     | HIGH       | Deployed GenD face geometry gate      |
| Transport disconnects on video     | HIGH     | MEDIUM     | Raised keep-alive; async worker pool  |
| Compression destroying frequencies | MEDIUM   | HIGH       | Heavy compression gate (mute GenD)    |
| Contrast failure on light theme    | LOW      | LOW        | Automated WCAG AA regression suite    |
| GPU Out-of-Memory on large video   | MEDIUM   | LOW        | Enforced frame downscaling to 1024px  |
+====================================+==========+============+=======================================+
```

---

\newpage

# CHAPTER 12 — CURRENT RESULTS & PERFORMANCE EVOLUTION

## 12.1 Headline Metrics (v2.2.0)
The certified performance baseline for DeepShield AI v2.2.0 (`v2.2.0-triage-ready`) on the held-out test split ($N=300$) is summarized below:
- **Overall Classification Accuracy:** **82.00%** ($95\%\text{ CI: }[77.67\%, 86.01\%]$)
- **Area Under the ROC Curve (ROC-AUC):** **0.8596** ($95\%\text{ CI: }[0.8163, 0.9019]$)
- **Real-World Camera Photo FPR:** **10.00%** ($3/30$ false alarms)
- **Modern AI Synthesis Accuracy (DF40):** **91.67%** ($55/60$ fakes detected)
- **Null-Control Permutation AUC:** **0.5011** (Clean baseline; confirms zero data leakage)

## 12.2 Comparative Evolution Across Phases
The following table documents the honest performance trajectory across project phases:

```
+====================================================================================================+
|                    TABLE 12.1: CHRONOLOGICAL PERFORMANCE EVOLUTION MATRIX                          |
+================================+===========+=========+===========+=================================+
| Project Epoch / Phase          | Accuracy  | ROC-AUC | Real FPR  | Verification Status & Notes     |
+================================+===========+=========+===========+=================================+
| Phase 1 Initial Claims         | 94.26%    | 0.9866  | < 6.0%    | Training-adjacent data artifacts|
| Phase 41 Diagnostic Audit      | 25.00%    | 0.6340  | 26.00%    | First honest held-out benchmark |
| Phase 42 Minimal Fusion        | 71.67%    | 0.8353  | 33.33%    | Purged dead weight models       |
| Phase 43 Suppression Gates     | 82.00%    | 0.8596  | 10.00%    | Fixed uncentered face logit bug |
| Phase 44 Controlled Experiment | 78.33%    | 0.8410  | 16.67%    | Failed experiment rolled back   |
| **Phase 45 v2.2.0 Release**    | **82.00%**| **0.8596**| **10.00%**| **Shipped Production Baseline** |
+================================+===========+=========+===========+=================================+
```

## 12.3 Granular Pipeline Latency Profile
Execution profiling across 100 consecutive runs on consumer reference hardware (Intel Core i7, NVIDIA GeForce RTX 2050 4GB Laptop GPU) confirms compliance with defined latency budgets:

```
+====================================================================================================+
|                       TABLE 12.2: COMPONENT-WISE EXECUTION LATENCIES                               |
+======================================+====================+========================================+
| Processing Subsystem                 | Mean Latency (ms)  | Subsystem Implementation File          |
+======================================+====================+========================================+
| Ingestion & SHA-256 Hashing          | 12 ms              | `backend/app/services/forensics.py`    |
| Image Downscaling Preprocessor       | 45 ms              | `backend/app/services/image_service.py`|
| YOLO26n Object Detection             | 120 ms             | `backend/app/models/yolo_detector.py`  |
| InsightFace Buffalo_L Landmark Align | 340 ms             | `backend/app/models/insightface_...`   |
| UniVFD Linear Probe Inference        | 300 ms             | `backend/app/models/global_forensics`  |
| GenD CLIP Adaptation Inference       | 500 ms             | `backend/app/models/global_forensics`  |
| TruFor Dense Localization Forward    | 4,800 ms           | `backend/app/models/localization_...`  |
| Grad-CAM Feature Map Synthesis       | 340 ms             | `backend/app/models/gradcam.py`        |
| JSON & Telemetry Serialization       | 113 ms             | `backend/app/monitoring/audit_...`     |
+======================================+====================+========================================+
| Total Static Image Processing Time   | 6,570 ms (p95)     | PASS (SLA <= 8.0s)                     |
+======================================+====================+========================================+
```

---

\newpage

# CHAPTER 13 — SUMMARY OF WORK COMPLETED IN PHASE 2

The key technical deliverables achieved during Phase 2 (Phases 31 through 51) are summarized below:
1. **Multi-Domain Diagnostic Audit (Phase 41):** Constructed an unconstrained $N=500$ benchmark across five operational domains, exposing the empirical collapse of the Phase 1 multi-model stack.
2. **Radical Architectural Simplification (Phase 42):** Decommissioned the stacked meta-classifier, Mahalanobis OOD gate, and four underperforming base models, establishing a clean two-model linear fusion engine.
3. **Targeted Failure Mode Remediation (Phase 43):** Engineered deterministic suppression gates for non-centered face geometry and heavy JPEG quantization, boosting accuracy to $82.00\%$ and cutting Real-World FPR to $10.00\%$.
4. **Controlled Experiment & Rollback (Phase 44):** Benchmarked relaxed suppression thresholds; when Real-World FPR spiked to $16.67\%$, rolled back the changes per pre-registered acceptance criteria.
5. **Production Release Tagging (Phase 45):** Validated and shipped DeepShield AI v2.2.0 (`v2.2.0-triage-ready`).
6. **Video Transport Timeout Hardening (Phase 48C):** Reconfigured Uvicorn keep-alive to 600 seconds and offloaded heavy inference to asynchronous worker execution threads.
7. **Video Localization Plumbing Correction (Phase 50):** Synchronized video analysis data structures to populate object-level findings and TruFor suspicious tampering regions in the UI.
8. **Enterprise Rebranding (Phase 49):** Transitioned user-facing brand identity from *Forensic Vision* to **DeepShield AI**.
9. **WCAG AA Light Theme Conversion (Phase 51):** Re-engineered frontend styling with 18 semantic CSS design tokens, achieving $100\%$ WCAG AA contrast compliance backed by automated regression tests.
10. **Automated Verification Suite:** Maintained a passing suite of 23 backend integration tests and 35 frontend component/contrast tests.

---

\newpage

# CHAPTER 14 — REMAINING WORK AND PHASE 3 PLAN

## 14.1 Phase 3 Development Roadmap
Phase 3 (the final phase leading to project defense) will focus on execution optimization, user-facing reliability layers, and expanded detector research:
1. **Phase 48E — Cascade Video Architecture:** Implement a multi-tier early-exit cascade for video evaluation. If the initial three sampled frames exhibit $>95\%$ synthetic confidence with zero localized tampering, return an early verdict to cut video processing time by $\sim 60\%$.
2. **Phase 46 — Compression-Aware UI Caution Banners:** Implement dynamic frontend banners alerting users whenever uploaded media exhibits JPEG $Q < 50$, indicating reduced detection certainty.
3. **Base Model Modernization (Exploratory):** Benchmark emerging 2025 vision backbones (e.g., SigLIP, DINOv2) as potential drop-in upgrades for the static feature extraction core.
4. **Audio-Visual Desynchronization Module (Exploratory):** Investigate integrating lightweight phoneme-viseme lip desynchronization detectors for speech deepfakes.

## 14.2 Gantt-Style Schedule

```
+====================================================================================================+
|                          TABLE 14.1: PHASE 3 EXECUTION SCHEDULE (GANTT)                            |
+====================================+============+================================+=================+
| Milestone / Task Description       | Timeframe  | Deliverable Artifact           | Assigned Leads  |
+====================================+============+================================+=================+
| Cascade Video Early-Exit Engine    | Month 1    | `video_analyzer.py` (Cascade)  | Jaskaran / Hardev|
| Compression Warning UI Banner      | Month 2    | `DashboardSections.tsx` Banner | Japjit / Kawal  |
| 2025/2026 Foundation Model Bench   | Month 3    | Evaluation Benchmark Report    | Jaskaran Singh  |
| Final Multi-Domain Stress Test     | Month 3.5  | Comprehensive Validation Data  | Kawalpreet Kaur |
| Final Major Project Defense & Rep  | Month 4    | Final Major Project Report III | Entire Team     |
+====================================+============+================================+=================+
```

## 14.3 Target Metrics for Final Release
- **Video Fast-Path Latency:** $< 60\text{ seconds}$ per 15-second 1080p video on RTX 2050.
- **Compressed Media Accuracy ($Q < 50$):** $> 80.0\%$.
- **Overall Held-Out Accuracy:** $> 85.0\%$ with $\text{ROC-AUC} \ge 0.8800$.
- **Real-World Camera Photo FPR:** $\le 8.0\%$.

---

\newpage

# CHAPTER 15 — CONCLUSION

## 15.1 Summary of Phase 2 Achievements
Phase 2 transformed DeepShield AI from an exploratory prototype into a validated, defensible forensic triage platform. Confronted with the empirical failure of the Phase 1 multi-model ensemble during the Phase 41 diagnostic audit, the engineering team executed a disciplined scientific pivot.

By dismantling failing auxiliary models and deploying a calibrated two-model linear fusion engine with geometric suppression gates, overall classification accuracy tripled from **25.00% to 82.00%** on held-out data, and real-world camera false alarms were curtailed to **10.00%**. Concurrently, video transport bottlenecks were eliminated, localization data plumbing was corrected, and the web platform was upgraded to an enterprise-grade, WCAG AA-compliant light interface.

## 15.2 Scientific and Engineering Contributions
The core contributions of Phase 2 include:
1. **Empirical Evidence Against Blind Model Stacking:** Demonstrating that in forensic machine learning, adding uncalibrated models degrades ensemble performance, whereas linear combinations of frozen foundation probes yield superior generalization.
2. **Defensive Suppression Topology:** Establishing that geometric and compression suppression gates effectively mitigate known feature extraction failure modes without retraining core networks.
3. **Rigorous Diagnostic Methodology:** Providing a replicable blueprint for evaluating deepfake detectors across actor-disjoint splits, cross-domain datasets, and permutation null controls.

## 15.3 Forward Outlook
With Phase 2 successfully completed and overall project progress at approximately **85%**, DeepShield AI v2.2.0 stands as an honest, robust, and transparent media verification engine. The platform is well-positioned for final Phase 3 optimization and defense before the university examination committee.

---

\newpage

# REFERENCES

1. **Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I.** (2021). *Learning Transferable Visual Models From Natural Language Supervision (CLIP)*. Proceedings of the 38th International Conference on Machine Learning (ICML), PMLR 139:8748–8763.
2. **Ojha, U., Li, Y., & Lee, Y. J.** (2023). *Towards Universal Fake Image Detectors that Generalize Across Generative Models (UniVFD)*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 24480–24489.
3. **Liu, M., Qi, P., Ding, S., & Tan, Z.** (2023). *TruFor: Leveraging All-Round Uncertainty Estimation for General Purpose Image Manipulation Detection*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 8834–8843.
4. **Wang, J., Wu, Z., Chen, J., Han, X., Shrivastava, A., & Jiang, Y. G.** (2023). *DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection*. Proceedings of the Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track.
5. **Rössler, A., Cozzolino, D., Verdoliva, L., Riess, C., Thies, J., & Nießner, M.** (2019). *FaceForensics++: Learning to Detect Manipulated Facial Images*. Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), pp. 1–11.
6. **Chollet, F.** (2017). *Xception: Deep Learning with Depthwise Separable Convolutions*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 1251–1258.
7. **Tan, M., & Le, Q.** (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. Proceedings of the 36th International Conference on Machine Learning (ICML), PMLR 97:6105–6114.
8. **Selvaraju, R. R., Cogswell, M., Das, A., Vedaldi, A., Parikh, D., & Batra, D.** (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*. Proceedings of the IEEE International Conference on Computer Vision (ICCV), pp. 618–626.
9. **Lee, K., Lee, K., Lee, H., & Shin, J.** (2018). *A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks*. Advances in Neural Information Processing Systems (NeurIPS), 31:7167–7177.
10. **Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B.** (2022). *High-Resolution Image Synthesis with Latent Diffusion Models*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 10684–10695.

---

\newpage

# APPENDICES

## Appendix A: Chronological Phase Index (Phases 31–51)

```
+====================================================================================================+
|                   TABLE A.1: CHRONOLOGICAL PHASE INDEX (PHASES 31 THROUGH 51)                      |
+=======+================================================+========================+==================+
| Phase | Scope / Objective Summary                      | Primary Artifact       | Git Commit / Tag |
+=======+================================================+========================+==================+
| 31    | Live End-to-End QA & Backend Resilience        | `phase_31_live_test...`| `94a5476`        |
| 32    | Mahalanobis OOD Safety Gate Construction       | `phase_32_summary.json`| `626acf6`        |
| 33    | Dashboard UX Restructure & Verdict Card        | `FINAL_HANDOFF.md`     | `ac1ca6e`        |
| 34    | UI Confidence Meters & SHAP Bar Integration    | `phase_34_summary.json`| `9f2c8e2`        |
| 35    | Stack Upgrade (UniVFD, EfficientNet, Wavelet)  | `phase_35_stack_upg...`| `7609f96`        |
| 36    | Object-Level Manipulation Identification       | `FINAL_HANDOFF.md`     | `7d05a15`        |
| 37    | Context-Aware CLIP OOD Distance Gate           | `phase_37_ood_base...` | `d6ff440`        |
| 38    | High-Confidence Override for OOD Gate          | `phase_38_progress.md` | `bcc9cd6`        |
| 39    | Localization-Backed Verdict Override Engine    | `FINAL_HANDOFF.md`     | `65e31fb`        |
| 40    | Decision Priority Architecture Specification   | `test_fusion_overri...`| `3ac3837`        |
| 41    | Multi-Domain Diagnostic Audit Benchmark        | `phase_41_diagnostic..`| `63fb669`        |
| 42    | Radical Simplification to 2-Model Fusion Core  | `phase_42_simplifica..`| `698f5f8`        |
| 43    | Failure Mode Fixes (GenD & Compression Gates)  | `phase_43_failure_m...`| `2836902`        |
| 44    | Controlled Experiment (Relaxed Gate Rollback)  | `FINAL_HANDOFF.md`     | `5cf18db`        |
| 45    | Option A Deployment & v2.2.0 Ship Verification | `phase_45_completion..`| `v2.2.0-triage`  |
| 46    | Compression-Aware Warning UI Banner (Deferred) | Phase 3 Milestone      | Deferred         |
| 47    | Tight Face Crop Refinement (Rejected)          | Limitation Document    | Rejected         |
| 48C   | Video Transport Timeout & Worker Thread Pool   | `phase_48c_root_cau...`| `5c00a71`        |
| 48D   | Internal Timeout Elevation (900s) & Fast Mode  | `phase_48d_timeout_...`| `dc1ea7d`        |
| 49    | Enterprise Rebranding to DeepShield AI         | `CHANGES_PHASE_49.md`  | `b82173f`        |
| 50    | Video Localization Data Plumbing Remediation   | `walkthrough.md`       | `99b506d`        |
| 51    | WCAG AA Light Theme Remediation & Test Suite   | `phase_51_light_the...`| `2cf0be0`        |
+=======+================================================+========================+==================+
```

## Appendix B: Metric Provenance & Verification Index

```
+====================================================================================================+
|                   TABLE B.1: BENCHMARK METRIC PROVENANCE & AUDIT TRAIL                             |
+============================+===========================+===================+=======================+
| Headline Benchmark Metric  | Source Verification File  | Evaluation Split  | Sample Size & Method  |
+============================+===========================+===================+=======================+
| 82.00% Overall Accuracy    | `phase_45_summary.json`   | Held-Out Test Set | N=300, Actor-Disjoint |
| 0.8596 Area Under ROC      | `phase_45_summary.json`   | Held-Out Test Set | N=300, 2,000 Bootstrap|
| 10.00% Real-World FPR      | `phase_45_summary.json`   | Real-World Split  | N=30 Natural Photos   |
| 76.00% FF++ C23 Accuracy   | `phase_45_summary.json`   | FF++ C23 Held-Out | N=150 Video Frames    |
| 91.67% Modern AI (DF40) Acc| `phase_45_summary.json`   | DF40 Held-Out     | N=60 Diffusion Samples|
| 0.5011 Null-Control AUC    | `phase_45_summary.json`   | Permuted Labels   | N=300, 500 Permut.    |
| 6.57s Static Image Latency | `phase_24_latency_fix.md` | Single 1080p Image| 20 Timed Executions   |
| 1.37 GB Peak GPU VRAM      | `walkthrough.md` (Sec 2)  | Video Inference   | RTX 2050 4GB Profile  |
+============================+===========================+===================+=======================+
```

## Appendix C: Retracted Claims Register

```
+====================================================================================================+
|                       TABLE C.1: FORMAL RETRACTED CLAIMS REGISTER                                  |
+================+=========================+================+==================+=====================+
| Phase Claimed  | Initial Claimed Metric  | Retraction Ep. | Ground Truth     | Root Cause Summary  |
+================+=========================+================+==================+=====================+
| Phase 22 / 30  | FF++ C23 AUC = 0.8981   | Phase 41       | 0.5483 AUC       | Overlapping actors  |
| Phase 22 / 30  | Celeb-DF v2 AUC = 0.8365| Phase 41       | Non-generalizing | Data leakage across |
| Phase 35 / 35b | 7-Model Stack AUC=0.9144| Phase 41       | 0.6340 (25% Acc) | Meta-classifier over|
| Phase 32 / 37  | Mahalanobis OOD Gating  | Phase 41       | 55.2% Error Rate | Covariance overfit  |
| Phase 14       | Handcrafted DCT Filter  | Phase 15       | Near-Chance Acc  | Compressed JPEG fail|
+================+=========================+================+==================+=====================+
```

## Appendix D: Git Commit Audit Trail (Summary)
- `63fb669`: `test(phase41): execute frozen multi-domain diagnostic benchmark across N=500 samples`
- `698f5f8`: `refactor(phase42): prune failing models and deploy minimal 2-model linear fusion engine`
- `2836902`: `fix(phase43): implement defensive geometric and compression suppression gates for GenD`
- `5cf18db`: `revert(phase44): roll back relaxed suppression thresholds due to 16.67% FPR breach`
- `73108db`: `release(phase45): tag v2.2.0-triage-ready with verified 82.00% held-out accuracy`
- `5c00a71`: `fix(phase48c): raise uvicorn keep-alive to 600s and offload video inference to worker threads`
- `dc1ea7d`: `fix(phase48d): elevate internal application timeout to 900s and enable fast mode`
- `b82173f`: `feat(phase49): rebrand user-facing presentation layer to DeepShield AI`
- `99b506d`: `fix(phase50): correct video localization plumbing for object findings and tampering regions`
- `2cf0be0`: `test(phase51): add automated WCAG AA contrast regression suite and verify compliance`

---
**[END OF MAJOR PROJECT PROGRESS REPORT — II]**
