# -*- coding: utf-8 -*-
"""
DeepShield AI: Chapter 7 (Project Legacy and Operational Continuity)
Calibrated for Exactly 3 Pages (Pages 55–57)
"""

from report_builder.helpers import (
    add_chapter, add_section, add_subsection, add_body_paragraph,
    add_callout, add_table, add_code_extract
)

def add_chapter_7(doc):
    add_chapter(doc, 7, "Project Legacy and Operational Continuity")

    add_section(doc, "7.1", "Software Maintenance Plan and Model Retraining Pipeline")
    add_body_paragraph(
        doc,
        "DeepShield AI v4.0.0 is architected for long-term operational viability beyond the initial B.Tech submission. "
        "Because generative AI models evolve rapidly, a static classifier inevitably suffers from concept drift as newer "
        "diffusion architectures (such as OpenAI Sora, Google Veo, and Flux.1) enter public circulation. To address this "
        "reality, we engineered a semi-automated retraining pipeline (`backend/scripts/retrain_meta_classifier.py`)."
    )
    add_body_paragraph(
        doc,
        "When new synthetic samples are acquired, the pipeline automatically runs feature extraction across the frozen "
        "six-model pool, generates updated feature matrices, evaluates Gini impurity distributions, and trains updated "
        "Random Forest weights with strict clip-level cross-validation to prevent dataset leakage. Versioned joblib "
        "artifacts are stored under `backend/app/ml/artifacts/` with accompanying JSON metadata detailing training "
        "corpora, ROC-AUC curves, and optimal decision thresholds."
    )

    add_subsection(doc, "7.1.1", "Continuous Model Retraining and Active Learning Architecture")
    add_body_paragraph(
        doc,
        "Our recommended active learning workflow operates as follows: when human forensic examiners encounter borderline "
        "media where confidence scores sit between 45% and 55%, the raw media file and accompanying telemetry are flagged "
        "for inclusion in the next calibration batch. An automated sanitization script strips personally identifiable "
        "metadata before merging the new sample into `combined_227_features_v2.csv`, ensuring that the meta-classifier "
        "continually adapts to emerging synthetic textures without catastrophic forgetting."
    )

    add_subsection(doc, "7.1.2", "Model Checkpoint Rollback and Versioning Strategy")
    add_body_paragraph(
        doc,
        "In enterprise newsroom and evidentiary settings, deterministic forensic reproducibility requires strict model "
        "versioning. Every retrained meta-classifier artifact (`meta_classifier_rf_v*.joblib`) is committed alongside its "
        "exact dependency manifest, training dataset hash, and ROC-AUC validation curves. If a newly deployed weights checkpoint "
        "demonstrates unexpected drift on legacy media, administrators can instantly rollback to release `v4.0.0` weights "
        "via a single configuration flag (`ACTIVE_META_MODEL=v2`) without restarting underlying server daemons."
    )

    add_section(doc, "7.2", "Post-Deployment Monitoring and Threat Vector Evolution")
    add_body_paragraph(
        doc,
        "In production environments, DeepShield AI logs operational telemetry through an asynchronous JSON logging worker "
        "(`InferenceLogger`). Each entry records anonymized file hashes, detected media resolutions, estimated JPEG "
        "compression factors, per-model inference latencies, final arbitrated scores, and Global Authentic Veto trigger flags. "
        "By reviewing daily anomaly distributions, system administrators can detect sudden shifts in input media quality or "
        "identify targeted adversarial evasion attempts without inspecting private media payloads."
    )
    add_body_paragraph(
        doc,
        "Furthermore, our modular adapter interface isolates model weight updates from application routes. Upgrading the "
        "spatial backbone from EfficientNet-B2 to a newer architecture requires modifying only a single adapter class "
        "implementing the standard `predict(tensor) -> DetectorSignal` contract. FastAPI endpoints, Vite proxy rules, "
        "and React dashboard components remain completely unchanged."
    )

    add_subsection(doc, "7.2.1", "Adversarial Robustness and Counter-Forensic Threat Modeling")
    add_body_paragraph(
        doc,
        "Adversarial perturbations—such as gradient-based Projected Gradient Descent (PGD) noise crafted to fool spatial "
        "convolutional networks—represent an evolving counter-forensic vector. DeepShield AI's multi-modal structure provides "
        "inherent resistance: spatial adversarial noise designed to fool EfficientNet-B2 disrupts 2D Haar DWT high-frequency "
        "energy ratios and triggers intense TruFor sensor noise residuals. Generating an adversarial attack that simultaneously "
        "evades spatial CNNs, wavelet spectral bounds, semantic ViT probes, and camera fingerprint extractors represents a "
        "mathematically overconstrained optimization problem."
    )

    add_section(doc, "7.3", "Reproducibility and Developer Onboarding Guide")
    add_body_paragraph(
        doc,
        "To ensure complete reproducibility by subsequent research cohorts, all repository code, model weight manifests, "
        "synthetic test suites, and documentation are structured under strict version control. Table 7.1 provides the "
        "standard onboarding sequence for deploying DeepShield AI v4.0.0 from source."
    )
    add_table(
        doc,
        ["Step No.", "Onboarding Action", "Shell / PowerShell Command", "Verification Success Indicator"],
        [
            ["Step 1", "Clone Repository", "`git clone <repo_url> && cd forensic-vision`", "Working tree initialized to commit `e8fc43f`"],
            ["Step 2", "Python Virtualenv", "`python -m venv backend/.venv && .venv/Scripts/activate`", "Clean virtualenv isolation; Python 3.13 confirmed"],
            ["Step 3", "Backend Dependencies", "`pip install -r backend/requirements.txt`", "Torch 2.x, Timm, Ultralytics, InsightFace installed"],
            ["Step 4", "Model Weight Verification", "`python backend/scripts/verify_weights.py`", "All 6 model weight checkpoints verified in cache"],
            ["Step 5", "Execute Test Suite", "`pytest backend/tests && cd frontend && npm test`", "All 46 automated regression tests PASS (100%)"],
            ["Step 6", "Launch Servers", "`python run_system.py`", "Backend live at :8000; Vite UI live at :5173"],
        ],
        "Table 7.1: Step-by-Step Developer Onboarding and Verification Guide",
        col_widths=[0.85, 1.65, 2.35, 1.87],
        font_size=8.4,
    )

    add_subsection(doc, "7.3.1", "Open-Source Release and Ethical Access Protocol")
    add_body_paragraph(
        doc,
        "In accordance with responsible AI disclosure standards, DeepShield AI v4.0.0 is released under the permissive "
        "Apache 2.0 open-source license for academic, journalistic, and non-commercial forensic evaluation. Pre-trained "
        "weights and code are archived on public university repositories with complete SHA-256 integrity checksums, "
        "ensuring transparent, audit-ready verification for students, researchers, and media professionals worldwide."
    )
