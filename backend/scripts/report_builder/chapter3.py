# -*- coding: utf-8 -*-
"""
DeepShield AI: Chapter 3 (Project Plan)
Calibrated for Exactly 6 Pages (Pages 20–25)
"""

from report_builder.helpers import (
    add_chapter, add_section, add_subsection, add_body_paragraph,
    add_callout, add_table
)

def add_chapter_3(doc):
    add_chapter(doc, 3, "Project Plan")

    add_section(doc, "3.1", "Engineering Team Structure and Role Allocation")
    add_body_paragraph(
        doc,
        "DeepShield AI was developed by a cohesive four-member B.Tech CSE (2023–27) team operating under an agile, "
        "milestone-driven engineering model supervised by Asst. Prof. Pawan Luthra. Because our platform spans deep "
        "learning research, asynchronous Python systems engineering, modern React frontend visualization, and rigorous "
        "statistical QA, clear ownership boundaries were established from project inception to prevent integration "
        "bottlenecks while preserving cross-functional code reviews."
    )
    add_table(
        doc,
        ["Team Member (Roll No.)", "Designated Role", "Primary Engineering Ownership & Deliverables"],
        [
            [
                "Jaskaran Singh\n(235040)",
                "Team Leader &\nML Lead",
                "EfficientNet-B2 + 2D Haar DWT pivot, 227-sample domain-mixed Random Forest training, Global Authentic Veto formulation, sequential 4 GB VRAM orchestration.",
            ],
            [
                "Hardev Singh\n(235035)",
                "Backend & DevOps\nEngineering Lead",
                "FastAPI REST microservices, Uvicorn 600s keep-alive video resilience, Fast Mode 8-frame sampler, concurrency semaphores, static artifact serving & cleanup.",
            ],
            [
                "Japjit Kaur\n(235038)",
                "Frontend Architecture\n& UI/UX Lead",
                "React 18 + TypeScript dashboard, light/dark contrast accessibility, Grad-CAM & TruFor heatmap inspector, Section 4.5 & Section 5 UI synchronization.",
            ],
            [
                "Kawalpreet Kaur\n(235043)",
                "QA, Benchmarking &\nDocumentation Lead",
                "Phase 41–70 diagnostic benchmark suite, FF++/DF40/real-world edge-case curation, 46 automated frontend/backend tests, final report & API documentation.",
            ],
        ],
        "Table 3.1: Four-Member Team Structure and Engineering Responsibility Matrix",
        col_widths=[1.45, 1.35, 3.47],
        font_size=9.0,
    )
    add_body_paragraph(
        doc,
        "Weekly review seminars with our project guide ensured that model-level changes in the ML core were immediately "
        "reflected in FastAPI schema contracts and TypeScript interfaces. Whenever an empirical anomaly emerged—such "
        "as the Section 4.5 object badge mismatch on the AI Elephant test case or the Section 5 veto display bug on "
        "real webcam captures—our QA lead reproduced the failure deterministically, allowing the ML, backend, and frontend "
        "leads to ship synchronized, regression-tested patches within a single sprint."
    )

    add_subsection(doc, "3.1.1", "Formal RACI Responsibility Assignment Matrix")
    add_body_paragraph(
        doc,
        "To ensure seamless accountability across overlapping engineering domains, our team formalized operational "
        "responsibilities using the RACI framework: Responsible (R, executes the task), Accountable (A, approves the deliverable), "
        "Consulted (C, provides domain expertise), and Informed (I, receives progress updates). Table 3.2 details the RACI "
        "allocation across the primary engineering work streams."
    )
    add_table(
        doc,
        ["Engineering Work Stream / Milestone", "Jaskaran (ML)", "Hardev (Backend)", "Japjit (Frontend)", "Kawalpreet (QA)"],
        [
            ["Model Selection & Pruning (EfficientNet/DWT)", "Accountable / R", "Consulted", "Informed", "Consulted / R"],
            ["GPU Memory Optimization (RTX 2050 4GB)", "Responsible", "Accountable / R", "Informed", "Consulted"],
            ["FastAPI Endpoints & 600s Video Keep-Alive", "Consulted", "Accountable / R", "Consulted / R", "Informed"],
            ["React 18 Dashboard & Dual Heatmap Viewer", "Informed", "Consulted", "Accountable / R", "Consulted / R"],
            ["Random Forest Meta-Classifier Retraining", "Accountable / R", "Consulted", "Informed", "Responsible"],
            ["Global Authentic Veto Logic & Audit Logging", "Accountable / R", "Responsible", "Responsible", "Consulted / R"],
            ["Automated 46-Test Regression Verification", "Consulted", "Responsible", "Responsible", "Accountable / R"],
        ],
        "Table 3.2: DeepShield AI RACI Responsibility Assignment Matrix Across Work Streams",
        col_widths=[2.55, 1.05, 1.05, 1.05, 1.05],
        font_size=8.4,
    )

    add_subsection(doc, "3.1.2", "Collaborative Version Control and Branching Strategy")
    add_body_paragraph(
        doc,
        "Our team maintained source code under Git version control utilizing a trunk-based branching model tailored for rapid "
        "research iterations. Main branch commits required clean test execution across both Pytest and Node harnesses. "
        "Feature branches (`feat/efficientnet-pivot`, `feat/video-timeout-hardening`, `feat/ui-veto-sync`) were integrated via "
        "rebase-and-merge pull requests following peer review. Semantic release tagging (`v1.0.0` through `v4.0.0`) provided "
        "reproducible snapshots corresponding to key project assessment checkpoints."
    )

    add_section(doc, "3.2", "Development Lifecycle and Phased Milestone Schedule")
    add_body_paragraph(
        doc,
        "Rather than following a rigid waterfall model ill-suited to empirical machine learning, our team executed an "
        "iterative, evidence-gated engineering lifecycle spanning 70 documented technical checkpoints tracked through "
        "JSON audit summaries (`phase_*.json`). Table 3.3 details the 5-month development progression from project "
        "inception to release v4.0.0."
    )
    add_table(
        doc,
        ["Sprint Window", "Phases", "Key Milestones & Deliverables", "Primary Lead"],
        [
            ["Month 1 (Jul 2026)", "Phases 1–20", "Literature survey, repo scaffolding, FF++ manifest & baseline runner", "All Members"],
            ["Month 2 (Aug 2026)", "Phases 21–35", "YOLO26m & InsightFace integration, OOD gating & TruFor overlay pipeline", "ML + Backend"],
            ["Month 3 (Sep 2026)", "Phases 36–45", "Phase 41 diagnostic crisis (25% audit), GenD triage & 82% FF++ benchmark", "ML + QA"],
            ["Month 4 (Oct 2026)", "Phases 46–62", "EfficientNet-B2 + 2D Haar pivot, 600s video timeouts, light/dark UI", "All Members"],
            ["Month 5 (Nov 2026)", "Phases 63–70", "227-sample RF retrain, Global Authentic Veto, 46 tests & v4.0.0 release", "All Members"],
        ],
        "Table 3.3: Five-Month Iterative Development Schedule and Phase Milestones",
        col_widths=[1.35, 0.95, 2.95, 1.02],
        font_size=8.6,
    )

    add_subsection(doc, "3.2.1", "Granular Sprint Breakdown of the Critical Turnaround (Phases 41–54)")
    add_body_paragraph(
        doc,
        "Phase 41 served as our project's defining engineering checkpoint: exposing the 25.0% real-world failure of "
        "legacy averaging forced a disciplined redesign across Phases 42–54, yielding the EfficientNet-B2 + Wavelet "
        "pivot, Random Forest fusion, and Global Authentic Veto. Phases 55–67 resolved multi-frame video timeouts, "
        "compression robustness, and Fast Mode acceleration, while Phases 68–70 finalized the 227-sample domain-mixed "
        "retraining and UI polish that certified DeepShield AI v4.0.0 for final university submission."
    )
    add_body_paragraph(
        doc,
        "During this critical two-week sprint, our team held daily standup sessions to systematically isolate root causes. "
        "On Day 1, per-model telemetry instrumentation was deployed to capture raw intermediate logits across 50 in-the-wild "
        "test cases. On Day 3, statistical correlation analysis identified TruFor's high false alarm rate on genuine mobile captures. "
        "On Day 7, the unpruned CLIP ViT-L/14 model was pruned from the primary global path, restricting its activation to "
        "quality-gated facial regions. On Day 10, the fine-tuned EfficientNet-B2 backbone and 2D Haar DWT module were merged, "
        "and on Day 14, the Global Authentic Veto was codified into the core arbitration engine."
    )

    add_subsection(doc, "3.2.2", "Key Technical Lessons from the Phase 41 Crisis")
    add_body_paragraph(
        doc,
        "The turnaround yielded three foundational software engineering insights: (1) Laboratory AUC metrics on pristine "
        "datasets are fundamentally deceptive—evaluation must incorporate aggressive lossy compression from Day 1; "
        "(2) Heuristic score averages amplify individual model vulnerabilities—supervised meta-classification is essential "
        "for condition-aware weighting; and (3) Hardware constraints enforce architectural discipline—restricting our platform "
        "to a 4 GB VRAM budget compelled us to discover lightweight, high-accuracy representations (EfficientNet-B2 + Haar DWT) "
        "that outperformed cumbersome vision transformers."
    )

    add_section(doc, "3.3", "Proactive Risk Management and Mitigation Framework")
    add_body_paragraph(
        doc,
        "Proactive risk management accompanied every development sprint. Our team maintained an active Risk Register "
        "targeting three mission-critical failure modes: (1) GPU Memory Exhaustion—mitigated through sequential stage "
        "execution, intermediate tensor deletion, and explicit CUDA memory flushing (`torch.cuda.empty_cache()`); "
        "(2) Dataset Leakage during Meta-Classifier Training—mitigated by enforcing strict clip-level train/validation "
        "isolation (`leakage_guards.py`); and (3) Cross-Component UI Desynchronization—mitigated via automated Node test "
        "assertions verified on every TypeScript build."
    )
    add_table(
        doc,
        ["Identified Project Risk", "Severity & Likelihood", "Engineered Mitigation Strategy", "Residual Operational Impact"],
        [
            ["GPU Out-of-Memory (RTX 2050 4GB)", "High / High", "Sequential pipeline execution; intermediate cache clearing", "Peak VRAM strictly bounded at 3.32 GB (PASS)"],
            ["Dataset Leakage Across Video Frames", "High / Medium", "Enforced video clip-level isolation in `leakage_guards.py`", "Zero training/validation contamination (PASS)"],
            ["HTTP Video Processing Timeouts", "Medium / High", "Configured Uvicorn 600s keep-alive & Fast Mode 8-frame cap", "Video ingestion timeout rate slashed to 0.0% (PASS)"],
            ["UI Desynchronization Across Sections", "Medium / Medium", "Centralized TypeScript state contract + 46 automated tests", "100% agreement across verdict cards & badges (PASS)"],
            ["Model Overfitting to Benchmark Specs", "High / High", "Domain-mixed training with 77 real-world compressed media", "Real-world test accuracy elevated to 75.0% (PASS)"],
        ],
        "Table 3.4: Comprehensive Risk Assessment and Engineered Mitigation Protocol",
        col_widths=[1.55, 1.15, 2.55, 1.47],
        font_size=8.4,
    )

    add_section(doc, "3.4", "Programming Languages and Development Tools")
    add_body_paragraph(
        doc,
        "Our technology stack was selected to balance deep learning ecosystem maturity with type-safe web engineering "
        "and lightweight local execution. Table 3.5 summarizes the languages, libraries, and engineering utilities deployed "
        "across our codebase."
    )
    add_table(
        doc,
        ["Engineering Domain", "Programming Languages & Frameworks", "Libraries, Testing & DevOps Tooling"],
        [
            ["Deep Learning Core", "Python 3.13, PyTorch 2.x, TorchVision", "Timm, Ultralytics YOLO, InsightFace, OpenCV"],
            ["Frequency & Meta-ML", "Python 3.13, NumPy, Pandas, Scikit-Learn", "PyWavelets (Haar DWT), Joblib, ROC-AUC Audits"],
            ["Backend Services", "FastAPI, Starlette, Pydantic v2, Uvicorn", "Pytest, Async InferenceLogger, Cleanup Workers"],
            ["Frontend Client", "TypeScript 5.5, React 18, HTML5/CSS3", "Vite 5.4, Lucide Icons, Node Test Runner, TSC"],
            ["Version Control & Docs", "Git, PowerShell, Markdown, Python-Docx", "Matplotlib (300 DPI), Phase Audit JSON Logs"],
        ],
        "Table 3.5: Core Programming Languages, Frameworks, and Development Tools",
        col_widths=[1.4, 2.35, 2.52],
        font_size=9.0,
    )

    add_subsection(doc, "3.4.1", "Automated Build Pipelines and Type Safety Invariants")
    add_body_paragraph(
        doc,
        "In our web frontend development workflow, Vite 5.4 paired with TypeScript 5.5 enforces strict compile-time "
        "type checking. Every REST response field emitted by Pydantic models in Python is mirrored exactly by an exported "
        "interface in `frontend/src/types/forensic.ts`. Running `tsc --noEmit` before git commits catches any property name "
        "drift or nullability mismatch, preventing runtime UI crashes during client presentations."
    )

    add_section(doc, "3.5", "Object-Oriented Design and Reuse of Existing Components")
    add_body_paragraph(
        doc,
        "Pre-training large vision models from scratch requires multi-node datacenter GPUs far beyond undergraduate "
        "project budgets. Our Object-Oriented Design (OOD) therefore maximized principled reuse of peer-reviewed, "
        "pre-trained open-source components encapsulated behind clean Adapter and Facade interfaces. Specifically, we "
        "reused pre-trained weights for YOLO26m (COCO object detection), InsightFace Buffalo_L (RetinaFace landmarking), "
        "EfficientNet-B2 (ImageNet initialization fine-tuned on synthetic artifacts), CLIP ViT-L/14 (GenD zero-shot "
        "facial probing), and TruFor (Noiseprint++ camera fingerprint encoder)."
    )
    add_body_paragraph(
        doc,
        "Wrapping every pre-trained model inside a uniform Python adapter class decouples third-party tensor conventions "
        "(BGR vs. RGB channel order, input resize dimensions, normalization statistics, and device placement) from our "
        "core orchestration pipeline. Combined with the Singleton pattern in `ContentAnalyzer`, this OOD architecture "
        "eliminates duplicate checkpoint loading in RAM, simplifies unit mocking during automated testing, and permits "
        "seamless future upgrades to newer backbones without altering API routes or frontend code."
    )

    add_subsection(doc, "3.5.1", "Architectural Design Patterns Deployed in DeepShield AI")
    add_body_paragraph(
        doc,
        "DeepShield AI implements four classic Gang-of-Four (GoF) software design patterns to maintain architectural integrity: "
        "(1) Singleton Pattern—`ContentAnalyzer` enforces a single global instance managing GPU lock acquisition and model registry "
        "references; (2) Adapter Pattern—model wrappers translate heterogeneous framework outputs into standardized `DetectorSignal` "
        "objects; (3) Facade Pattern—`InferenceCoordinator` provides a high-level `analyze_media()` method hiding internal "
        "frame extraction, face cropping, and sequential tensor cleanup from REST route handlers; and (4) Strategy Pattern—"
        "`VetoArbitrator` encapsulates dynamic decision-making logic, allowing seamless switching between baseline weighted averaging "
        "and supervised Random Forest arbitration during ablation studies."
    )

    add_section(doc, "3.6", "Quality Assurance and Continuous Integration Architecture")
    add_body_paragraph(
        doc,
        "To ensure uncompromising code health across rapid research sprints, our team established an automated Continuous "
        "Integration (CI) pipeline executed via local PowerShell scripts and Git hooks. Every candidate commit triggers a "
        "three-stage verification gate: (1) Static Code Analysis—Ruff executes linting and formatting audits across all Python "
        "backend modules in under 350 milliseconds, enforcing PEP 8 compliance and detecting unhandled exception blocks; "
        "(2) Frontend Type Invariant Checking—TypeScript compiler (`tsc --noEmit`) validates that all React component props and "
        "state handlers adhere strictly to backend schema definitions; and (3) Automated Unit and Contract Testing—Pytest and "
        "Node's native test runner execute all 46 regression tests, asserting that feature vector dimensionalities, confidence "
        "gauge bounds, and veto flags remain stable across codebase iterations."
    )
    add_body_paragraph(
        doc,
        "Furthermore, our QA framework enforces strict model regression guards. Before any updated Random Forest weights artifact "
        "is promoted to active production (`backend/app/ml/artifacts/`), an automated evaluation script (`evaluate_suite.py`) "
        "verifies that the model achieves >= 70.0% accuracy on our 77-sample in-the-wild benchmark and preserves a 0.0% false "
        "alarm rate on authentic webcam captures. Any regression immediately blocks artifact promotion and notifies all team members."
    )
