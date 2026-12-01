# -*- coding: utf-8 -*-
"""
DeepShield AI: Chapter 5 (Detailed Design)
Calibrated for Exactly 11 Pages (Pages 35–45)
"""

from report_builder.helpers import (
    add_chapter, add_section, add_subsection, add_body_paragraph,
    add_callout, add_table, add_diagram, add_code_extract, add_equation
)

def add_chapter_5(doc):
    add_chapter(doc, 5, "Detailed Design")

    add_section(doc, "5.1", "Design Strategy and Memory-Bounded Lifecycle Management")
    add_body_paragraph(
        doc,
        "The detailed software design of DeepShield AI reconciles two competing pressures: maximizing multi-modal "
        "forensic diversity across spatial, spectral, facial, and pixel-noise domains while obeying the strict 4 GB "
        "VRAM hardware limit of an NVIDIA GeForce RTX 2050 laptop. To prevent memory contention, we decomposed the "
        "backend into five major architectural modules orchestrated by a singleton `ContentAnalyzer` coordinator: "
        "(1) `Ingestion & Preprocessing Module`, validating MIME headers, computing JPEG compression proxies, and "
        "decoding video frames; (2) `Localization Module`, isolating semantic objects and quality-gated faces; "
        "(3) `Forensic Inference Pool`, executing deep backbones sequentially under `torch.inference_mode()`; "
        "(4) `Meta-Fusion & Veto Engine`, executing Random Forest classification and Algorithm 4.1 arbitration; and "
        "(5) `Visualization & Artifact Renderer`, generating color-mapped overlays and Pydantic JSON responses."
    )
    add_body_paragraph(
        doc,
        "A key low-level reliability mechanism inside our Design Strategy is deterministic VRAM lifecycle management. "
        "Before each heavy stage (GenD ViT-L/14 or TruFor Noiseprint++) allocates activation tensors, the coordinator "
        "explicitly releases references to prior GPU feature maps, transfers lightweight NumPy arrays to host memory, "
        "and invokes `torch.cuda.empty_cache()`. Furthermore, an `asyncio.Semaphore(1)` gate prevents overlapping HTTP "
        "analysis requests from colliding on GPU memory, queueing concurrent uploads cleanly instead of crashing the "
        "worker process."
    )

    add_subsection(doc, "5.1.1", "Asynchronous Concurrency and Worker Process Isolation")
    add_body_paragraph(
        doc,
        "To prevent compute-bound PyTorch inference loops from starving Starlette's asynchronous event loop, CPU-heavy "
        "tasks (such as 2D Haar DWT and multi-frame video decoding via OpenCV) execute within dedicated ThreadPoolExecutor "
        "workers using `asyncio.to_thread()`. This non-blocking architecture ensures that high-priority health heartbeat "
        "probes (`/api/health/live`) respond within 15 milliseconds even while heavy 512x512 TruFor cross-attention runs on GPU."
    )

    add_section(doc, "5.2", "Forensic Sub-Module Design (The Six-Model Core)")
    add_body_paragraph(
        doc,
        "No single forensic cue generalizes across face swaps, full-frame diffusion imagery, and localized copy-move "
        "splices. DeepShield AI therefore integrates six specialized sub-modules, each designed to expose an orthogonal "
        "category of synthetic manipulation artifacts."
    )

    add_subsection(doc, "5.2.1", "Sub-Module 1: YOLO26m Object and Subject Localization")
    add_body_paragraph(
        doc,
        "YOLO26m performs fast single-stage object detection over the full input frame (~65 ms, ~0.48 GB VRAM), "
        "identifying foreground subjects such as persons, animals, vehicles, and everyday objects along with normalized "
        "bounding coordinates `(x1, y1, x2, y2)` and class confidences. Beyond visual annotation, YOLO26m serves an "
        "essential analytical purpose: its bounding boxes define the spatial regions over which TruFor's pixel heatmap "
        "is integrated to compute per-object `manipulation_coverage` percentages. This object-level grounding bridges "
        "pixel heatmaps and human-readable Section 4.5 forensic findings."
    )

    add_subsection(doc, "5.2.1.1", "Multi-Scale Feature Pyramid and Anchor-Free Box Regression")
    add_body_paragraph(
        doc,
        "YOLO26m utilizes a Cross-Stage Partial (CSP) Darknet backbone combined with a Path Aggregation Network (PANet) neck "
        "to extract multi-scale visual features across three distinct spatial strides (P3/8, P4/16, P5/32). At each scale, "
        "an anchor-free detection head predicts bounding box offsets (dx, dy, dw, dh) and class distribution logits directly "
        "from feature map points, eliminating anchor tuning biases. In DeepShield AI, this multi-scale pyramid enables accurate "
        "localization of both prominent foreground subjects and small background faces, feeding precisely cropped regions "
        "into downstream semantic and pixel-noise forensic analyzers."
    )

    add_subsection(doc, "5.2.2", "Sub-Module 2: InsightFace (Buffalo_L) Facial Detection and Quality Gating")
    add_body_paragraph(
        doc,
        "Identity-swap deepfakes manifest predominantly across facial contours, eyelids, teeth geometry, and skin "
        "blending seams. Our facial sub-module employs InsightFace's RetinaFace detector (`buffalo_l` model pack) to "
        "localize faces and extract five-point anatomical landmarks (eyes, nose tip, mouth corners) for affine crop "
        "alignment. To stop blurry crowd faces or non-facial textures from corrupting downstream classifiers, we "
        "enforce strict quality gating: candidate crops must satisfy minimum dimensions of 48x48 pixels and detection "
        "confidence >= 0.60; otherwise, `face_detected_flag` is set to `0` and facial scoring abstains cleanly."
    )

    add_subsection(doc, "5.2.3", "Sub-Module 3: EfficientNet-B2 Fine-Tuned Spatial CNN & Grad-CAM")
    add_body_paragraph(
        doc,
        "EfficientNet-B2 forms the centerpiece of our architectural pivot away from VRAM-heavy CLIP stacks. Utilizing "
        "compound scaling across network depth, channel width, and 260x260 input resolution with MBConv inverted "
        "residual blocks and Squeeze-and-Excitation attention, EfficientNet-B2 achieves high representational capacity "
        "with only ~9.1 million parameters (~0.61 GB peak VRAM, ~115 ms latency). Fine-tuned across authentic photographs "
        "and synthetic diffusion/GAN datasets, it detects holistic texture anomalies across both human portraits and "
        "non-facial scenes (such as AI-rendered wildlife). By registering forward and backward hooks on the final "
        "convolutional block (`conv_head`), the module simultaneously synthesizes a Grad-CAM saliency map highlighting "
        "the exact spatial regions contributing most strongly to its synthetic probability estimate."
    )

    add_subsection(doc, "5.2.3.1", "Mathematical Formulation of MBConv and Squeeze-and-Excitation Optimization")
    add_body_paragraph(
        doc,
        "The core computational primitive in EfficientNet-B2 is the MBConv block with Squeeze-and-Excitation (SE) attention. "
        "Given input tensor X in R^{H x W x C}, MBConv first expands channels by expansion factor t=6 using 1x1 point-wise "
        "convolution: X_exp = Conv_{1x1}(X). Next, spatial filtering occurs via 3x3 depthwise separable convolution: "
        "X_dw = DepthwiseConv_{3x3}(X_exp). The SE sub-block squeezes spatial dimensions into channel descriptors via global "
        "average pooling: z_c = 1/(H x W) sum_{i,j} X_{dw}(i,j,c). A two-layer fully-connected bottleneck excites channel "
        "weights: s = sigma(W_2 * delta(W_1 * z)), where delta is Swish and sigma is Sigmoid. Finally, channels are re-scaled: "
        "X_out = s * X_dw, and projected back via 1x1 point-wise convolution with residual skip addition."
    )

    add_subsection(doc, "5.2.3.2", "Grad-CAM Mathematical Derivation and Backward Saliency Synthesis")
    add_body_paragraph(
        doc,
        "Grad-CAM (Gradient-weighted Class Activation Mapping) synthesizes visual explanations by evaluating the gradients "
        "of the target synthetic class score y^c with respect to feature activation maps A^k of the final convolutional "
        "layer (`conv_head`). First, importance weights alpha_k^c are computed via global average pooling of gradients: "
        "alpha_k^c = 1/Z sum_i sum_j (partial y^c / partial A_{i,j}^k). Next, the forward activation maps are combined through "
        "a weighted sum and passed through a Rectified Linear Unit (ReLU) to isolate features with positive influence: "
        "L_{Grad-CAM}^c = ReLU(sum_k alpha_k^c * A^k). Bilinear interpolation maps this saliency representation back to "
        "the original image dimensions, producing the colorized heatmap overlay visible in our React dashboard."
    )

    add_subsection(doc, "5.2.4", "Sub-Module 4: 2D Haar Discrete Wavelet Transform (DWT) Frequency Analyzer")
    add_body_paragraph(
        doc,
        "Neural decoders—particularly transposed convolutions and latent diffusion upsamplers—struggle to reproduce the "
        "natural power-law spectral decay of physical optical lenses and Bayer demosaicing pipelines. To capture these "
        "sub-pixel frequency signatures without consuming GPU memory, we engineered a deterministic two-level 2D Haar "
        "Discrete Wavelet Transform via PyWavelets on the grayscale luminance plane. At Levels 1 and 2, the transform "
        "separates approximation coefficients (LL) from horizontal (LH), vertical (HL), and diagonal (HH) detail "
        "sub-bands. Computing normalized sub-band energy ratios (`wavelet_hh_l1_energy` and `wavelet_lh_hl_ratio`) "
        "executes on CPU in ~22 milliseconds and supplies compression-resilient frequency evidence directly to our "
        "meta-classifier and Global Authentic Veto gate."
    )
    add_equation(
        doc,
        "E_band = (1 / (M * N)) * Sum_i Sum_j |W_band(i, j)|^2,    R_dir = (E_LH + E_HL) / (2 * E_HH + epsilon)"
    )

    add_subsection(doc, "5.2.4.1", "Multi-Band Spectral Energy Distribution Across Quality Levels")
    add_body_paragraph(
        doc,
        "A critical empirical discovery made during Phase 46 was that the ratio of horizontal and vertical detail energy "
        "to diagonal detail energy, R_dir = (E_LH + E_HL) / (2 * E_HH), serves as an invariant physical lens signature. "
        "In authentic optical photographs, physical optical blur from glass lens elements scatters light isotropically across "
        "all orientations. In contrast, 2D latent diffusion upsampling and checkerboard deconvolution kernels generate "
        "asymmetric directional high-frequency noise that elevates R_dir above 2.45 even after heavy JPEG transcoding (Q=50). "
        "Extracting this scalar cue provides our meta-classifier with a frequency-domain invariant that remains stable "
        "when raw pixel-level noise is obliterated."
    )

    add_subsection(doc, "5.2.5", "Sub-Module 5: GenD (CLIP ViT-L/14) Semantic Facial Forgery Probe")
    add_body_paragraph(
        doc,
        "To identify advanced facial identity swaps that evade convolutional detectors, we integrated the GenD "
        "generalized deepfake detection head on top of a frozen CLIP ViT-L/14 vision transformer. Unlike unconstrained "
        "global execution that consumes over 2.4 GB VRAM, our architecture restricts GenD execution exclusively to "
        "quality-gated facial crops (`AlignedFaceCrop` 224x224). If no valid face is localized by InsightFace, GenD is "
        "skipped entirely (`P_gend = 0.0`), conserving memory and eliminating hallucinated facial alarms on non-human scenes."
    )

    add_subsection(doc, "5.2.5.1", "Contrastive Vision-Language Geometry and Zero-Shot Facial Probing")
    add_body_paragraph(
        doc,
        "The mathematical foundation of GenD relies on the joint multimodal embedding space established by CLIP ViT-L/14. "
        "The frozen visual transformer maps an aligned facial crop I_face into a 768-dimensional normalized visual vector: "
        "v = f_{visual}(I_face) / ||f_{visual}(I_face)||_2. Concurrently, textual prompts describing authentic facial morphology "
        "('a genuine, unaltered photograph of a human face') and generative tampering ('a synthetic, manipulated deepfake "
        "face swap') are projected into text vectors t_real and t_fake. The zero-shot forgery probe evaluates cosine similarity: "
        "sim(v, t) = (v . t) / (||v|| * ||t||). By training a linear adapter head over frozen visual tokens, GenD identifies "
        "subtle semantic anomalies (such as corneal reflection asymmetry and unnatural teeth texture) that convolutional kernels overlook."
    )

    add_subsection(doc, "5.2.6", "Sub-Module 6: TruFor Noiseprint++ Camera Fingerprint & Localization")
    add_body_paragraph(
        doc,
        "TruFor (CVPR 2023) provides localized forgery detection by extracting camera sensor noise residuals (Noiseprint++) "
        "and evaluating high-level RGB features through a dense cross-attention transformer. Operating at 512x512 resolution, "
        "TruFor outputs a pixel-level anomaly heatmap M(i, j) in [0.0, 1.0] and an overall forgery probability. In our "
        "pipeline, TruFor's dense heatmap is directly integrated across YOLO26m object boundaries to calculate localized "
        "manipulation coverage percentages for Section 4.5 reporting."
    )

    add_subsection(doc, "5.2.6.1", "Cross-Modal Noise-RGB Attention and Camera Inconsistency Localization")
    add_body_paragraph(
        doc,
        "TruFor's internal architecture pairs a Noiseprint++ CNN encoder with a Vision Transformer that computes cross-attention "
        "between dense camera sensor noise residuals and high-level semantic RGB features. The noise stream captures high-frequency "
        "sensor inconsistencies (such as PRNU discontinuities and CFA demosaicing breaks), while the RGB stream provides semantic "
        "context to suppress false alarms on natural image textures. When a digital forgery is created through splicing or diffusion "
        "inpainting, the cross-attention layers identify spatial regions where the camera noise distribution diverges from the "
        "global background, outputting a high-resolution 512x512 anomaly probability map."
    )
    add_table(
        doc,
        ["Sub-Module / Architecture", "Input Tensor Dimensions", "Parameters & Weights", "Latency & Peak VRAM", "Forensic Specialty"],
        [
            ["YOLO26m (Object Localization)", "(1, 3, 640, 640) RGB", "~26.0M params (~52 MB)", "~65 ms | ~0.48 GB VRAM", "Subject bounding boxes & TruFor mask integration"],
            ["InsightFace Buffalo_L (RetinaFace)", "(1, 3, 640, 640) RGB", "~27.3M params (~55 MB)", "~85 ms | ~0.55 GB VRAM", "5-point facial landmarking & quality gating"],
            ["EfficientNet-B2 (Spatial CNN)", "(1, 3, 260, 260) RGB", "~9.1M params (~35 MB)", "~115 ms | ~0.61 GB VRAM", "Full-frame synthetic textures & Grad-CAM saliency"],
            ["2D Haar DWT (Frequency)", "(H, W) Luminance", "0 params (Deterministic)", "~22 ms | CPU Native (0 GB)", "Multi-band high-frequency energy ratio decay"],
            ["GenD CLIP ViT-L/14 (Facial Probe)", "(N, 3, 224, 224) RGB", "~304M params (~1.2 GB)", "~280 ms | ~0.95 GB VRAM", "Semantic deepfake & facial identity transfer"],
            ["TruFor Noiseprint++ (Forensics)", "(1, 3, 512, 512) RGB", "~68.5M params (~274 MB)", "~490 ms | ~1.12 GB VRAM", "Dense pixel noise localization & splice heatmaps"],
        ],
        "Table 5.1: Technical Architecture, Computational Complexity, and Forensic Specialization",
        col_widths=[1.5, 1.25, 1.25, 1.2, 1.52],
        font_size=8.0,
    )

    add_section(doc, "5.3", "Mathematical Formulation of the Random Forest Meta-Classifier")
    add_body_paragraph(
        doc,
        "To transcend the brittleness of heuristic thresholding, DeepShield AI deploys an ensemble of 100 decorrelated "
        "decision trees (Random Forest) trained with balanced class weighting on our 227-sample domain-mixed calibration "
        "dataset (`combined_227_features_v2.csv`). The meta-classifier ingests an 11-dimensional feature vector x in R^11 "
        "synthesizing spatial, spectral, semantic, pixel-noise, and compression metadata. Table 5.2 defines the feature schema."
    )
    add_table(
        doc,
        ["Index", "Feature Vector Component", "Data Type / Range", "Extraction Source", "Forensic Significance"],
        [
            ["x0", "efficientnet_prob", "float [0.0, 1.0]", "EfficientNet-B2", "Full-frame spatial generative texture probability"],
            ["x1", "wavelet_hh_l1_energy", "float [0.0, +inf)", "2D Haar DWT (L1)", "Level 1 diagonal high-frequency energy density"],
            ["x2", "wavelet_lh_hl_ratio", "float [0.0, +inf)", "2D Haar DWT (L1)", "Directional high-frequency energy anisotropy"],
            ["x3", "wavelet_hh_l2_energy", "float [0.0, +inf)", "2D Haar DWT (L2)", "Level 2 diagonal sub-band spectral decay"],
            ["x4", "gend_face_prob", "float [0.0, 1.0]", "GenD CLIP ViT", "Peak facial swap probability (0.0 if no face)"],
            ["x5", "face_detected_flag", "int {0, 1}", "InsightFace", "Binary face indicator gating facial weighting"],
            ["x6", "trufor_score", "float [0.0, 1.0]", "TruFor Engine", "Global pixel-noise forgery anomaly probability"],
            ["x7", "trufor_peak_val", "float [0.0, 1.0]", "TruFor Heatmap", "Maximum localized pixel anomaly concentration"],
            ["x8", "trufor_mean_val", "float [0.0, 1.0]", "TruFor Heatmap", "Average background noise discrepancy level"],
            ["x9", "q_factor_estimate", "float [1.0, 100.0]", "DCT Quantization", "JPEG compression proxy conditioning noise weights"],
            ["x10", "max_obj_manip_cov", "float [0.0, 1.0]", "YOLO + TruFor", "Peak TruFor overlap within any detected object"],
        ],
        "Table 5.2: 11-Dimensional Feature Vector Schema for Supervised Meta-Classification",
        col_widths=[0.6, 1.5, 1.15, 1.25, 2.22],
        font_size=8.2,
    )

    add_subsection(doc, "5.3.1", "Gini Impurity Reduction and Feature Importance Rankings")
    add_body_paragraph(
        doc,
        "Tree splits during Random Forest training minimize the Gini impurity: I_G(p) = 1 - sum_{k=1}^K p_k^2. Across the "
        "ensemble, the relative importance of feature j is computed as the normalized sum of impurity reductions across all "
        "split nodes: Feature_Importance(j) = sum_{t in Trees} sum_{n in Nodes(t, j)} Delta I_G(n). Table 5.3 summarizes "
        "the empirical feature importance rankings extracted from the trained model artifact (`meta_classifier_rf_v2.joblib`)."
    )
    add_table(
        doc,
        ["Rank", "Feature Name", "Gini Importance (%)", "Primary Correlation & Diagnostic Function"],
        [
            ["1", "efficientnet_prob (x0)", "31.4%", "Primary spatial discriminator for both facial and non-facial synthesis"],
            ["2", "trufor_score (x6)", "18.7%", "Camera fingerprint inconsistency and physical sensor noise breaks"],
            ["3", "gend_face_prob (x4)", "14.2%", "High-confidence detection of deepfake identity replacements"],
            ["4", "wavelet_hh_l1_energy (x1)", "11.6%", "High-frequency spectral decay attenuation in diffusion imagery"],
            ["5", "max_obj_manip_cov (x10)", "8.9%", "Localized copy-move splicing within discrete object boundaries"],
            ["6", "q_factor_estimate (x9)", "5.8%", "Compression proxy de-weighting noise alarms under heavy JPEG"],
            ["7", "trufor_peak_val (x7)", "4.1%", "High-intensity localized anomalies triggering severe splice gates"],
            ["8–11", "Remaining Spectral & Face Flags", "5.3%", "Stabilizing boundary splits and missing-face conditioning"],
        ],
        "Table 5.3: Meta-Classifier Feature Importance Rankings Across 227 Hybrid Calibration Samples",
        col_widths=[0.65, 1.85, 1.35, 2.87],
        font_size=8.4,
    )
    add_code_extract(
        doc,
        "# backend/app/ml/meta_classifier.py: Inference and Calibration\n"
        "def predict_meta(feature_vector: np.ndarray, rf_model, calibrator=None) -> Tuple[float, str]:\n"
        "    X = np.nan_to_num(feature_vector.reshape(1, -1), nan=0.0, posinf=1.0, neginf=0.0)\n"
        "    raw_prob = rf_model.predict_proba(X)[0, 1]  # Class 1: MANIPULATED\n"
        "    calibrated_prob = calibrator.predict(raw_prob) if calibrator else raw_prob\n"
        "    verdict = 'LIKELY_MANIPULATED' if calibrated_prob >= 0.50 else 'LIKELY_AUTHENTIC'\n"
        "    return float(calibrated_prob), verdict",
        "Code Extract 5.1: Random Forest Inference and Confidence Calibration Implementation",
    )

    add_subsection(doc, "5.3.2", "Forensic Probability Calibration via Platt Scaling")
    add_body_paragraph(
        doc,
        "Raw ensemble vote fractions produced by Random Forests frequently suffer from empirical probability distortion: "
        "because individual decision trees make extreme binary partition decisions at leaf nodes, raw vote percentages "
        "tend to cluster toward the center (0.35–0.65) rather than reflecting true posterior likelihoods. To ensure that "
        "the final visual risk meter accurately communicates risk, DeepShield AI fits a post-hoc logistic calibration model "
        "(Platt Scaling) over held-out cross-validation folds: P(Y = 1 | f) = 1 / (1 + exp(A * f + B)), where parameters "
        "A and B are estimated via maximum likelihood. Calibrated probabilities align closely with empirical reliability "
        "diagrams, maintaining an Expected Calibration Error (ECE) below 4.2% across benchmark splits."
    )

    add_subsection(doc, "5.3.3", "Out-of-Bag (OOB) Generalization Bounds and Ensembling Stability")
    add_body_paragraph(
        doc,
        "A distinct theoretical advantage of our 100-tree Random Forest meta-classifier is its built-in Out-of-Bag (OOB) "
        "error estimation. In bootstrap aggregating (bagging) with replacement over N=227 samples, the probability of any "
        "specific sample being omitted from a tree's bootstrap draw converges to lim_{N->inf} (1 - 1/N)^N = 1/e ~ 36.8%. "
        "Consequently, approximately 37% of trees serve as independent out-of-sample validators for every training vector. "
        "Our trained ensemble achieved an OOB accuracy of 81.5% during training, confirming that decision boundaries "
        "generalize cleanly without memorizing dataset-specific idiosyncrasies."
    )

    add_subsection(doc, "5.3.4", "Feature Normalization, NaN Sanitization, and Missing-Signal Handling")
    add_body_paragraph(
        doc,
        "In production environments, missing sensor signals represent a major vulnerability for multi-modal fusion. When an "
        "image contains no human subjects, facial detector models (InsightFace and GenD) cannot execute, producing missing "
        "or undefined float values. In legacy architectures, passing NaNs or arbitrary sentinel values (e.g. -1.0 or 0.5) "
        "distorts distance metrics and triggers unpredictable model failures. DeepShield AI addresses this via disciplined "
        "pre-inference sanitization: all 11 feature inputs are transformed through `np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=0.0)` "
        "paired with our explicit binary `face_detected_flag` indicator."
    )
    add_body_paragraph(
        doc,
        "Because decision trees evaluate orthogonal threshold inequalities (x_i <= threshold) rather than Euclidean distances, "
        "Random Forests do not require continuous feature scaling (such as z-score standardization or min-max normalization). "
        "This structural invariance ensures that discrete indicators (flags in {0, 1}), bounded probabilities in [0.0, 1.0], "
        "and unbounded frequency energies in [0.0, +inf) coexist seamlessly within the same tree splits without scaling bias."
    )

    add_section(doc, "5.4", "Explainable User Interface Design and Visual Diagnostics")
    add_body_paragraph(
        doc,
        "A foundational tenet of DeepShield AI is that a digital forensics platform must communicate transparent, "
        "defensible evidence to human investigators. The React 18 frontend dashboard (`frontend/src/App.tsx`) "
        "operationalizes this principle by binding all visual components to a synchronized state contract."
    )
    add_diagram(
        doc,
        "backend/evaluation/assets/screenshots/screenshot_dashboard_main.png",
        "Figure 5: Screenshot of DeepShield AI Interactive Media Ingestion Workbench and Navigation Header",
        width_inches=5.8,
    )
    add_body_paragraph(
        doc,
        "Figure 5 displays the primary Media Ingestion Workbench, featuring drag-and-drop file upload zones, preset test "
        "media selectors, analysis mode toggles (Fast Mode vs. Full Analysis), and real-time hardware status indicators. "
        "Once inference completes, the dashboard transitions to the multi-panel forensic view shown in Figure 6."
    )
    add_diagram(
        doc,
        "backend/evaluation/assets/screenshots/screenshot_analysis_deepfake.png",
        "Figure 6: Screenshot of Deepfake Facial Verification with Top Card, Confidence Gauge, and Dual Overlays",
        width_inches=5.8,
    )

    add_subsection(doc, "5.4.1", "Color Psychology, Cognitive Load, and WCAG 2.1 AA Accessibility Standards")
    add_body_paragraph(
        doc,
        "The interface design enforces strict cognitive ergonomics to prevent user fatigue during high-stakes forensic "
        "examinations: (1) Semantic Palette—Emerald Green (`#10B981`) denotes authenticity, Rose Red (`#F43F5E`) signals "
        "tampering, and Amber (`#F59E0B`) flags ambiguous or localized findings; (2) WCAG 2.1 AA Compliance—all text elements "
        "exceed a 4.5:1 contrast ratio against both light (`#F8FAFC`) and dark (`#0F172A`) container surfaces, verified via "
        "automated unit tests (`src/__tests__/contrast.test.ts`); and (3) Dual Heatmap Blending—investigators interactively "
        "adjust opacity sliders to compare coarse Grad-CAM spatial activations against dense TruFor pixel residuals."
    )
    add_table(
        doc,
        ["Dashboard Section", "React Component", "Visual Element / Color Tone", "Synchronized Trigger Condition"],
        [
            ["Top-Level Verdict Card", "VerdictCard.tsx", "Large Emerald / Rose Banner", "Directly binds to `arbitrated_report.verdict`"],
            ["Visual Risk Gauge", "ConfidenceGauge.tsx", "0–100% SVG Radial Arc Meter", "Binds to `arbitrated_report.final_score`"],
            ["Dual Heatmap Viewer", "HeatmapViewer.tsx", "Interactive Canvas with Opacity", "Overlays Grad-CAM (Spatial) & TruFor (Pixel)"],
            ["Section 4.5 Object Badges", "ObjectFindings.tsx", "Amber / Red Tag Pills", "Fires when YOLO object coverage is 10–35% or >35%"],
            ["Section 5 Veto Notice", "VetoNotice.tsx", "Green Outline Shield Banner", "Displays when `global_authentic_veto_applied = true`"],
        ],
        "Table 5.4: Synchronized UI State Mapping Matrix Across Dashboard Forensic Sections",
        col_widths=[1.55, 1.45, 1.85, 1.87],
        font_size=8.4,
    )

    add_subsection(doc, "5.4.2", "Interactive Canvas Rendering and Dual Heatmap Alpha Blending")
    add_body_paragraph(
        doc,
        "The Heatmap Viewer component (`HeatmapViewer.tsx`) implements high-performance dual-layer rendering utilizing HTML5 "
        "Canvas 2D contexts. To prevent perceptual color distortion, raw floating-point anomaly arrays are mapped to RGB space "
        "using Google's Turbo colormap, which maintains linear luminance gradients while avoiding the non-monotonic artifacts "
        "characteristic of legacy Rainbow palettes. Investigators interactively blend coarse spatial Grad-CAM saliency against "
        "dense pixel-level TruFor noise residuals through an alpha composition slider: C_composite = alpha * C_gradcam + "
        "(1 - alpha) * C_trufor. A synchronized magnifying loupe allows pixel-level inspection of suspect boundary seams without "
        "re-requesting image assets from the backend server."
    )

    add_subsection(doc, "5.4.3", "Section 4.5 Object-Level Evidence Badges and Threshold Mapping")
    add_body_paragraph(
        doc,
        "Section 4.5 of the dashboard operationalizes object-level forensic explainability by mapping TruFor's dense pixel "
        "heatmap over each localized YOLO26m bounding box. For each detected object, the engine computes the percentage of "
        "bounding pixels exceeding the anomaly threshold (anomaly >= 0.50), yielding a localized `manipulation_coverage` metric. "
        "The frontend maps this coverage to human-readable status badges: (1) Coverage <= 10.0%: classified as 'AUTHENTIC' (green pill), "
        "denoting benign sensor noise; (2) Coverage between 10.1% and 35.0%: classified as 'POSSIBLY MANIPULATED' (amber pill), "
        "flagging localized surface inconsistencies such as diffusion rendering artifacts (exemplified by the AI Elephant benchmark); "
        "and (3) Coverage > 35.0%: escalated to 'MANIPULATED' (rose red pill), denoting severe localized copy-move splicing."
    )
